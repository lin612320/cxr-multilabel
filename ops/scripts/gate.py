#!/usr/bin/env python3
"""gate.py — 门卫：判定一个实验包能否开工。

职责单一：检查 → 退出。不修环境、不装依赖、不改文件。

退出码：
    0  通过（agent 应把 state.json 的 gate.status 置为 ready）
    1  校验不通过（agent 应产出 BLOCKED.md 后停止）
    2  用法错误
    3  脚本自身异常（agent 必须停下提问，不许自行修复）

用法：
    python ops/scripts/gate.py --batch experiments/batch_20261020_a
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    Checks, build_state, cmp_version, load_manifest, load_state, log, md5_file,
    now_iso, parse_env_lock, repo_root, save_state, state_path,
    EXIT_CHECK_FAILED, EXIT_INTERNAL, EXIT_OK, EXIT_USAGE,
)

ST_READY = "ready"
ST_BLOCKED = "blocked"


def check_env_lock(rules, checks: Checks) -> None:
    """按 env.lock 校验 Python 与各库版本。"""
    import importlib.metadata as md

    want = {k for k, _, _ in rules}
    actuals: dict[str, object] = {"python": platform.python_version()}

    # 「查什么」完全由 env.lock 决定：没声明 torch 就不去 import torch。
    # 这样无 GPU / 未装 torch 的机器也能跑通流程，靠的是配置而不是开关——
    # 开关会被滥用，配置不会。
    torch_keys = {"torch", "torchvision", "cuda", "gpu_name", "vram_gb"}
    if want & torch_keys:
        try:
            import torch
            actuals["torch"] = torch.__version__.split("+")[0]
            actuals["cuda"] = torch.version.cuda
            if torch.cuda.is_available():
                prop = torch.cuda.get_device_properties(0)
                actuals["gpu_name"] = prop.name
                actuals["vram_gb"] = round(prop.total_memory / 1024**3, 1)
            else:
                checks.add("CUDA 可用", False, "torch.cuda.is_available() 为 False")
        except Exception as exc:  # torch 缺失不该让脚本崩，只是一项不通过
            checks.add("import torch", False, f"{type(exc).__name__}: {exc}")

    for pkg, key in (("torchvision", "torchvision"), ("numpy", "numpy"), ("Pillow", "pillow")):
        if key not in want:
            continue
        try:
            actuals[key] = md.version(pkg)
        except Exception:
            pass

    for name, op, expected in rules:
        actual = actuals.get(name)
        if actual is None:
            checks.add(f"env.{name}", False, f"取不到实际值（期望 {op} {expected}）")
            continue
        try:
            ok = cmp_version(str(actual), op, expected)
        except Exception as exc:
            checks.add(f"env.{name}", False, f"比较失败: {exc}")
            continue
        checks.add(f"env.{name} {op} {expected}", ok, f"实际 {actual}")

    return actuals


def git_head_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root(), capture_output=True, text=True, timeout=30,
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def git_is_ancestor(commit: str, of: str) -> bool:
    """commit 是否为 of 的祖先（或相等）。用于容忍批次之上的追加提交。"""
    try:
        r = subprocess.run(["git", "merge-base", "--is-ancestor", commit, of],
                           cwd=repo_root(), capture_output=True, timeout=30)
        return r.returncode == 0
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="L2 门卫：实验包开工前三重校验")
    ap.add_argument("--batch", required=True, help="实验包目录")
    ap.add_argument("--expect", default=None, help="env.lock 路径（默认 ops/env.lock）")
    ap.add_argument("--min-free-gb", type=float, default=20.0, help="磁盘剩余空间下限")
    ap.add_argument("--no-write-state", action="store_true", help="只检查，不改 state.json")
    args = ap.parse_args()

    batch_dir = Path(args.batch).resolve()
    if not batch_dir.is_dir():
        log(f"[FAIL] 实验包目录不存在: {batch_dir}")
        return EXIT_USAGE

    env_lock = Path(args.expect) if args.expect else repo_root() / "ops" / "env.lock"
    checks = Checks()

    # ---------- 0. manifest ----------
    try:
        manifest = load_manifest(batch_dir)
        checks.add("batch_manifest.json 可读", True, f"batch_id={manifest['batch_id']}")
    except Exception as exc:
        log(f"[FAIL] 批次清单读取失败: {exc}")
        return EXIT_INTERNAL

    # ---------- 1. 环境 ----------
    env_actuals: dict = {}
    try:
        rules = parse_env_lock(env_lock)
        checks.add(f"env.lock 可读 ({env_lock.name})", True, f"{len(rules)} 条规则")
        env_actuals = check_env_lock(rules, checks) or {}
    except Exception as exc:
        checks.add("env.lock 校验", False, f"{type(exc).__name__}: {exc}")

    # ---------- 2. 代码 commit ----------
    # 不要求 HEAD 严格等于 manifest.git_commit —— 那是做不到的：manifest 自己
    # 也要进 git，一提交就会把 HEAD 推走。改为要求「声明的 commit 是 HEAD 的
    # 祖先」：既能确认代码版本没被换掉，又允许在批次之上追加文档提交。
    head = git_head_commit()
    expected_commit = str(manifest["git_commit"]).strip()
    if head == expected_commit:
        commit_ok, commit_why = True, "HEAD == 声明的 commit"
    elif head and git_is_ancestor(expected_commit, head):
        commit_ok, commit_why = True, "声明的 commit 是 HEAD 的祖先（其后只有追加提交）"
    else:
        commit_ok, commit_why = False, f"HEAD {head} 与声明的 {expected_commit} 无祖先关系"
    checks.add("git commit 可从 HEAD 追溯", commit_ok, commit_why)

    # ---------- 3. 数据切分 ----------
    # 路径允许写成 ${VAR}，由环境变量注入 —— 实验包要在两台机器上跑，数据位置
    # 不同，而 manifest 必须冻结、不能各自改。
    ds = manifest.get("data_split") or {}
    ds_path = Path(os.path.expandvars(str(ds.get("path", ""))))
    if not ds_path.is_absolute():
        ds_path = (repo_root() / ds_path).resolve()
    if not ds_path.exists():
        checks.add("数据切分文件存在", False, str(ds_path))
    else:
        actual_md5 = md5_file(ds_path)
        checks.add(
            "数据切分 md5 == manifest.data_split.md5",
            actual_md5 == str(ds.get("md5", "")).strip(),
            f"实际 {actual_md5} / 期望 {ds.get('md5')}",
        )

    # ---------- 4. configs ----------
    cfg_dir = batch_dir / "configs"
    cfg_md5: dict[str, str] = {}
    for name in manifest["configs"]:
        p = cfg_dir / name
        if not p.exists():
            checks.add(f"config 存在: {name}", False, str(p))
            continue
        cfg_md5[name] = md5_file(p)
        checks.add(f"config 存在: {name}", True, cfg_md5[name][:12])

    # ---------- 5. 磁盘 ----------
    free_gb = shutil.disk_usage(str(batch_dir)).free / 1024**3
    checks.add(
        f"磁盘剩余 >= {args.min_free_gb} GB",
        free_gb >= args.min_free_gb,
        f"实际 {free_gb:.1f} GB",
    )

    # ---------- 输出 ----------
    log("=" * 72)
    log(f"GATE  {manifest['batch_id']}   主机={platform.node()}   时间={now_iso()}")
    log("=" * 72)
    log(checks.render())
    log("-" * 72)

    passed = checks.passed

    if not args.no_write_state:
        try:
            sp = state_path(batch_dir)
            state = load_state(batch_dir) if sp.exists() else build_state(manifest)
            state["gate"] = {
                "status": ST_READY if passed else ST_BLOCKED,
                "checked_at": now_iso(),
                "failures": checks.failures,
                "config_md5": cfg_md5,
                # 记录**运行时实际 HEAD**。审计拿它与 metrics.git_commit 比对，
                # 比与 manifest 比对更可靠 —— 后者会因为后续提交而漂移。
                "git_commit": head,
                # 记录实际 GPU：env.lock 刻意不限定型号（A100 / 5090 都允许），
                # 那「这个 run 跑在哪张卡上」就必须留痕，否则日后无法判断两个
                # 分数是否可比。
                "gpu_name": env_actuals.get("gpu_name"),
                "vram_gb": env_actuals.get("vram_gb"),
                "host": __import__("platform").node(),
            }
            save_state(batch_dir, state)
        except Exception as exc:
            log(f"[WARN] state.json 写入失败: {exc}")

    if passed:
        log("GATE PASS")
        return EXIT_OK

    # 写 BLOCKED.md（原文照录，不加工）
    blocked = batch_dir / "BLOCKED.md"
    blocked.write_text(
        f"# GATE BLOCKED\n\n"
        f"- batch_id: `{manifest['batch_id']}`\n"
        f"- host: `{platform.node()}`\n"
        f"- time: {now_iso()}\n"
        f"- env.lock: `{env_lock}`\n\n"
        f"## 校验输出（原始）\n\n```\n{checks.render()}\n```\n\n"
        f"## 处置\n\n门卫判定该批次不可开工。**不要尝试修复任何一项**，"
        f"把本文件原样回传给林子航。\n",
        encoding="utf-8",
    )
    log(f"BLOCKED.md 已写入: {blocked}")
    log("GATE BLOCKED")
    return EXIT_CHECK_FAILED


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # 脚本自身炸了 -> 必须停下提问
        import traceback
        traceback.print_exc()
        log(f"[INTERNAL] gate.py 自身异常: {type(exc).__name__}: {exc}")
        sys.exit(EXIT_INTERNAL)
