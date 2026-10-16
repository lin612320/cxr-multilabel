#!/usr/bin/env python3
"""run_selftest.py — 在本地无 GPU 的机器上端到端验证 ops 流水线。

它验证的不是「模型好不好」，而是「规则有没有被正确执行」：
    1. 门卫能通过正常批次
    2. 门卫能拦住 md5 不符的批次，并产出 BLOCKED.md
    3. 执行员按死规则处理 NaN / OOM，不多不少
    4. 审计员能抓出被篡改的 metrics.json
    5. 汇总员产出 SUMMARY.csv / FAILED.md

用法：
    python ops/selftest/run_selftest.py
退出码 0 = 全部通过。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUB = ROOT / "ops" / "selftest" / "stub_train.py"
ENV_LOCK = ROOT / "ops" / "selftest" / "env.lock"
BATCH = ROOT / "experiments" / "_selftest"
BAD_BATCH = ROOT / "experiments" / "_selftest_bad"
BATCH_ID = "_selftest"

results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"{'[ OK ]' if ok else '[FAIL]'} {name}" + (f"  -- {detail}" if detail else ""))


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def git_head() -> str:
    return run(["git", "rev-parse", "HEAD"]).stdout.strip()


def md5(p: Path) -> str:
    import hashlib
    return hashlib.md5(p.read_bytes()).hexdigest()


def build_batch(base: Path, split_md5_override: str | None = None) -> Path:
    if base.exists():
        shutil.rmtree(base)
    (base / "configs").mkdir(parents=True)

    split = base / "split_fake.json"
    split.write_text(json.dumps({"train": ["s1", "s2"], "val": ["s3"]}), encoding="utf-8")
    split_md5 = split_md5_override or md5(split)

    configs = {
        "01_ok.yaml": "epochs: 3\nmacro_auc: 0.871\nsimulate: ok\n",
        "02_nan.yaml": "epochs: 3\nmacro_auc: 0.860\nsimulate: nan\n",
        "03_oom.yaml": "epochs: 3\nmacro_auc: 0.855\nsimulate: oom\n",
        "04_tamper.yaml": "epochs: 3\nmacro_auc: 0.842\nsimulate: ok\n",
    }
    for name, body in configs.items():
        (base / "configs" / name).write_text(body, encoding="utf-8")

    (base / "batch_manifest.json").write_text(json.dumps({
        "batch_id": BATCH_ID,
        "created_at": "2026-10-16T00:00:00+08:00",
        "git_commit": git_head(),
        "estimate_minutes": 1,
        "data_split": {"path": str(split), "md5": split_md5},
        "configs": list(configs.keys()),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return base


def reset_results() -> None:
    d = ROOT / "results" / BATCH_ID
    if d.exists():
        shutil.rmtree(d)


def main() -> int:
    print("=" * 72)
    print("OPS SELFTEST — 本地无 GPU 端到端验证")
    print("=" * 72)

    # ---------- 1. 门卫：正常批次应通过 ----------
    build_batch(BATCH)
    reset_results()
    r = run([sys.executable, "ops/scripts/gate.py", "--batch", str(BATCH), "--expect", str(ENV_LOCK)])
    record("门卫放过正常批次（退出码 0）", r.returncode == 0, f"exit={r.returncode}")
    sp = BATCH / "state.json"
    if not sp.exists():
        # 退出码 3 = 门卫自身异常，此时它不会写 state.json。
        # 硬往下读只会炸出一个与真实原因无关的 FileNotFoundError。
        print(r.stdout[-2000:] if r.stdout else "")
        print("-" * 72)
        print("SELFTEST ABORTED —— 门卫没有写出 state.json（退出码非 0/1，属脚本异常）。")
        print("上面是门卫的原始输出，请整体回传。")
        return 1
    state = json.loads(sp.read_text(encoding="utf-8"))
    record("state.json 记录 gate.status=ready", state["gate"]["status"] == "ready",
           state["gate"]["status"])
    record("门卫记录了 4 个 config 的 md5", len(state["gate"]["config_md5"]) == 4,
           f"{len(state['gate']['config_md5'])} 个")

    # 门卫没放行时提前收尾：后面每一步都依赖「批次已开工」，
    # 硬跑下去只会在一堆无关的地方炸出难懂的异常，掩盖真正的原因。
    if r.returncode != 0 or state["gate"]["status"] != "ready":
        print("-" * 72)
        print("SELFTEST ABORTED —— 门卫未放行，后续断言无意义。")
        print("注意：门卫拦下批次本身是**正确行为**，请看上面的 FAIL 项定位真正原因")
        print("（最常见的是 env.lock 里声明的包在当前解释器里没有安装）。")
        return 1

    # ---------- 2. 门卫：坏 md5 应拦住 ----------
    build_batch(BAD_BATCH, split_md5_override="0" * 32)
    r = run([sys.executable, "ops/scripts/gate.py", "--batch", str(BAD_BATCH), "--expect", str(ENV_LOCK)])
    record("门卫拦住坏 md5（退出码 1）", r.returncode == 1, f"exit={r.returncode}")
    record("门卫产出 BLOCKED.md", (BAD_BATCH / "BLOCKED.md").exists())

    # ---------- 3. 执行员 ----------
    r = run([sys.executable, "ops/scripts/run_batch.py", "--batch", str(BATCH),
             "--train-script", str(STUB), "--estimate-minutes", "1"])
    record("执行员跑完批次（退出码 0）", r.returncode == 0, f"exit={r.returncode}")
    state = json.loads((BATCH / "state.json").read_text(encoding="utf-8"))
    runs = state["runs"]
    record("01_ok -> done", runs["01_ok.yaml"]["status"] == "done", runs["01_ok.yaml"]["status"])
    record("02_nan -> failed(nan)，不重试",
           runs["02_nan.yaml"]["status"] == "failed" and runs["02_nan.yaml"]["reason"] == "nan"
           and runs["02_nan.yaml"]["attempts"] == 1,
           f"{runs['02_nan.yaml']['status']}/{runs['02_nan.yaml']['reason']}/尝试{runs['02_nan.yaml']['attempts']}次")
    oom = runs["03_oom.yaml"]
    record("03_oom -> failed(oom)，原样重试到上限",
           oom["status"] == "failed" and oom["reason"] == "oom" and oom["attempts"] == 3,
           f"{oom['status']}/{oom['reason']}/尝试{oom['attempts']}次")
    record("04_tamper -> done", runs["04_tamper.yaml"]["status"] == "done",
           runs["04_tamper.yaml"]["status"])

    # ---------- 4. 审计员：先清，再篡改 ----------
    r = run([sys.executable, "ops/scripts/audit.py", "--batch", str(BATCH)])
    record("审计员对干净产物判定 CLEAN（退出码 0）", r.returncode == 0, f"exit={r.returncode}")

    mp = ROOT / "results" / BATCH_ID / "04_tamper" / "metrics.json"
    if not mp.exists():
        record("04_tamper 产物存在（篡改测试的前置）", False, str(mp))
        print("-" * 72)
        print("SELFTEST ABORTED —— 执行员未产出 04_tamper 的 metrics.json，")
        print("审计与汇总两项无法验证。请看上面「执行员」一节的 FAIL 项。")
        return 1
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["config_md5"] = "deadbeef" * 4          # 篡改
    mp.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")

    r = run([sys.executable, "ops/scripts/audit.py", "--batch", str(BATCH)])
    state = json.loads((BATCH / "state.json").read_text(encoding="utf-8"))
    record("审计员抓出被篡改的 metrics（退出码 4）", r.returncode == 4, f"exit={r.returncode}")
    record("04_tamper 被标记 suspicious",
           state["runs"]["04_tamper.yaml"]["status"] == "suspicious",
           state["runs"]["04_tamper.yaml"]["status"])

    # ---------- 5. 汇总员 ----------
    r = run([sys.executable, "ops/scripts/report.py", "--batch", str(BATCH)])
    record("汇总员产出报告（退出码 0）", r.returncode == 0, f"exit={r.returncode}")
    summary = BATCH / "SUMMARY.csv"
    failed = BATCH / "FAILED.md"
    record("SUMMARY.csv 存在", summary.exists())
    record("FAILED.md 存在", failed.exists())
    if summary.exists():
        text = summary.read_text(encoding="utf-8")
        record("SUMMARY.csv 含全部 4 个 run",
               all(k in text for k in ("01_ok", "02_nan", "03_oom", "04_tamper")))
        record("SUMMARY.csv 标出 suspicious", "suspicious" in text)
    if failed.exists():
        text = failed.read_text(encoding="utf-8")
        record("FAILED.md 收录 02_nan / 03_oom / 04_tamper",
               all(k in text for k in ("02_nan", "03_oom", "04_tamper")))

    # ---------- 汇总 ----------
    print("-" * 72)
    bad = [n for n, ok, _ in results if not ok]
    print(f"通过 {len(results) - len(bad)} / {len(results)}")
    if bad:
        print("失败项：")
        for n in bad:
            print(f"  - {n}")
        print("SELFTEST FAILED")
        return 1
    print("SELFTEST PASSED")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        # 自检脚本自己崩了，必须说清楚是「工具坏了」而不是「断言失败」，
        # 否则会被误读成流水线有问题。
        import traceback
        traceback.print_exc()
        print("-" * 72)
        print(f"SELFTEST CRASHED —— 自检脚本自身异常: {type(exc).__name__}: {exc}")
        print("这属于脚本缺陷，不是被测流水线的问题，请把完整输出回传。")
        sys.exit(3)
