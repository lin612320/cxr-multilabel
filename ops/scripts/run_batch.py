#!/usr/bin/env python3
"""run_batch.py — 执行员：把已通过门卫的实验包跑完，并如实落盘。

崩溃处理规则写死在这里，agent 不需要、也不允许自己判断。

规则：
    CUDA OOM      -> failed，原样重试（计入次数）
    loss NaN      -> failed，不重试
    数据加载报错  -> failed，不重试
    超时(3x预估)  -> 杀进程，failed，不重试
    其他崩溃      -> 原样重试，最多 --max-retries 次

用法：
    python ops/scripts/run_batch.py --batch experiments/batch_20261020_a
    python ops/scripts/run_batch.py --batch ... --only 02_convnextt_asl_384
    nohup python ops/scripts/run_batch.py --batch ... > ops/logs/runner.log 2>&1 &
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    EXIT_INTERNAL, EXIT_OK, EXIT_USAGE, ST_DONE, ST_FAILED, ST_PENDING, ST_RUNNING,
    load_manifest, load_state, log, now_iso, repo_root, results_dir, save_state,
)

ST_READY = "ready"

# 可重试的失败类别
RETRYABLE = {"oom", "crash"}


def classify(log_text: str, timed_out: bool) -> str:
    """把失败归成有限的几类。只有类别在 RETRYABLE 里才允许原样重试。"""
    if timed_out:
        return "timeout"
    low = log_text.lower()
    if "cuda out of memory" in low or "out of memory" in low:
        return "oom"
    # NaN 只认 loss/指标行里的 nan，避免被路径名里的 "nan" 误伤
    for line in log_text.splitlines():
        s = line.lower()
        if ("loss" in s or "auc" in s) and "nan" in s:
            return "nan"
    for key in ("filenotfounderror", "h5py", "no such file", "cannot identify image",
                "unpicklingerror", "dataloader worker", "num_samples should be"):
        if key in low:
            return "data"
    return "crash"


def tail(path: Path, n: int = 50) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


def run_one(cfg_name: str, batch_dir: Path, manifest: dict, gpus: str | None,
            timeout_s: float, train_script: Path) -> tuple[int, bool, str]:
    """执行单个 run。返回 (退出码, 是否超时, run_id)。"""
    run_id = Path(cfg_name).stem
    out_dir = results_dir(manifest["batch_id"], run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"

    cmd = [
        sys.executable, str(train_script),
        "--config", str(batch_dir / "configs" / cfg_name),
        "--out", str(out_dir),
        "--run-id", run_id,
        "--data-split", str(manifest["data_split"]["path"]),
    ]

    env = dict(os.environ)
    if gpus:
        env["CUDA_VISIBLE_DEVICES"] = gpus

    log("")
    log(f"---- RUN {run_id} ----")
    log(f"  cmd : {' '.join(cmd)}")
    log(f"  out : {out_dir}")
    log(f"  超时: {timeout_s / 60:.0f} 分钟")

    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        try:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                    cwd=str(repo_root()), env=env)
        except Exception as exc:
            log(f"  启动失败: {exc}")
            return 127, False, run_id

        timed_out = False
        last_beat = 0.0
        while True:
            try:
                code = proc.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                elapsed = time.time() - t0
                if elapsed > timeout_s:
                    log(f"  超过 {timeout_s / 60:.0f} 分钟，杀进程")
                    proc.kill()
                    proc.wait()
                    code, timed_out = -9, True
                    break
                if elapsed - last_beat >= 300:
                    last_beat = elapsed
                    log(f"  [{elapsed / 60:.0f} min] 仍在运行…  {tail(log_path, 1)}")

    log(f"  结束: exit={code}  用时 {(time.time() - t0) / 60:.1f} 分钟")
    return code, timed_out, run_id


def main() -> int:
    ap = argparse.ArgumentParser(description="L2 执行员：按 state.json 依次跑完实验包")
    ap.add_argument("--batch", required=True)
    ap.add_argument("--gpus", default=None, help="传给 CUDA_VISIBLE_DEVICES，如 '0' 或 '0,1'")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--estimate-minutes", type=float, default=None,
                    help="单 run 预估耗时（默认取 manifest.estimate_minutes，再默认 90）")
    ap.add_argument("--timeout-factor", type=float, default=3.0)
    ap.add_argument("--only", default=None, help="只跑指定 run_id")
    ap.add_argument("--train-script", default=None,
                    help="训练入口（默认 src/train.py；自检时可指向桩脚本）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    batch_dir = Path(args.batch).resolve()
    try:
        manifest = load_manifest(batch_dir)
        state = load_state(batch_dir)
    except Exception as exc:
        log(f"[FAIL] 读取批次信息失败: {exc}")
        return EXIT_USAGE

    if state.get("gate", {}).get("status") != ST_READY:
        log(f"[FAIL] 门卫未通过（gate.status={state.get('gate', {}).get('status')}），拒绝开工")
        return EXIT_USAGE

    est = args.estimate_minutes or float(manifest.get("estimate_minutes", 90))
    timeout_s = est * 60 * args.timeout_factor
    batch_id = manifest["batch_id"]

    train_script = (Path(args.train_script).resolve() if args.train_script
                    else repo_root() / "src" / "train.py")
    if not train_script.exists():
        log(f"[FAIL] 找不到训练入口: {train_script}")
        return EXIT_USAGE

    log("=" * 72)
    log(f"RUN_BATCH  {batch_id}  runs={len(state['runs'])}  gpus={args.gpus or '(全部可见)'}")
    log(f"预估 {est:.0f} 分钟/run，超时阈值 {est * args.timeout_factor:.0f} 分钟")
    log("=" * 72)

    if args.dry_run:
        for cfg, rs in state["runs"].items():
            log(f"  [dry-run] {cfg:<40} status={rs['status']} attempts={rs['attempts']}")
        return EXIT_OK

    # ---------- 主循环 ----------
    # 用 while 而不是 for：失败的 run 会被置回 pending 等待「原样重试」，
    # for 只走一遍，重试永远不会发生。
    # 终止条件由重试上限保证：attempts 超过 --max-retries 后必然转为 failed。
    while True:
        pending = [
            c for c, r in state["runs"].items()
            if r["status"] == ST_PENDING
            and (not args.only or Path(c).stem == args.only)
        ]
        if not pending:
            break
        cfg_name = pending[0]
        rs = state["runs"][cfg_name]

        rs.update(status=ST_RUNNING, started_at=now_iso(), attempts=rs["attempts"] + 1)
        save_state(batch_dir, state)

        code, timed_out, run_id = run_one(cfg_name, batch_dir, manifest, args.gpus,
                                          timeout_s, train_script)

        rs["ended_at"] = now_iso()
        rs["exit_code"] = code

        if code == 0:
            rs.update(status=ST_DONE, reason=None)
            log(f"  -> done")
        else:
            log_path = results_dir(batch_id, run_id) / "train.log"
            reason = classify(log_path.read_text(encoding="utf-8", errors="replace"), timed_out) \
                if log_path.exists() else "crash"
            rs["reason"] = reason
            if reason in RETRYABLE and rs["attempts"] <= args.max_retries:
                rs["status"] = ST_PENDING
                log(f"  -> failed({reason})，原样重试（第 {rs['attempts']} 次，上限 {args.max_retries}）")
            else:
                rs["status"] = ST_FAILED
                log(f"  -> failed({reason})，不再重试")
                log(f"  stderr 尾部:\n{tail(log_path, 12)}")

        save_state(batch_dir, state)

    # ---------- 收尾 ----------
    counts: dict[str, int] = {}
    for rs in state["runs"].values():
        counts[rs["status"]] = counts.get(rs["status"], 0) + 1

    log("")
    log("=" * 72)
    log(f"批次 {batch_id} 结束: " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    log("BATCH DONE")
    log("=" * 72)
    return EXIT_OK


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log(f"[INTERNAL] run_batch.py 自身异常: {type(exc).__name__}: {exc}")
        sys.exit(EXIT_INTERNAL)
