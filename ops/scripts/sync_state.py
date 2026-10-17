#!/usr/bin/env python3
"""sync_state.py — 把 results/ 的实际产物同步回 state.json。

为什么需要它：
    本地用 run_batch.py 时，它自己维护 state.json。但在 Slurm 上跑时，
    每个 run 是一个独立的 sbatch 作业，谁都不负责回写状态。于是
    audit.py 看到的全是 pending，什么都不会审计。

    这个脚本扫描 results/<batch_id>/<run_id>/，用**产物是否存在**反推状态，
    然后回填 state.json。它不判断产物对不对（那是 audit 的事），只判断有没有。

用法：
    python ops/scripts/sync_state.py --batch experiments/batch_20261017_a
    python ops/scripts/sync_state.py --batch ... --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    EXIT_INTERNAL, EXIT_OK, EXIT_USAGE, ST_DONE, ST_FAILED, ST_PENDING,
    ST_RUNNING, ST_SUSPICIOUS, load_manifest, load_state, log, now_iso,
    results_dir, save_state,
)


def has_metrics(p: Path) -> bool:
    if not p.exists():
        return False
    try:
        json.loads(p.read_text(encoding="utf-8"))
        return True
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="把 results 产物同步回 state.json")
    ap.add_argument("--batch", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    batch_dir = Path(args.batch).resolve()
    try:
        manifest = load_manifest(batch_dir)
        state = load_state(batch_dir)
    except Exception as exc:
        log(f"[FAIL] 读取批次信息失败: {exc}")
        return EXIT_USAGE

    batch_id = manifest["batch_id"]
    log("=" * 70)
    log(f"SYNC  {batch_id}")
    log("=" * 70)

    changed = 0
    for cfg_name, rs in state["runs"].items():
        run_id = Path(cfg_name).stem
        out = results_dir(batch_id, run_id)
        mpath = out / "metrics.json"
        lpath = out / "train.log"

        before = rs["status"]
        if rs["status"] == ST_SUSPICIOUS:
            continue                       # 审计结论不被同步覆盖

        if has_metrics(mpath):
            rs["status"] = ST_DONE
            rs["exit_code"] = 0
            rs["ended_at"] = rs.get("ended_at") or now_iso()
        elif lpath.exists():
            # 有日志但没有可用 metrics —— 跑到一半挂了
            rs["status"] = ST_FAILED
            rs["reason"] = rs.get("reason") or "no_metrics"
        else:
            rs["status"] = ST_PENDING

        if rs["status"] != before:
            changed += 1
            log(f"  {run_id:<42} {before:<10} -> {rs['status']}")
        else:
            log(f"  {run_id:<42} {rs['status']:<10} (未变)")

    if args.dry_run:
        log("\n[dry-run] 未写入 state.json")
        return EXIT_OK

    if changed:
        save_state(batch_dir, state)
        log(f"\n已更新 {changed} 个 run 的状态")
    else:
        log("\n状态无变化")

    counts: dict[str, int] = {}
    for rs in state["runs"].values():
        counts[rs["status"]] = counts.get(rs["status"], 0) + 1
    log("汇总: " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    log("SYNC DONE")
    return EXIT_OK


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log(f"[INTERNAL] sync_state.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(EXIT_INTERNAL)
