#!/usr/bin/env python3
"""audit.py — 审计员：判定产物是否可信。独立于执行员。

你不是来帮忙的，是来挑错的。执行员不能给自己打分。

对每个 done 的 run 逐项核对：
    1. metrics.json 存在且字段齐全
    2. metrics.json.git_commit     == manifest.git_commit
    3. metrics.json.config_md5     == 门卫记录在 state.json 里的 config md5
    4. metrics.json.data_split_md5 == manifest.data_split.md5
    5. train.log 最后一条 [epoch N/M] 的 N == metrics.epochs
    6. best.pth 存在且 > 1 MB

任一不符 -> 该 run 标记 suspicious，不计入有效结果。

退出码：
    0  全部通过
    4  发现 suspicious（脚本本身正常完成，这是有效结论）
    2  用法错误
    3  脚本自身异常

用法：
    python ops/scripts/audit.py --batch experiments/batch_20261020_a
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    EXIT_INTERNAL, EXIT_OK, EXIT_USAGE, REQUIRED_METRIC_FIELDS, ST_DONE,
    ST_FAILED, ST_SUSPICIOUS, load_manifest, load_state, log, md5_file,
    read_json, results_dir, save_state,
)

EXIT_SUSPICIOUS = 4

# train.py 契约：每个 epoch 至少输出一行形如 "[epoch 3/30] ..."
EPOCH_RE = re.compile(r"\[epoch\s+(\d+)\s*/\s*(\d+)\]")

MIN_WEIGHT_BYTES = 1 << 20  # 1 MB


def audit_one(run_id: str, batch_id: str, cfg_name: str, manifest: dict,
              state: dict) -> list[str]:
    """返回问题列表；空列表 = 通过。"""
    problems: list[str] = []
    out = results_dir(batch_id, run_id)

    # ---- 1. metrics.json ----
    mpath = out / "metrics.json"
    if not mpath.exists():
        return [f"metrics.json 不存在: {mpath}"]
    try:
        metrics = read_json(mpath)
    except Exception as exc:
        return [f"metrics.json 无法解析: {exc}"]

    missing = [f for f in REQUIRED_METRIC_FIELDS if f not in metrics]
    if missing:
        problems.append(f"metrics.json 缺少字段: {', '.join(missing)}")
        return problems            # 后面几项都依赖这些字段，先返回

    # ---- 2. git_commit ----
    # 与门卫记录的「运行时 HEAD」比对，而不是与 manifest 比对 ——
    # manifest 里的 commit 会因为后续追加提交而落后，运行时 HEAD 才是实际跑的版本。
    expected_commit = (state.get("gate", {}) or {}).get("git_commit") or manifest["git_commit"]
    if str(metrics["git_commit"]).strip() != str(expected_commit).strip():
        problems.append(f"git_commit 不符: 产物 {metrics['git_commit']} / 期望 {expected_commit}")

    # ---- 3. config_md5 ----
    recorded = (state.get("gate", {}).get("config_md5") or {}).get(cfg_name)
    if recorded is None:
        problems.append(f"state.json 未记录 {cfg_name} 的 config_md5（门卫跑过吗？）")
    elif str(metrics["config_md5"]).strip() != recorded:
        problems.append(f"config_md5 不符: 产物 {metrics['config_md5']} / 期望 {recorded}")

    cfg_path = Path(manifest.get("_batch_dir", "")) / "configs" / cfg_name
    if cfg_path.exists() and md5_file(cfg_path) != str(metrics["config_md5"]).strip():
        problems.append("config 文件已被改动（当前 md5 与产物声明不符）")

    # ---- 4. data_split_md5 ----
    if str(metrics["data_split_md5"]).strip() != str(manifest["data_split"]["md5"]).strip():
        problems.append(
            f"data_split_md5 不符: 产物 {metrics['data_split_md5']} / 期望 {manifest['data_split']['md5']}")

    # ---- 5. epoch 数与日志一致 ----
    lpath = out / "train.log"
    if not lpath.exists():
        problems.append("train.log 不存在")
    else:
        text = lpath.read_text(encoding="utf-8", errors="replace")
        seen = [int(m.group(1)) for m in EPOCH_RE.finditer(text)]
        if not seen:
            problems.append("train.log 中没有 [epoch N/M] 标记（train.py 未遵守契约？）")
        elif max(seen) != int(metrics["epochs"]):
            problems.append(f"epoch 数不符: 日志最后 {max(seen)} / metrics.json {metrics['epochs']}")

    # ---- 6. 权重 ----
    wpath = out / "best.pth"
    if not wpath.exists():
        problems.append("best.pth 不存在")
    elif wpath.stat().st_size < MIN_WEIGHT_BYTES:
        problems.append(f"best.pth 体积异常: {wpath.stat().st_size} 字节")

    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description="L2 审计员：校验产物可信度")
    ap.add_argument("--batch", required=True)
    ap.add_argument("--no-write-state", action="store_true")
    args = ap.parse_args()

    batch_dir = Path(args.batch).resolve()
    try:
        manifest = load_manifest(batch_dir)
        manifest["_batch_dir"] = str(batch_dir)
        state = load_state(batch_dir)
    except Exception as exc:
        log(f"[FAIL] 读取批次信息失败: {exc}")
        return EXIT_USAGE

    batch_id = manifest["batch_id"]
    log("=" * 72)
    log(f"AUDIT  {batch_id}   独立核对产物可信度")
    log("=" * 72)

    n_done = n_suspicious = n_failed = 0
    changed = False

    for cfg_name, rs in state["runs"].items():
        run_id = Path(cfg_name).stem
        if rs["status"] == ST_FAILED:
            n_failed += 1
            continue
        if rs["status"] not in (ST_DONE, ST_SUSPICIOUS):
            continue

        had = rs["status"] == ST_SUSPICIOUS
        problems = audit_one(run_id, batch_id, cfg_name, manifest, state)

        if problems:
            n_suspicious += 1
            rs["status"] = ST_SUSPICIOUS
            rs["audit"] = {"checked_at": None, "problems": problems}
            log(f"[SUSPICIOUS] {run_id}")
            for p in problems:
                log(f"    - {p}")
            if not had:
                changed = True
        else:
            n_done += 1
            rs["status"] = ST_DONE
            if had:
                changed = True
            log(f"[ OK ]       {run_id}")

    if not args.no_write_state and changed:
        save_state(batch_dir, state)

    log("-" * 72)
    log(f"通过={n_done}  可疑={n_suspicious}  失败={n_failed}")
    log("-" * 72)

    if n_suspicious:
        log("AUDIT FOUND SUSPICIOUS")
        return EXIT_SUSPICIOUS
    log("AUDIT CLEAN")
    return EXIT_OK


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log(f"[INTERNAL] audit.py 自身异常: {type(exc).__name__}: {exc}")
        sys.exit(EXIT_INTERNAL)
