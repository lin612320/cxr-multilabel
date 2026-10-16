#!/usr/bin/env python3
"""report.py — 汇总员：把结果整理成可回传的文本产物。

产出（都在批次目录下）：
    SUMMARY.csv   所有 run 的指标一览，按 macro_auc 降序；suspicious / failed 单独标注
    FAILED.md     失败与可疑 run 的清单，含原因与日志尾部

只回传文本。权重（best.pth）默认不打包 —— GitHub 单文件上限 100 MB，
需要时另走 --tar 或网盘。

用法：
    python ops/scripts/report.py --batch experiments/batch_20261020_a
    python ops/scripts/report.py --batch ... --tar
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    EXIT_INTERNAL, EXIT_OK, EXIT_USAGE, ST_DONE, ST_FAILED, ST_PENDING,
    ST_RUNNING, ST_SUSPICIOUS, load_manifest, load_state, log, now_iso,
    read_json, results_dir, save_state,
)

AUC_COLS = [str(i) for i in range(1, 11)]


def tail(path: Path, n: int = 10) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return "(无日志)"


def collect(batch_dir: Path, manifest: dict, state: dict) -> list[dict]:
    batch_id = manifest["batch_id"]
    rows: list[dict] = []
    for cfg_name, rs in state["runs"].items():
        run_id = Path(cfg_name).stem
        out = results_dir(batch_id, run_id)
        row = {
            "run_id": run_id,
            "status": rs["status"],
            "macro_auc": "",
            "macro_f1": "",
            "epochs": "",
            "minutes": "",
            "attempts": rs.get("attempts", 0),
            "reason": rs.get("reason") or "",
        }
        for c in AUC_COLS:
            row[f"auc_{c}"] = ""

        mpath = out / "metrics.json"
        if mpath.exists():
            try:
                m = read_json(mpath)
                row["macro_auc"] = m.get("macro_auc", "")
                row["macro_f1"] = m.get("macro_f1", "")
                row["epochs"] = m.get("epochs", "")
                row["minutes"] = m.get("minutes", "")
                pca = m.get("per_class_auc") or {}
                for c in AUC_COLS:
                    if c in pca:
                        row[f"auc_{c}"] = pca[c]
            except Exception:
                row["reason"] = (row["reason"] + " metrics.json 解析失败").strip()

        rows.append(row)

    def sort_key(r: dict):
        try:
            return (0, -float(r["macro_auc"]))
        except Exception:
            return (1, 0.0)

    rows.sort(key=sort_key)
    return rows


def write_summary(batch_dir: Path, rows: list[dict]) -> Path:
    p = batch_dir / "SUMMARY.csv"
    fields = ["run_id", "status", "macro_auc", "macro_f1"] + [f"auc_{c}" for c in AUC_COLS] + \
             ["epochs", "minutes", "attempts", "reason"]
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    return p


def write_failed(batch_dir: Path, manifest: dict, state: dict, rows: list[dict]) -> Path:
    batch_id = manifest["batch_id"]
    bad = [r for r in rows if r["status"] in (ST_FAILED, ST_SUSPICIOUS)]
    ok = [r for r in rows if r["status"] == ST_DONE]
    other = [r for r in rows if r["status"] in (ST_PENDING, ST_RUNNING)]

    lines: list[str] = [
        f"# {batch_id} — 失败与可疑清单",
        "",
        f"- 生成时间：{now_iso()}",
        f"- 总计：{len(rows)}　通过 {len(ok)}　失败/可疑 {len(bad)}　未完成 {len(other)}",
        "",
    ]

    if not bad:
        lines += ["**本次批次没有失败或可疑的 run。**", ""]
    else:
        lines += ["| run_id | 状态 | 原因 | 尝试 |", "|---|---|---|---|"]
        for r in bad:
            lines.append(f"| `{r['run_id']}` | {r['status']} | {r['reason'] or '-'} | {r['attempts']} |")
        lines.append("")
        lines += ["## 日志尾部（各 10 行）", ""]
        for r in bad:
            lp = results_dir(batch_id, r["run_id"]) / "train.log"
            lines += [f"### {r['run_id']}　({r['status']} / {r['reason'] or '-'})", "",
                      "```", tail(lp, 10), "```", ""]

    if other:
        lines += ["## 未完成的 run", ""]
        for r in other:
            lines.append(f"- `{r['run_id']}` — {r['status']}")
        lines.append("")

    p = batch_dir / "FAILED.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description="L2 汇总员：生成 SUMMARY.csv / FAILED.md")
    ap.add_argument("--batch", required=True)
    ap.add_argument("--tar", action="store_true", help="额外打包 results（含权重，慎用）")
    args = ap.parse_args()

    batch_dir = Path(args.batch).resolve()
    try:
        manifest = load_manifest(batch_dir)
        state = load_state(batch_dir)
    except Exception as exc:
        log(f"[FAIL] 读取批次信息失败: {exc}")
        return EXIT_USAGE

    batch_id = manifest["batch_id"]
    rows = collect(batch_dir, manifest, state)

    sp = write_summary(batch_dir, rows)
    fp = write_failed(batch_dir, manifest, state, rows)

    log("=" * 72)
    log(f"REPORT  {batch_id}")
    log("=" * 72)
    log(f"{'run_id':<36}{'status':<12}{'macro_auc':>10}{'epochs':>8}{'min':>7}")
    log("-" * 72)
    for r in rows:
        log(f"{r['run_id']:<36}{r['status']:<12}{str(r['macro_auc'])[:9]:>10}"
            f"{str(r['epochs']):>8}{str(r['minutes']):>7}")
    log("-" * 72)
    log(f"-> {sp.name}")
    log(f"-> {fp.name}")

    if args.tar:
        import tarfile
        tarp = batch_dir / f"results_{batch_id}.tar.gz"
        rd = results_dir(batch_id)
        with tarfile.open(tarp, "w:gz") as tf:
            if rd.exists():
                tf.add(rd, arcname=f"results/{batch_id}")
        log(f"-> {tarp.name}  ({tarp.stat().st_size / 1024**2:.1f} MB)")

    log("REPORT DONE")
    return EXIT_OK


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log(f"[INTERNAL] report.py 自身异常: {type(exc).__name__}: {exc}")
        sys.exit(EXIT_INTERNAL)
