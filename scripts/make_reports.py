"""make_reports.py - 把 data_probe/ 下的实测结果脱敏后输出到 reports/，供入库。

为什么要脱敏：
    官网规定「本次大赛提供的全部数据、信息等，未经允许，任何人不可以任何形式
    使用、传播、披露、授权他人使用」。subject_id / study_id / dicom_id 属于
    比赛提供的元数据，把带 id 的逐图记录提交到 git 等同于「披露」。
    因此入库版本只保留**聚合统计与格式结论**，不保留任何标识符。

入库策略：
    reports/*.json   -> 脱敏后的逐样本测量结果（无 id）
    reports/summary.json -> 聚合摘要（纯统计，无 id）
    reports/sample_format_digest.md -> 人读的结论摘要

用法：
    python scripts/make_reports.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBE = ROOT / "data_probe"
OUT = ROOT / "reports"

# 需要剔除的标识符字段
ID_FIELDS = ("dicom_id", "subject_id", "study_id", "file", "zip_path")


def scrub(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in ID_FIELDS}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # ---------- 1. 样本测量（逐张，无 id） ----------
    src = PROBE / "sample_measurements.json"
    if src.exists():
        rows = json.loads(src.read_text(encoding="utf-8"))
        clean = [scrub(r) for r in rows]
        (OUT / "sample_measurements.json").write_text(
            json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(f"sample_measurements.json ({len(clean)} 条)")

    # ---------- 2. JPEG 头普查（逐张，无 id） ----------
    src = PROBE / "jpeg_header_census.json"
    if src.exists():
        rows = json.loads(src.read_text(encoding="utf-8"))
        clean = [scrub(r) for r in rows]
        (OUT / "jpeg_header_census.json").write_text(
            json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(f"jpeg_header_census.json ({len(clean)} 条)")

    # ---------- 3. 聚合摘要 ----------
    summary: dict = {}
    meas_path = OUT / "sample_measurements.json"
    cens_path = OUT / "jpeg_header_census.json"

    if cens_path.exists():
        cens = json.loads(cens_path.read_text(encoding="utf-8"))
        summary["jpeg_census"] = {
            "n_images": len(cens),
            "parse_ok": dict(Counter(r.get("ok") for r in cens)),
            "sof_variant": dict(Counter(r.get("sof") for r in cens)),
            "precision_bits": dict(Counter(r.get("precision") for r in cens)),
            "components": dict(Counter(r.get("components") for r in cens)),
            "app_blocks": {str(k): v for k, v in
                           Counter(tuple(r.get("apps") or []) for r in cens).items()},
            "dqt_segments": dict(Counter(r.get("dqt_segments") for r in cens)),
            "view_position": dict(Counter(r.get("view") for r in cens)),
        }
        dims = Counter((r.get("rows"), r.get("cols")) for r in cens if r.get("rows"))
        summary["jpeg_census"]["distinct_hw_pairs"] = len(dims)
        summary["jpeg_census"]["top_sizes"] = [
            {"rows": r, "cols": c, "n": n} for (r, c), n in dims.most_common(10)]
        summary["jpeg_census"]["landscape"] = sum(1 for r in cens if r.get("cols", 0) > r.get("rows", 0))
        summary["jpeg_census"]["portrait"] = sum(1 for r in cens if r.get("rows", 0) > r.get("cols", 0))
        summary["jpeg_census"]["square"] = sum(1 for r in cens if r.get("rows") == r.get("cols"))

    if meas_path.exists():
        meas = json.loads(meas_path.read_text(encoding="utf-8"))
        borders = [r["border_px"] for r in meas]
        summary["sample_measurements"] = {
            "n": len(meas),
            "pil_modes": dict(Counter(r["pil_mode"] for r in meas)),
            "all_grayscale": all(r["is_grayscale_content"] for r in meas),
            "csv_matches_pixels": dict(Counter(r["csv_matches_pixels"] for r in meas)),
            "unique_levels_min": min(r["unique_levels"] for r in meas),
            "unique_levels_max": max(r["unique_levels"] for r in meas),
            "with_any_border": sum(1 for b in borders if any(b.values())),
            "border_max_px": {k: max(b[k] for b in borders) for k in
                              ("top", "bottom", "left", "right")},
        }

    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    written.append("summary.json")

    print("已生成（已脱敏，无 id）：")
    for w in written:
        print(f"  reports/{w}")
    print(f"\n剔除字段：{', '.join(ID_FIELDS)}")


if __name__ == "__main__":
    main()
