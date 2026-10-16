"""inspect_samples.py - stratified sample of the contest CXR images + format measurement.

Extracts a representative slice of the test split straight out of the still-downloading
zip, then measures the actual on-disk format (JPEG structure, bit depth, grayscale-ness,
letterbox padding, dynamic range) instead of guessing from the spec.

Outputs:
    data_probe/format_samples/*.jpg
    data_probe/sample_measurements.json
"""
from __future__ import annotations

import io
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cxr_zip import PartialZip  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ZIP = Path(r"D:\cxr_first-1415ebddd687.zip.qkdownloading")
META = ROOT / "data_probe" / "meta" / "test.csv"
OUT_DIR = ROOT / "data_probe" / "format_samples"
JSON_OUT = ROOT / "data_probe" / "sample_measurements.json"
PER_VIEW = 5
DARK = 12  # pixel value at or below which a pixel counts as letterbox black

SOF_NAMES = {
    0xC0: "SOF0 baseline",
    0xC1: "SOF1 extended-sequential",
    0xC2: "SOF2 progressive",
    0xC3: "SOF3 lossless",
    0xC5: "SOF5",
    0xC6: "SOF6",
    0xC7: "SOF7",
    0xC9: "SOF9 arithmetic",
    0xCA: "SOF10 arithmetic-progressive",
}


def jpeg_markers(blob: bytes) -> dict:
    """Parse the JPEG segment chain to recover SOF/APP structure."""
    if blob[:2] != b"\xff\xd8":
        return {"error": "not a JPEG (no SOI)"}
    out: dict = {"apps": [], "sof": None, "components": None,
                 "precision": None, "sampling": None, "n_segments": 0}
    i = 2
    n = len(blob)
    while i + 4 <= n:
        if blob[i] != 0xFF:
            i += 1
            continue
        marker = blob[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if marker == 0xDA:  # start of scan -> headers done
            out["n_segments"] += 1
            break
        if marker == 0xD9:
            break
        seg_len = struct.unpack_from(">H", blob, i + 2)[0]
        seg = blob[i + 4: i + 2 + seg_len]
        out["n_segments"] += 1
        if 0xE0 <= marker <= 0xEF:
            out["apps"].append(f"APP{marker - 0xE0}")
        if marker in SOF_NAMES:
            out["sof"] = SOF_NAMES[marker]
            out["precision"] = seg[0]
            out["components"] = seg[5]
            comps = []
            for c in range(out["components"]):
                cid, samp, _q = seg[6 + c * 3: 9 + c * 3]
                comps.append(f"id{cid}:{samp >> 4}x{samp & 0x0F}")
            out["sampling"] = ",".join(comps)
        i += 2 + seg_len
    return out


def border_px(arr: np.ndarray) -> dict:
    """Widths of fully-dark letterbox bands on each side, in pixels."""
    d = arr <= DARK
    if arr.ndim == 3:
        d = d.all(axis=2)
    h, w = d.shape

    def run_from(seq):
        k = 0
        for v in seq:
            if not v:
                break
            k += 1
        return k

    return {
        "top": run_from(d.all(axis=1)),
        "bottom": run_from(d.all(axis=1)[::-1]),
        "left": run_from(d.all(axis=0)),
        "right": run_from(d.all(axis=0)[::-1]),
    }


def _s(v) -> str:
    """NaN-safe string cell."""
    if v is None:
        return ""
    if isinstance(v, float) and np.isnan(v):
        return ""
    return str(v).strip()


def measure(path: Path, row: pd.Series) -> dict:
    blob = path.read_bytes()
    with Image.open(io.BytesIO(blob)) as im:
        im.load()
        mode, size = im.mode, im.size
        info = dict(im.info)
        arr = np.asarray(im)

    if arr.ndim == 3:
        gray = bool(np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2]))
        lum = arr[..., 0]
    else:
        gray = True
        lum = arr

    uniq = np.unique(lum)
    b = border_px(arr)
    h, w = lum.shape
    return {
        "file": path.name,
        "dicom_id": _s(row.get("Dicom_id")),
        "subject_id": _s(row.get("Subject_id")),
        "study_id": _s(row.get("Study_id")),
        "view_position_csv": _s(row.get("ViewPosition")) or "(blank)",
        "orientation_csv": _s(row.get("PatientOrientation")) or "(blank)",
        "csv_rows_cols": [int(row["Rows"]), int(row["Columns"])],
        "file_bytes": len(blob),
        "pil_mode": mode,
        "pil_size_wh": [size[0], size[1]],
        "csv_matches_pixels": [int(row["Rows"]), int(row["Columns"])] == [size[1], size[0]],
        "aspect_w_over_h": round(size[0] / size[1], 4),
        "is_grayscale_content": gray,
        "bit_depth_effective": int(np.ceil(np.log2(int(uniq.max()) + 1))) if uniq.size else 0,
        "unique_levels": int(uniq.size),
        "min": int(lum.min()), "max": int(lum.max()),
        "mean": round(float(lum.mean()), 2),
        "p01": int(np.percentile(lum, 1)), "p50": int(np.percentile(lum, 50)),
        "p99": int(np.percentile(lum, 99)),
        "frac_le12": round(float((lum <= DARK).mean()), 4),
        "frac_ge250": round(float((lum >= 250).mean()), 4),
        "border_px": b,
        "jpeg": jpeg_markers(blob),
        "has_exif": "exif" in info,
        "has_icc": "icc_profile" in info,
        "icc_bytes": len(info.get("icc_profile") or b""),
        "jfif": info.get("jfif"),
        "dpi": info.get("dpi"),
        "progressive_pil": bool(info.get("progressive") or info.get("progression")),
        "quant_tables": len(getattr(im, "quantization", {}) or {}),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(META, dtype=str)
    print(f"test.csv rows={len(meta)}")

    pz = PartialZip(ZIP)
    entries = pz.index()
    print(f"zip entries={len(entries)}  size={pz.size / 2**30:.3f} GB")
    by_name = {e.name: e for e in entries if not e.is_dir}

    meta["_path"] = (
        "cxr_first/test/" + meta["Subject_id"] + "/" + meta["Study_id"] + "/" + meta["Dicom_id"] + ".jpg"
    )
    meta["_avail"] = meta["_path"].isin(by_name)
    print(f"available in archive: {int(meta['_avail'].sum())}/{len(meta)}")
    meta = meta[meta["_avail"]].copy()

    # ---- stratified pick: every ViewPosition, plus size extremes ----
    picks: list[pd.Series] = []
    for vp, grp in meta.groupby("ViewPosition", dropna=False):
        area = grp["Rows"].astype(int) * grp["Columns"].astype(int)
        g = grp.assign(_a=area).sort_values("_a")
        idx = np.unique(np.linspace(0, len(g) - 1, min(PER_VIEW, len(g))).astype(int))
        picks.extend(g.iloc[idx].to_dict(orient="records"))
    area_all = meta["Rows"].astype(int) * meta["Columns"].astype(int)
    picks.append(meta.loc[area_all.idxmin()].to_dict())
    picks.append(meta.loc[area_all.idxmax()].to_dict())

    seen: set[str] = set()
    deduped = []
    for p in picks:
        if p["Dicom_id"] in seen:
            continue
        seen.add(p["Dicom_id"])
        deduped.append(p)
    print(f"stratified sample = {len(deduped)} images")

    results = []
    for i, r in enumerate(deduped, 1):
        row = pd.Series(r)
        ent = by_name[row["_path"]]
        dest = OUT_DIR / f"{row['Dicom_id']}.jpg"
        if not dest.exists():
            pz.extract(ent, dest)
        m = measure(dest, row)
        m["zip_method"] = ent.method
        m["zip_csize"] = ent.csize
        results.append(m)
        print(f"  [{i:>2}/{len(deduped)}] {row['Dicom_id']}  {m['pil_mode']:>4} "
              f"{m['pil_size_wh'][0]}x{m['pil_size_wh'][1]}  vp={m['view_position_csv']:<8} "
              f"gray={m['is_grayscale_content']}")

    JSON_OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {JSON_OUT}")

    # ---- aggregate ----
    print("\n=== aggregate ===")
    print("modes:", dict(Counter(r["pil_mode"] for r in results)))
    print("all grayscale content:", all(r["is_grayscale_content"] for r in results))
    print("csv Rows/Columns == pixel size:", Counter(r["csv_matches_pixels"] for r in results))
    print("jpeg SOF:", dict(Counter(r["jpeg"]["sof"] for r in results)))
    print("jpeg precision(bits):", dict(Counter(r["jpeg"]["precision"] for r in results)))
    print("jpeg components:", dict(Counter(r["jpeg"]["components"] for r in results)))
    print("jpeg sampling:", dict(Counter(r["jpeg"]["sampling"] for r in results)))
    print("APP markers:", dict(Counter(tuple(r["jpeg"]["apps"]) for r in results)))
    print("progressive(header):", dict(Counter(r["progressive_pil"] for r in results)))
    print("quant tables:", dict(Counter(r["quant_tables"] for r in results)))
    print("has_exif:", dict(Counter(r["has_exif"] for r in results)))
    print("has_icc:", dict(Counter(r["has_icc"] for r in results)))
    print("zip method:", dict(Counter(r["zip_method"] for r in results)))
    print("unique_levels min/median:", min(r["unique_levels"] for r in results),
          int(np.median([r["unique_levels"] for r in results])))
    print("min px: min over set =", min(r["min"] for r in results))
    print("max px: max over set =", max(r["max"] for r in results))
    print("frac>=250 median:", round(float(np.median([r["frac_ge250"] for r in results])), 4))
    for side in ("top", "bottom", "left", "right"):
        vals = [r["border_px"][side] for r in results]
        print(f"border {side:<7} min={min(vals):<5} median={int(np.median(vals)):<5} max={max(vals)}")
    print("has_any_border(>0):", sum(1 for r in results if any(r["border_px"].values())), "/", len(results))


if __name__ == "__main__":
    main()
