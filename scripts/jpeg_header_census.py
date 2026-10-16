"""jpeg_header_census.py - prove the container format holds for EVERY test image.

Decoding all 2218 images just to learn their JPEG variant is wasteful. Every JPEG keeps
its SOF/APP segments ahead of the entropy-coded scan, so reading the first few KB of each
entry is enough to census: baseline vs progressive, sample precision, component count,
chroma subsampling, quantisation tables, and which APPn metadata blocks are present.

Output: data_probe/jpeg_header_census.json
"""
from __future__ import annotations

import json
import struct
import sys
import zlib
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cxr_zip import PartialZip  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ZIP = Path(r"D:\cxr_first-1415ebddd687.zip.qkdownloading")
META = ROOT / "data_probe" / "meta" / "test.csv"
OUT = ROOT / "data_probe" / "jpeg_header_census.json"
PEEK = 8192

SOF_NAMES = {
    0xC0: "SOF0 baseline", 0xC1: "SOF1 ext-seq", 0xC2: "SOF2 progressive",
    0xC3: "SOF3 lossless", 0xC5: "SOF5", 0xC6: "SOF6", 0xC7: "SOF7",
    0xC9: "SOF9 arith", 0xCA: "SOF10 arith-prog", 0xCB: "SOF11",
    0xCD: "SOF13", 0xCE: "SOF14", 0xCF: "SOF15",
}


def parse_head(blob: bytes) -> dict:
    if blob[:2] != b"\xff\xd8":
        return {"ok": False, "why": "no SOI"}
    apps: list[str] = []
    sof = prec = ncomp = sampling = None
    dqt = 0
    restart = None
    i, n = 2, len(blob)
    while i + 4 <= n:
        if blob[i] != 0xFF:
            i += 1
            continue
        mk = blob[i + 1]
        if mk == 0xFF:
            i += 1
            continue
        if mk in (0xD8, 0x01) or 0xD0 <= mk <= 0xD7:
            i += 2
            continue
        if mk == 0xDA:
            break
        if mk == 0xD9:
            break
        seglen = struct.unpack_from(">H", blob, i + 2)[0]
        seg = blob[i + 4: i + 2 + seglen]
        if 0xE0 <= mk <= 0xEF:
            apps.append(f"APP{mk - 0xE0}")
        elif mk == 0xDB:
            dqt += 1
        elif mk in SOF_NAMES:
            sof = SOF_NAMES[mk]
            prec = seg[0]
            ncomp = seg[5]
            sampling = ",".join(
                f"{seg[6 + c * 3]}:{seg[7 + c * 3] >> 4}x{seg[7 + c * 3] & 0x0F}"
                for c in range(ncomp)
            )
        elif mk == 0xDD:
            restart = struct.unpack_from(">H", seg, 0)[0]
        i += 2 + seglen
    return {"ok": True, "sof": sof, "precision": prec, "components": ncomp,
            "sampling": sampling, "apps": apps, "dqt_segments": dqt,
            "restart_interval": restart}


def main() -> None:
    meta = pd.read_csv(META, dtype=str)
    meta["zip_path"] = ("cxr_first/test/" + meta.Subject_id + "/" + meta.Study_id
                        + "/" + meta.Dicom_id + ".jpg")
    pz = PartialZip(ZIP)
    ents = {e.name: e for e in pz.index() if not e.is_dir}
    print(f"zip entries={len(ents)}  meta rows={len(meta)}")

    rows = []
    with open(ZIP, "rb") as fh:
        for i, r in enumerate(meta.itertuples(index=False), 1):
            e = ents.get(r.zip_path)
            if e is None:
                rows.append({"dicom_id": r.Dicom_id, "ok": False, "why": "missing"})
                continue
            fh.seek(e.data_start)
            raw = fh.read(min(65536, e.csize))
            if e.method == 8:
                # deflate-compressed entry: inflate a prefix to reach the JPEG header
                head = zlib.decompressobj(-zlib.MAX_WBITS).decompress(raw)[:PEEK]
            else:
                head = raw[:PEEK]
            d = parse_head(head)
            d["dicom_id"] = r.Dicom_id
            d["view"] = r.ViewPosition or "(blank)"
            d["rows"] = int(r.Rows)
            d["cols"] = int(r.Columns)
            rows.append(d)
            if i % 500 == 0:
                print(f"  {i}/{len(meta)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    print("\n=== census over", len(rows), "test images ===")
    print("parse ok      :", Counter(r.get("ok") for r in rows))
    print("SOF variant   :", Counter(r.get("sof") for r in rows))
    print("precision(bits):", Counter(r.get("precision") for r in rows))
    print("components    :", Counter(r.get("components") for r in rows))
    print("sampling      :", Counter(r.get("sampling") for r in rows))
    print("APP blocks    :", Counter(tuple(r.get("apps") or []) for r in rows))
    print("DQT segments  :", Counter(r.get("dqt_segments") for r in rows))
    print("restart intvl :", Counter(r.get("restart_interval") for r in rows))
    print("->", OUT)


if __name__ == "__main__":
    main()
