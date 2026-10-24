#!/usr/bin/env python3
"""make_cache.py — 把 33,984 张 JPEG 预解码成固定尺寸的 npy 缓存。

为什么必须做：
    原图 2.2–15.1 Mpx、486 种尺寸，在线解码一张 3056×2544 的 JPEG 约需 55ms。
    一个 epoch 30,344 张 → 单核 28 分钟。而 DenseNet-121 @320 在 A100 上跑一个
    epoch 只要 1 分钟。**数据加载比 GPU 慢 3.5 倍，GPU 全程空转。**
    缓存成 npy 后读一张约 0.1ms，8 核可喂到每秒 8000 张以上。

预处理流程（每张）：
    1. 按灰度读 JPEG（原图就是 8-bit 单通道 SOF0，无需通道转换）
    2. 裁掉四边「整行/整列全黑」的硬补边，上限为短边的 15%
       —— 上限是为了保护影像自身的暗边（实测仅 1px 宽），避免把肺尖剪掉
    3. 直接拉伸到 size×size（不走 letterbox：我们刚把黑边裁掉，
       再补黑边没有意义；CheXpert 官方 baseline 也是直接 resize）
    4. 写入 memory-mapped uint8 数组

用法：
    # 先抽 200 张试跑并导出 PNG，肉眼确认裁边效果
    python scripts/make_cache.py --data D:\\cxr_data --out cache/v1_384 \\
        --size 384 --limit 200 --dump-samples 8 --dump-dir cache/_preview

    # 确认无误后全量
    python scripts/make_cache.py --data D:\\cxr_data --out cache/v1_384 --size 384
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DARK = 12          # 像素值 <= 此值视为「黑」
CROP_CAP_FRAC = 0.15   # 单边最多裁掉短边的 15%
MIN_SIDE = 32          # 裁完小于这个就放弃裁剪

# ---- 由 worker 进程共享 ----
_MM = None
_PARAMS: dict = {}


def log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "utf-8"
        print(msg.encode(enc, "replace").decode(enc, "replace"), flush=True)


def run_len(mask: np.ndarray) -> int:
    """从头开始连续为 True 的长度。"""
    if not mask.any():
        return 0
    idx = np.argmin(mask)          # 第一个 False 的位置；全 True 时为 0
    return int(idx) if not mask[idx] else int(mask.size)


def crop_black(arr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """裁掉四边连续全黑的边带，返回 (裁剪后图像, (top,bottom,left,right))。"""
    h, w = arr.shape
    d = arr <= DARK
    top = run_len(d.all(axis=1))
    bottom = run_len(d.all(axis=1)[::-1])
    left = run_len(d.all(axis=0))
    right = run_len(d.all(axis=0)[::-1])

    cap = int(min(h, w) * CROP_CAP_FRAC)
    top, bottom, left, right = (min(x, cap) for x in (top, bottom, left, right))

    if h - top - bottom < MIN_SIDE or w - left - right < MIN_SIDE:
        return arr, (0, 0, 0, 0)     # 安全阀：裁过头就放弃
    return arr[top:h - bottom, left:w - right], (top, bottom, left, right)


def _init_worker(npy_path: str, shape: tuple, base: str, size: int, pad: bool) -> None:
    global _MM, _PARAMS
    _MM = np.lib.format.open_memmap(npy_path, mode="r+", dtype=np.uint8, shape=shape)
    _PARAMS = {"base": base, "size": size, "pad": pad}


def _fit_pad(cropped: np.ndarray, size: int) -> np.ndarray:
    """保持长宽比：长边缩到 size，短边按比例缩，然后居中补黑边到 size×size。

    为什么需要它（老师方向 3）：默认的 direct-stretch 把每张图**硬拉成正方形**，
    而 AP 便携片的长宽比和标准 PA 差得很远 —— 心影、膈肌的相对位置会被拉变形。
    我们是靠形状认病的，形变就是系统性的标签噪声。
    补黑边则保持几何不变，代价是有效像素变少。
    """
    h, w = cropped.shape
    scale = size / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    nw, nh = min(nw, size), min(nh, size)
    small = np.asarray(Image.fromarray(cropped).resize((nw, nh), Image.LANCZOS,
                                                       reducing_gap=2.0))
    out = np.zeros((size, size), dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = small
    return out


def _work(item: tuple[int, str]) -> tuple[int, bool, tuple[int, int, int, int], str]:
    idx, rel = item
    base, size = _PARAMS["base"], _PARAMS["size"]
    pad = _PARAMS.get("pad", False)
    path = Path(base) / rel
    try:
        with Image.open(path) as im:
            arr = np.asarray(im.convert("L"))
        cropped, box = crop_black(arr)
        if pad:
            out = _fit_pad(cropped, size)
        else:
            # reducing_gap 让 PIL 对大幅降采样先做一次快速缩略再精修，
            # 3056→384 这种 8 倍降采样能快 2-3 倍，画质差异可忽略。
            out = np.asarray(
                Image.fromarray(cropped).resize((size, size), Image.LANCZOS, reducing_gap=2.0))
        _MM[idx] = out
        return idx, True, box, ""
    except Exception as exc:
        _MM[idx] = 0
        return idx, False, (0, 0, 0, 0), f"{type(exc).__name__}: {exc}"


def build_entries(data_root: Path) -> list[dict]:
    """收集全部图片条目，顺序固定（split → study → dicom），保证索引可复现。"""
    split_order = {"train": 0, "valid": 1, "test": 2}
    entries: list[dict] = []
    for split, fn in (("train", "train.csv"), ("valid", "valid.csv"), ("test", "test.csv")):
        p = data_root / "cxr_first" / fn
        if not p.exists():
            log(f"[WARN] 缺少 {p}")
            continue
        df = pd.read_csv(p, dtype=str)
        for r in df.itertuples(index=False):
            entries.append({
                "split": split,
                "study": r.Study_id,
                "dicom": r.Dicom_id,
                "subject": r.Subject_id,
                "rel": f"cxr_first/{split}/{r.Subject_id}/{r.Study_id}/{r.Dicom_id}.jpg",
                "_k": (split_order[split], r.Study_id, r.Dicom_id),
            })
    entries.sort(key=lambda e: e["_k"])
    for i, e in enumerate(entries):
        e.pop("_k")
        e["i"] = i
    return entries


def main() -> int:
    ap = argparse.ArgumentParser(description="预解码缓存构建")
    ap.add_argument("--data", required=True, help="解压后的父目录（含 cxr_first/）")
    ap.add_argument("--out", required=True, help="缓存输出目录")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张（试跑用）")
    ap.add_argument("--pad", action="store_true",
                    help="保持长宽比：长边缩到 size，短边按比例缩，居中补黑边（老师方向 3）")
    ap.add_argument("--dump-samples", type=int, default=0, help="导出 N 张预处理结果 PNG")
    ap.add_argument("--dump-dir", default=None)
    args = ap.parse_args()

    data_root = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    size = args.size

    t0 = time.time()
    entries = build_entries(data_root)
    if not entries:
        log("[FAIL] 没有收集到任何图片条目")
        return 2
    if args.limit:
        entries = entries[: args.limit]
    n = len(entries)
    log(f"条目 {n:,}；目标尺寸 {size}×{size}；进程 {args.workers}；几何 = "
        + ("pad-aspect（保长宽比，补黑边）" if args.pad else "direct-stretch（拉成正方形）"))
    log(f"预计输出 {n * size * size / 2**30:.2f} GiB")

    npy_path = out_dir / "images.npy"
    mm = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.uint8, shape=(n, size, size))
    mm.flush()
    del mm

    items = [(e["i"], e["rel"]) for e in entries]
    boxes: list[tuple[int, int, int, int]] = []
    errors: list[str] = []
    done = 0

    with mp.Pool(args.workers, initializer=_init_worker,
                 initargs=(str(npy_path), (n, size, size), str(data_root), size,
                           bool(args.pad))) as pool:
        for idx, ok, box, err in pool.imap_unordered(_work, items, chunksize=64):
            done += 1
            if ok:
                boxes.append(box)
            else:
                errors.append(f"{entries[idx]['rel']}: {err}")
            if done % 2000 == 0 or done == n:
                el = time.time() - t0
                rate = done / el if el else 0
                eta = (n - done) / rate if rate else 0
                log(f"  {done:,}/{n:,}  {rate:.0f} 张/s  已用 {el:.0f}s  预计再 {eta:.0f}s")

    # ---- 统计 ----
    stats: dict = {}
    if boxes:
        b = np.array(boxes)
        stats["crop"] = {
            "n": int(len(b)),
            "any_cropped": int((b.sum(axis=1) > 0).sum()),
            "top_max": int(b[:, 0].max()), "bottom_max": int(b[:, 1].max()),
            "left_max": int(b[:, 2].max()), "right_max": int(b[:, 3].max()),
        }

    meta = {
        "version": f"cache_v1_{size}",
        "size": size,
        "dtype": "uint8",
        "n": n,
        "crop_cap_frac": CROP_CAP_FRAC,
        "dark_threshold": DARK,
        "resize": ("LANCZOS pad-aspect (long side=" + str(size) + ", centered black pad)"
                   if args.pad else "LANCZOS direct-stretch"),
        "entries_by_split": {s: sum(1 for e in entries if e["split"] == s)
                             for s in ("train", "valid", "test")},
        "stats": stats,
        "errors": errors[:50],
        "n_errors": len(errors),
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "index.json").write_text(
        json.dumps(entries, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    log("")
    log("=" * 72)
    log(f"完成：{n:,} 张，失败 {len(errors)} 张，用时 {(time.time() - t0) / 60:.1f} 分钟")
    if stats.get("crop"):
        c = stats["crop"]
        log(f"裁剪：{c['any_cropped']}/{c['n']} 张发生过裁剪")
        log(f"      最大边带 top={c['top_max']} bottom={c['bottom_max']} "
            f"left={c['left_max']} right={c['right_max']}")
    if errors:
        log("失败样例：")
        for e in errors[:5]:
            log("  " + e)
    log(f"-> {npy_path}  ({npy_path.stat().st_size / 2**30:.2f} GiB)")
    log(f"-> {out_dir / 'meta.json'}")
    log(f"-> {out_dir / 'index.json'}")

    # ---- 导出预览 PNG（肉眼验证裁边） ----
    if args.dump_samples and args.dump_dir:
        dd = Path(args.dump_dir)
        dd.mkdir(parents=True, exist_ok=True)
        mm = np.lib.format.open_memmap(npy_path, mode="r")
        for k in range(min(args.dump_samples, n)):
            Image.fromarray(mm[k]).save(dd / f"{k:02d}_{entries[k]['split']}_{entries[k]['dicom']}.png")
        log(f"-> 预览图 {args.dump_samples} 张: {dd}")
        del mm

    return 0 if not errors else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log(f"[INTERNAL] make_cache.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(3)
