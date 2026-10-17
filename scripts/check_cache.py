#!/usr/bin/env python3
"""check_cache.py — 校验 npy 缓存，并实测 DataLoader 吞吐。

存在的理由：L2 那边有 208 张卡，但如果缓存是坏的或太慢，GPU 会空转几小时
才被发现。这个脚本在烧算力之前跑一次，几十秒给出结论。

检查项：
    1. 完整性：images.npy 形状 与 index.json 条目数一致
    2. 计数：各 split 图片数
    3. 像素：抽样统计，确认不是全黑/全白/单值
    4. 标签：同一 study 的多张图标签必须一致
    5. 隔离：CV 折内 train / val 患者零交集
    6. 吞吐：实测 DataLoader 每秒能喂多少张

用法：
    python scripts/check_cache.py --cache cache/v1_384 --folds splits/cv5.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.dataset import CXRCache, build_datasets  # noqa: E402


def log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "utf-8"
        print(msg.encode(enc, "replace").decode(enc, "replace"), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="缓存校验 + 吞吐实测")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--data", default=None, help="数据根目录（用于标签校验）")
    ap.add_argument("--folds", default=None, help="cv5.json（用于隔离校验）")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sample", type=int, default=4000)
    args = ap.parse_args()

    ok = True
    log("=" * 74)
    log(f"CACHE CHECK  {args.cache}")
    log("=" * 74)

    cache = CXRCache(args.cache)
    S = cache.size
    log(f"[ OK ] 载入缓存  size={S}  条目={len(cache.entries):,}  "
        f"数组形状={cache.images.shape}")

    # 1. 完整性
    if cache.images.shape != (len(cache.entries), S, S):
        log(f"[FAIL] 数组形状 {cache.images.shape} 与条目数 {len(cache.entries)} 不符")
        ok = False
    else:
        log("[ OK ] 形状与条目数一致")
    if cache.images.dtype != np.uint8:
        log(f"[FAIL] dtype 应为 uint8，实际 {cache.images.dtype}")
        ok = False
    else:
        log("[ OK ] dtype = uint8")

    # 2. 各 split 计数
    log("")
    log("各 split 图片数")
    for sp, idxs in sorted(cache.by_split.items()):
        nstudy = len({cache.study_of[i] for i in idxs})
        log(f"  {sp:<6} {len(idxs):>7,} 图 / {nstudy:>6,} study")

    # 3. 像素抽样
    log("")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(cache.entries), size=min(args.sample, len(cache.entries)), replace=False)
    acc = np.zeros(256, dtype=np.int64)
    for k in pick:
        acc += np.bincount(cache.images[k].ravel(), minlength=256)
    tot = acc.sum()
    mean = float((acc * np.arange(256)).sum() / tot) / 255.0
    var = float((acc * (np.arange(256) / 255.0) ** 2).sum() / tot) - mean ** 2
    std = float(np.sqrt(max(var, 1e-12)))
    nz = int((acc > 0).sum())
    log(f"抽样 {len(pick):,} 张：mean={mean:.4f}  std={std:.4f}  "
        f"非零灰度级={nz}/256  min={np.argmax(acc > 0)}  max={255 - np.argmax(acc[::-1] > 0)}")
    if std < 0.01:
        log("[FAIL] 像素标准差过小，缓存可能全是同值（预处理写坏了？）")
        ok = False
    elif nz < 32:
        log(f"[WARN] 只用到了 {nz} 个灰度级，可能是过度 resize 或量化问题")
    else:
        log("[ OK ] 像素分布正常")

    # 4+5 依赖标签与切分
    if args.data and args.folds:
        log("")
        log("构造 fold 0 数据集并校验标签与患者隔离")
        try:
            ds = build_datasets(args.cache, args.data, args.folds, fold=0)
        except Exception as exc:
            log(f"[FAIL] 构造数据集失败: {type(exc).__name__}: {exc}")
            return 1

        tr, va = ds["train"], ds["valid"]
        log(f"  train {len(tr):,} 图 / {len(tr.study_list):,} study")
        log(f"  valid {len(va):,} 图 / {len(va.study_list):,} study")

        inter = set(tr.study_list) & set(va.study_list)
        if inter:
            log(f"[FAIL] train/valid study 交集 {len(inter)} 个（泄漏！）")
            ok = False
        else:
            log("[ OK ] train/valid study 零交集")

        # 同 study 多图标签一致性
        bad = 0
        for dset, name in ((tr, "train"), (va, "valid")):
            seen: dict[int, np.ndarray] = {}
            for k in range(len(dset)):
                si = dset.study_idx[k]
                lab = dset.labels[k]
                if si in seen:
                    if not np.array_equal(seen[si], lab):
                        bad += 1
                else:
                    seen[si] = lab
        if bad:
            log(f"[FAIL] {bad} 个 study 内标签不一致")
            ok = False
        else:
            log("[ OK ] 同 study 多图标签一致")

        n_pos = ds["train"].labels.sum(axis=0)
        log("  train 各类正样本数：" + " ".join(f"c{i+1}={int(v)}" for i, v in enumerate(n_pos)))
        if (n_pos == 0).any():
            log("[FAIL] 有类别在训练集中正样本为 0")
            ok = False

        # 6. 吞吐
        log("")
        log(f"DataLoader 吞吐实测（batch={args.batch_size}, workers={args.workers}）")
        for name, dset in (("train", tr), ("valid", va)):
            loader = DataLoader(dset, batch_size=args.batch_size, shuffle=(name == "train"),
                                num_workers=args.workers, pin_memory=False,
                                persistent_workers=args.workers > 0, drop_last=True)
            it = iter(loader)
            for _ in range(3):        # 预热
                try:
                    next(it)
                except StopIteration:
                    break
            n_batch, n_img = 0, 0
            t0 = time.time()
            for b in it:
                n_img += b["image"].shape[0]
                n_batch += 1
                if n_batch >= 20:
                    break
            el = time.time() - t0
            if el > 0 and n_img:
                log(f"  {name:<6} {n_img / el:>8.0f} 张/s   "
                    f"({n_batch} batch / {el:.2f}s)")
            del loader, it

    log("")
    log("=" * 74)
    log("CACHE CHECK PASSED" if ok else "CACHE CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log(f"[INTERNAL] check_cache.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(3)
