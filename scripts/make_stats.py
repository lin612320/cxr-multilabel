"""scripts/make_stats.py —— 给一份缓存补上归一化统计量（stats_<split>.json）

为什么需要这个独立脚本
======================
b1124p 建完 v1_224 缓存（33,984 张，9.6 分钟，成功）后，`ops/check_cache.py` 卡住：

    [FAIL] 没有 stats_*.json（同目录其它缓存里应该有）

`make_cache.py` **不生成** stats —— v1_320 里的 `stats_train.json` 是当初另外跑出来的。
但 stats 不是可选装饰：训练用它做归一化（mean/std），缺了会**静默退到默认值**，
整个缓存的口径就跟其它成员不一致了，等于白训。所以必须在训练前补上。

本脚本就是把 `src.dataset.compute_stats` 包一层可执行入口：
它在缓存上抽样估计灰度 mean/std，并写成 `stats_<split>.json`（已存在则直接读回）。

用法：
    python scripts/make_stats.py --cache ~/projects/cxr-cache/v1_224 --split train
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    ap = argparse.ArgumentParser(description="给缓存补 stats_<split>.json")
    ap.add_argument("--cache", required=True, help="缓存目录（含 meta.json / images.npy）")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n-sample", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from src.dataset import CXRCache, compute_stats

    cache_dir = Path(args.cache)
    if not (cache_dir / "meta.json").exists():
        print(f"  [FAIL] {cache_dir}/meta.json 不存在，缓存路径不对")
        return 4
    cache = CXRCache(str(cache_dir))
    before = (cache_dir / f"stats_{args.split}.json").exists()
    mean, std = compute_stats(cache, split=args.split,
                              n_sample=args.n_sample, seed=args.seed)
    out = cache_dir / f"stats_{args.split}.json"
    print(f"  {'读回已有' if before else '新算出'} {out.name}: "
          f"mean={mean:.6f}  std={std:.6f}")
    if not out.exists():
        print("  [FAIL] compute_stats 没落盘")
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
