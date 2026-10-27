"""ops/check_cache.py — 校验图像缓存的完整性：**按内容验，不数字面文件个数**

2026-10-27 第六次门卫事故：
  `run_384.sh` 用 `ls -1 "$CXR_CACHE_384" | wc -l` 要求目录里 ≥ 10 个条目，
  但缓存格式一共只有 4 个文件（images.npy / index.json / meta.json /
  stats_train.json），连 `v1_320`（训出全部 15 个成员的那个缓存）也只有 4 个。
  结果作业 117024 启动数秒就 exit 4，白烧了黄建豪一整圈排队+回传流程。

  这就是 `ops/GATE_RULES.md` 第一节那条铁律：**门卫只验语义，不验字面出现次数**。
  同一个坑我踩了第三次（前两次是 grep -c "no_prob"、grep -c "convnext_large"），
  区别只是这次数的对象从"日志里某词出现几次"换成了"目录里有几个文件"。

所以这个检查独立成文件，逻辑一次性写死，并且可以在本地用假缓存完整测通：

    python ops/check_cache.py <cache_dir> --expect-size 384

退出码：0 = 通过；4 = 不通过（并逐项打印是哪一项不符）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REQUIRED = ("images.npy", "index.json", "meta.json")


def fail(msg: str) -> int:
    print(f"  [FAIL] {msg}")
    return 4


def check(cache: Path, expect_size: int | None) -> int:
    print(f"CACHE_CHECK {cache}")

    if not cache.is_dir():
        return fail(f"目录不存在：{cache}")

    # 1) 三个核心文件必须在，且非空。数量是 3 不是 10 —— 这个格式就是 3+1。
    for name in REQUIRED:
        p = cache / name
        if not p.is_file():
            return fail(f"缺文件 {name}")
        if p.stat().st_size == 0:
            return fail(f"{name} 是 0 字节")
        print(f"  [OK] {name:<16}{p.stat().st_size:>14,} B")

    # 2) meta.json：size / n / dtype / 各 split 计数必须自洽
    try:
        meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
    except Exception as e:                                    # noqa: BLE001
        return fail(f"meta.json 解析失败：{e}")
    if "n" not in meta or "size" not in meta:
        return fail(f"meta.json 缺 n/size，实际键 {sorted(meta)}")
    n, size = int(meta["n"]), int(meta["size"])
    print(f"  [OK] meta.json  n={n:,}  size={size}  dtype={meta.get('dtype')}")

    if expect_size is not None and size != expect_size:
        return fail(f"meta.json 的 size={size}，但本批要求 {expect_size}")

    split_sum = meta.get("entries_by_split")
    if isinstance(split_sum, dict):
        tot = sum(int(v) for v in split_sum.values())
        if tot != n:
            return fail(f"entries_by_split 之和 {tot:,} != n {n:,}")
        print(f"  [OK] entries_by_split 合计 {tot:,} == n  "
              f"({', '.join(f'{k}:{v:,}' for k, v in split_sum.items())})")

    # 3) index.json：记录条数必须等于 n。这才是"缓存条目数"的正确定义。
    try:
        idx = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    except Exception as e:                                    # noqa: BLE001
        return fail(f"index.json 解析失败：{e}")
    if isinstance(idx, dict):
        idx = idx.get("entries", idx.get("index", idx))
    if not isinstance(idx, (list, tuple)):
        return fail(f"index.json 既不是 list 也不是含 entries 的 dict，实际 {type(idx)}")
    m = len(idx)
    print(f"  [OK] index.json  记录数 {m:,}")
    if m != n:
        return fail(f"index.json 记录数 {m:,} != meta.n {n:,}")

    # 4) stats：训练要用缓存自己的归一化统计量，缺了会静默退到默认值 → 口径错
    stats = sorted(cache.glob("stats_*.json"))
    if not stats:
        return fail(f"没有 stats_*.json（同目录其它缓存里应该有）")
    for s in stats:
        try:
            d = json.loads(s.read_text(encoding="utf-8"))
        except Exception as e:                                # noqa: BLE001
            return fail(f"{s.name} 解析失败：{e}")
        if "mean" not in d or "std" not in d:
            return fail(f"{s.name} 缺 mean/std，实际键 {sorted(d)}")
        print(f"  [OK] {s.name:<16} mean={d['mean']}  std={d['std']}")
        if d.get("mean") in (0, 0.0) or d.get("std") in (0, 0.0):
            return fail(f"{s.name} 的 mean/std 为 0，明显未算过")

    # 5) images.npy：只读 npy 头（mmap 不真读数据），核对 shape 与字节数精确闭合。
    #    这一步是关键 —— 前面全对但 npy 被截断，训练会在半路炸。
    #
    #    头长度不硬编码：npy 1.0 的头 = 10 + pad(header_str, 64)，会随 shape 的
    #    字符串长度变化（(4,8,8) 和 (33984,384,384) 不一样）。所以用
    #    「文件大小 − arr.nbytes」反推头长度，再要求它落在合理区间（10~1024）。
    #    硬编码 128 在黄建豪那份文件上恰好对，但换个 shape 就会误报。
    import numpy as np
    try:
        arr = np.load(cache / "images.npy", mmap_mode="r")
    except Exception as e:                                    # noqa: BLE001
        return fail(f"images.npy 打不开：{e}")
    want = (n, size, size)
    if tuple(arr.shape) != want:
        return fail(f"images.npy shape={tuple(arr.shape)}，期望 {want}")
    if str(arr.dtype) != "uint8":
        return fail(f"images.npy dtype={arr.dtype}，期望 uint8")
    actual = (cache / "images.npy").stat().st_size
    hdr = actual - int(arr.nbytes)
    print(f"  [OK] images.npy  shape={tuple(arr.shape)} dtype={arr.dtype}")
    print(f"       数据 {int(arr.nbytes):,} B + 头 {hdr:,} B = 文件 {actual:,} B")
    if not (10 <= hdr <= 1024):
        return fail(f"反推的头长度 {hdr:,} B 不合理（应为 10~1024），文件疑似被截断或不是 npy")
    if int(arr.nbytes) != n * size * size:
        return fail(f"数据字节 {int(arr.nbytes):,} != n×size×size {n*size*size:,}")

    print("  ✅ 缓存完整")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="按内容校验图像缓存完整性")
    ap.add_argument("cache_dir")
    ap.add_argument("--expect-size", type=int, default=None,
                    help="要求 meta.json 里的 size 等于这个值（例如 384）")
    a = ap.parse_args()
    try:
        return check(Path(a.cache_dir), a.expect_size)
    except Exception as e:                                    # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[INTERNAL] {type(e).__name__}: {e}")
        return 4


if __name__ == "__main__":
    sys.exit(main())
