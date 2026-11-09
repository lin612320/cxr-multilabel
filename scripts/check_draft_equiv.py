"""draft 解码 vs 全解码的一致性实测（本地，无需权重）。

要回答的合规问题：`im.draft("L",(320,320))` 会不会改变 320 输入的实际像素？
- 若几乎不改 → 省 14.3 ms/张 是免费的，可用于出件；
- 若明显改 → draft 不能用于出件（会把门槛 3「从原图重算、4 位小数逐值一致」弄脏）。

口径：只看**预处理之后**的 320×320 uint8（这才是进网络的张量），
并且分别测「裁黑边之前」与「之后」的差 —— 因为 crop_black 依赖图像内容，
draft 改变尺度后裁出来的框可能不同，这是最可能出问题的地方。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("submit/code").resolve()))
from utils import crop_black, load_gray, preprocess_array  # noqa: E402

ROOT = Path("D:/cxr_data")


def find_images(n: int) -> list[Path]:
    out = []
    for p in ROOT.rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            out.append(p)
            if len(out) >= n:
                break
    return out


def main() -> int:
    paths = find_images(24)
    if not paths:
        print(f"[SKIP] {ROOT} 下没找到图片，无法实测")
        return 0
    print(f"样本 {len(paths)} 张，来自 {ROOT}\n")
    hdr = f"{'文件':<34}{'原尺寸':>13}{'draft尺寸':>13}{'原始maxΔ':>10}{'裁边框差':>10}{'320maxΔ':>9}{'320均Δ':>9}"
    print(hdr)
    print("-" * 96)

    worst_320, worst_mean, box_diffs = 0, 0.0, 0
    for p in paths:
        a = load_gray(p)                 # 全解码
        b = load_gray(p, 320)            # draft
        h, w = a.shape
        # draft 后的形状（PIL draft 会缩到 ≥目标边长的 1/2 倍数）
        hb, wb = b.shape
        # 原始数组差：尺寸可能不同，比不了 → 记录为 nan
        if a.shape == b.shape:
            raw = int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())
            raw_s = f"{raw:>10}"
        else:
            raw_s = f"{'尺寸不同':>10}"
        ca, ba = crop_black(a)
        cb, bb = crop_black(b)
        box_same = (ca.shape == cb.shape)
        if not box_same:
            box_diffs += 1
        x = preprocess_array(a, 320).astype(np.int16)
        y = preprocess_array(b, 320).astype(np.int16)
        d = np.abs(x - y)
        mx, mean = int(d.max()), float(d.mean())
        worst_320 = max(worst_320, mx)
        worst_mean = max(worst_mean, mean)
        print(f"{p.name[:33]:<34}{f'{h}x{w}':>13}{f'{hb}x{wb}':>13}{raw_s}"
              f"{('同' if box_same else '不同'):>10}{mx:>9}{mean:>9.2f}")

    print(f"\n=== 结论 ===")
    print(f"320 输入最大差 {worst_320} 灰度级；均值最大 {worst_mean:.2f}")
    print(f"裁边框不同 {box_diffs}/{len(paths)} 张")
    # 判据：preprocess 后 8-bit 图最大差 ≤2 且均值 <0.2 → 认为等价
    ok = worst_320 <= 2 and worst_mean < 0.2 and box_diffs == 0
    print(("✅ 判为等价：draft 可用于出件（仍须在集群上用最终件做 4 位小数逐格比对）"
           if ok else
           "❌ 不等价：draft **不能**用于出件，只能用于耗时上限的参考"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
