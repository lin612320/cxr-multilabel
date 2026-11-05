"""scripts/merge_probs_npz.py —— 把多份图级概率 npz 合到一个池子里

为什么需要
==========
`ops/agg_diagnose.py` 的逐类 sweep 用的是 **npz 里出现的所有成员** 做候选池
（`S = {rid: ... for rid in rid_img}`），所以想评估「新成员能不能进集成」，
必须让**老成员和新成员在同一个 npz 里**。

b1124q 就是栽在这：我只采了新成员一个成员，却拿 7 成员的逐类表去查，
于是 `c1 的成员一个都不在 npz 里` → rc=4。

用法：
    python scripts/merge_probs_npz.py \
        --in results/batch_20261124_h/_probs/valid7_img.npz \
        --in results/batch_20261124_r/_probs/valid_maxvit224_s42_img.npz \
        --out results/batch_20261124_r/_probs/valid_all_img.npz

要点
====
- 要求所有输入的 `study_ids` **逐位一致**（顺序也必须一致），否则硬失败 ——
  顺序错位会静默把概率配到别的 study 上，比崩溃危险得多。
- `study_idx` / `n_images` / `view_idx` 只保留第一份的（它们描述的是同一批图）。
- 同名成员冲突直接失败，不覆盖。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

IMG_SUFFIX = "__img"


def study_keys(d) -> list[str]:
    return [str(s) for s in d["study_ids"]]


def main() -> int:
    ap = argparse.ArgumentParser(description="合并多个图级概率 npz")
    ap.add_argument("--in", dest="inputs", action="append", required=True,
                    help="输入 npz（可重复）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--suffix", default=IMG_SUFFIX)
    args = ap.parse_args()

    payload = {}
    ref_ids = None
    for p in args.inputs:
        path = Path(p)
        if not path.exists():
            print(f"  [FAIL] 不存在 {path}")
            return 4
        d = np.load(path, allow_pickle=True)
        ids = study_keys(d)
        if ref_ids is None:
            ref_ids = ids
            for k in ("study_idx", "n_images", "view_idx"):
                if k in d.files:
                    payload[k] = d[k]
        elif ids != ref_ids:
            print(f"  [FAIL] {path.name} 的 study_ids 与第一份不一致"
                  f"（长度 {len(ids)} vs {len(ref_ids)}）—— 顺序错位会静默把概率配错")
            return 4
        n_add = 0
        for k in d.files:
            # __probs 必须一起带：force_swap 查成员用的是 {rid}__probs（study 级），
            # 只带 __img 会让它报「这些成员的概率找不到」——b1124s 就栽在这。
            if k.endswith("__probs"):
                if k in payload:
                    print(f"  [FAIL] probs 键 {k} 重复")
                    return 4
                payload[k] = d[k]
                continue
            # __meta 必须一起带：force_swap 的 500MB 体积门卫靠它算成员体积（fp16_mb）
            if k.endswith("__meta"):
                if k in payload:
                    print(f"  [FAIL] meta 键 {k} 重复")
                    return 4
                payload[k] = d[k]
                continue
            if not k.endswith(args.suffix):
                continue
            rid = k[: -len(args.suffix)]
            if rid in payload:
                print(f"  [FAIL] 成员 {rid} 重复出现在 {path.name}")
                return 4
            payload[k] = np.asarray(d[k])
            n_add += 1
        print(f"  {path.name}: +{n_add} 个成员")

    members = sorted(k[: -len(args.suffix)] for k in payload if k.endswith(args.suffix))
    if not members:
        print("  [FAIL] 一个成员都没读到")
        return 4
    payload["study_ids"] = np.array(ref_ids, dtype=str)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    n_meta = sum(1 for k in payload if k.endswith("__meta"))
    n_probs = sum(1 for k in payload if k.endswith("__probs"))
    print(f"  合并 {len(members)} 个成员: {members}")
    print(f"  带上 {n_meta} 份 __meta（体积门卫用 fp16_mb）"
          f" / {n_probs} 份 __probs（force_swap 查成员用）")
    if n_probs != len(members):
        print("  [FAIL] __probs 数量与成员数不一致 —— force_swap 会找不到成员，停")
        return 4
    print(f"  写出 {out}  ({out.stat().st_size / 2**20:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
