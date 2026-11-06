"""scripts/avg_members_npz.py —— 把多个成员的平均值当成一个新成员写进 npz

为什么需要：500MB 并集只剩 21 MB 余量（7 成员 fp16 已占 479 MB），
**加不了任何 58 MB 的新成员**，只能"换"。而换一个"多 seed 平均"的成员，
比换任何单个 seed 都稳：单 seed 的运气成分被压掉，这正是 seed 方差
（e12 五个 seed 实测 0.7958~0.8031）应该被平均掉的地方。

产物是一份和 collect 输出同构的 npz：
    <new>__probs  (n_study, 10)   —— force_swap 查成员用这个
    <new>__img    (n_img, 10)     —— 图级，供后续诊断
    <new>__meta   {model, fp32_mb, fp16_mb, ...}
meta 的体积按**单个成员**报（因为部署时只加载平均后的那一份权重集合？不——
实际上多 seed 平均**仍需加载全部成员**，所以 fp16_mb 必须是**各成员之和**，
否则会低估 500MB 并集。这里取和，宁可保守。）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

IMG = "__img"
PROBS = "__probs"
META = "__meta"


def main() -> int:
    ap = argparse.ArgumentParser(description="多成员平均成一个新成员")
    ap.add_argument("--in", dest="inputs", action="append", required=True)
    ap.add_argument("--new", required=True, help="新成员 id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="", help="可选，逗号分隔的权重（默认等权）")
    args = ap.parse_args()

    w = [float(x) for x in args.weights.split(",") if x.strip()]
    imgs, probs, fp32, fp16, models = [], [], 0.0, 0.0, []
    ref_ids = None
    for p in args.inputs:
        d = np.load(p, allow_pickle=True)
        ids = [str(s) for s in d["study_ids"]]
        if ref_ids is None:
            ref_ids = ids
        elif ids != ref_ids:
            print(f"  [FAIL] {p} 的 study_ids 与第一份不一致")
            return 4
        k_img = [k for k in d.files if k.endswith(IMG)]
        k_pr = [k for k in d.files if k.endswith(PROBS)]
        if len(k_pr) != 1:
            print(f"  [FAIL] {p} 里 __probs 数量={len(k_pr)}（应为 1）")
            return 4
        rid = k_pr[0][: -len(PROBS)]
        probs.append(np.asarray(d[k_pr[0]], dtype=np.float64))
        if k_img:
            imgs.append(np.asarray(d[k_img[0]], dtype=np.float64))
        if f"{rid}{META}" in d.files:
            m = json.loads(str(d[f"{rid}{META}"]))
            fp32 += float(m.get("fp32_mb", 0.0))
            fp16 += float(m.get("fp16_mb", 0.0))
            models.append(m.get("model", rid))
    if not probs:
        print("  [FAIL] 一个成员都没读到")
        return 4
    if w and len(w) != len(probs):
        print(f"  [FAIL] 权重个数 {len(w)} != 成员数 {len(probs)}")
        return 4
    if not w:
        w = [1.0 / len(probs)] * len(probs)
    s = sum(w)
    w = [x / s for x in w]

    P = sum(wi * pi for wi, pi in zip(w, probs))
    payload = {f"{args.new}{PROBS}": P.astype(np.float32),
               "study_ids": np.array(ref_ids, dtype=str)}
    if imgs and all(a.shape == imgs[0].shape for a in imgs):
        payload[f"{args.new}{IMG}"] = sum(wi * a for wi, a in zip(w, imgs)).astype(np.float32)
    else:
        print("  [WARN] 图级形状不一致或无图级概率，不写 __img")
    meta = {"run_id": args.new, "model": "+".join(str(m) for m in models),
            "n_avg": len(probs), "weights": [round(x, 6) for x in w],
            # 体积按**各成员之和**：部署时这些权重都要加载，不能只算一份
            "fp32_mb": round(fp32, 2), "fp16_mb": round(fp16, 2),
            "note": "multi-seed average; volume = sum of members"}
    payload[f"{args.new}{META}"] = np.array(json.dumps(meta, ensure_ascii=False))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    print(f"  {args.new}: 平均 {len(probs)} 个成员，权重 {[round(x,4) for x in w]}")
    print(f"  fp32 {fp32:.2f} MB / fp16 {fp16:.2f} MB（按和算，部署要全加载）")
    print(f"  写出 {out} ({out.stat().st_size/2**20:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
