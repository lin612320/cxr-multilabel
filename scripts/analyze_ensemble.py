#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线集成分析：相关性矩阵 + 成员组合搜索。

只吃 val_pred.npz，不加载权重、不跑训练、不碰 test。

聚合与 AUC 口径逐行对齐 src/train.py 的 evaluate()：
  - mean: acc/cnt（先累加再除）
  - max : np.maximum.at
  - 某类全 0 或全 1 ⇒ 该类 AUC = nan，macro 只对非 nan 求平均

用法：
  python scripts/analyze_ensemble.py \
      --base  <f01.npz> <f02.npz> <f03.npz> <f04.npz> \
      --extra <g01.npz> ... <g06.npz> \
      --expect-base-max 0.806587 --expect-base-mean 0.808404
"""
from __future__ import annotations

import argparse
import itertools
import os

import numpy as np
from sklearn.metrics import roc_auc_score

NUM_CLASSES = 10


# ---------------------------------------------------------------- 载入与聚合
def load_npz(path: str) -> dict:
    d = np.load(path, allow_pickle=True)
    return {
        "name": os.path.basename(os.path.dirname(path)) or os.path.basename(path),
        "study_ids": np.asarray(d["study_ids"]).astype(str),
        "labels": np.asarray(d["labels"], dtype=np.float64),
        "img_probs": np.asarray(d["img_probs"], dtype=np.float64),
        "img_sidx": np.asarray(d["img_sidx"]).astype(np.int64),
    }


def study_probs(rec: dict, agg: str) -> np.ndarray:
    """把图级概率聚合成 study 级。与 train.py 完全一致。"""
    probs, sidx = rec["img_probs"], rec["img_sidx"]
    n = int(sidx.max()) + 1
    if agg == "mean":
        acc = np.zeros((n, NUM_CLASSES), dtype=np.float64)
        cnt = np.zeros(n, dtype=np.float64)
        np.add.at(acc, sidx, probs)
        np.add.at(cnt, sidx, 1.0)
        return acc / np.maximum(cnt, 1)[:, None]
    out = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    np.maximum.at(out, sidx, probs)
    return out


def macro_auc(study_p: np.ndarray, labels: np.ndarray) -> tuple[float, dict]:
    per = {}
    for c in range(NUM_CLASSES):
        y = labels[:, c]
        if y.sum() == 0 or y.sum() == len(y):
            per[str(c + 1)] = float("nan")
            continue
        per[str(c + 1)] = float(roc_auc_score(y, study_p[:, c]))
    vals = [v for v in per.values() if not np.isnan(v)]
    return (float(np.mean(vals)) if vals else float("nan")), per


# ---------------------------------------------------------------- 对齐
def align(records: list[dict], ref_ids: np.ndarray) -> list[np.ndarray]:
    """把每个模型的 study 行重排到 ref 顺序，并断言标签逐元素相同。"""
    ref_pos = {sid: i for i, sid in enumerate(ref_ids)}
    out = []
    for r in records:
        if set(r["study_ids"]) != set(ref_ids.tolist()):
            raise SystemExit(f"[FAIL] {r['name']} 的 study 集合与基准不一致")
        idx = np.array([ref_pos[s] for s in r["study_ids"]], dtype=np.int64)
        out.append((idx, r))
    return out


# ---------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", required=True, help="现有集成成员 npz")
    ap.add_argument("--extra", nargs="*", default=[], help="候选新成员 npz")
    ap.add_argument("--expect-base-max", type=float, default=None)
    ap.add_argument("--expect-base-mean", type=float, default=None)
    ap.add_argument("--corr-threshold", type=float, default=0.85)
    ap.add_argument("--single-threshold", type=float, default=0.790)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = [load_npz(p) for p in args.base]
    extra = [load_npz(p) for p in args.extra]
    allrec = base + extra

    ref_ids = base[0]["study_ids"]
    ref_lab = base[0]["labels"]
    for r in allrec[1:]:
        if not np.array_equal(r["labels"], ref_lab):
            # 允许顺序不同，但重排后必须一致
            raise SystemExit(f"[FAIL] {r['name']} 的 labels 与基准不一致")

    print(f"study 数 = {len(ref_ids)}，模型数 = {len(allrec)}")

    # ---- 自测：单模型 + 基准集成
    lines = []
    lines.append("# batch21b 集成分析\n")
    lines.append(f"- study 数：{len(ref_ids)}")
    lines.append(f"- 基准集成成员：{', '.join(r['name'] for r in base)}")
    lines.append(f"- 候选新成员：{', '.join(r['name'] for r in extra) or '无'}\n")

    print("\n=== 单模型（官方 valid，逐项对齐 metrics.json）===")
    lines.append("## 1. 单模型\n")
    lines.append("| 模型 | max | mean |")
    lines.append("|---|---|---|")
    singles = {}
    for r in allrec:
        pm = study_probs(r, "max")
        pn = study_probs(r, "mean")
        am, _ = macro_auc(pm, ref_lab)
        an, _ = macro_auc(pn, ref_lab)
        singles[r["name"]] = (pm, pn, am, an)
        print(f"  {r['name']:42s} max={am:.6f}  mean={an:.6f}")
        lines.append(f"| {r['name']} | {am:.6f} | {an:.6f} |")

    # ---- 基准集成自测
    def ens_auc(members: list[dict], agg: str) -> float:
        ps = [study_probs(m, agg) for m in members]
        return macro_auc(np.mean(ps, axis=0), ref_lab)[0]

    base_max = ens_auc(base, "max")
    base_mean = ens_auc(base, "mean")
    print("\n=== 基准集成自测 ===")
    print(f"  4 模型 max  = {base_max:.6f}")
    print(f"  4 模型 mean = {base_mean:.6f}")
    ok = True
    if args.expect_base_max is not None:
        d = abs(base_max - args.expect_base_max)
        flag = "✅" if d < 5e-6 else "❌"
        print(f"  期望 max  = {args.expect_base_max:.6f}  差 {d:+.2e} {flag}")
        ok &= d < 5e-6
    if args.expect_base_mean is not None:
        d = abs(base_mean - args.expect_base_mean)
        flag = "✅" if d < 5e-6 else "❌"
        print(f"  期望 mean = {args.expect_base_mean:.6f}  差 {d:+.2e} {flag}")
        ok &= d < 5e-6
    if not ok:
        raise SystemExit("[FAIL] 自测未复现基准数字，脚本口径与 train.py 不一致，停止")

    lines.append("\n## 2. 基准集成自测\n")
    lines.append(f"| 聚合 | 复现值 | 期望 | 判定 |")
    lines.append(f"|---|---|---|---|")
    for agg, got, exp in (("max", base_max, args.expect_base_max),
                          ("mean", base_mean, args.expect_base_mean)):
        if exp is None:
            lines.append(f"| {agg} | {got:.6f} | — | — |")
        else:
            lines.append(f"| {agg} | {got:.6f} | {exp:.6f} | "
                         f"{'✅' if abs(got - exp) < 5e-6 else '❌'} |")

    # ---- 相关性
    print("\n=== 与现有 4 成员的相关性（逐类 Pearson 再平均，mean 聚合）===")
    lines.append("\n## 3. 相关性（逐类 Pearson 后平均，mean 聚合）\n")
    hdr = "| 候选 | " + " | ".join(r["name"].split("_")[0] for r in base) + " | 均值 | 过 0.85 门槛 |"
    lines.append(hdr)
    lines.append("|" + "---|" * (len(base) + 3))
    corr_pass = {}
    for r in extra:
        pr = singles[r["name"]][1]
        cs = []
        for b in base:
            pb = singles[b["name"]][1]
            cs.append(float(np.mean([np.corrcoef(pr[:, c], pb[:, c])[0, 1]
                                     for c in range(NUM_CLASSES)])))
        avg = float(np.mean(cs))
        corr_pass[r["name"]] = [avg < args.corr_threshold and c < args.corr_threshold for c in [avg]][0]
        row = " | ".join(f"{c:.3f}" for c in cs)
        mark = "✅ 过" if corr_pass[r["name"]] else "❌ 不过"
        print(f"  {r['name']:42s} " + " ".join(f"{c:.3f}" for c in cs) + f"  均 {avg:.3f}  {mark}")
        lines.append(f"| {r['name']} | {row} | {avg:.3f} | {mark} |")

    # ---- 组合搜索
    print("\n=== 组合搜索（mean 聚合，基准 4 模型固定，枚举新成员子集）===")
    lines.append("\n## 4. 组合搜索（mean 聚合）\n")
    lines.append("| 组合 | 官方 valid | 相对 4 模型 mean |")
    lines.append("|---|---|---|")
    results = []
    for k in range(0, len(extra) + 1):
        for combo in itertools.combinations(extra, k):
            members = base + list(combo)
            a = ens_auc(members, "mean")
            tag = "基准" if k == 0 else "+" + "+".join(c["name"].split("_")[0] for c in combo)
            results.append((a, tag, members))
            lines.append(f"| {tag} | {a:.6f} | {a - base_mean:+.6f} |")
    results.sort(reverse=True, key=lambda x: x[0])
    print("\n  最优 5 个：")
    for a, tag, _ in results[:5]:
        print(f"    {a:.6f}  ({a - base_mean:+.6f})  {tag}")

    # ---- 结论
    passed = [n for n, v in corr_pass.items() if v]
    single_ok = [r["name"] for r in extra if singles[r["name"]][3] >= args.single_threshold]
    print("\n=== 判决 ===")
    print(f"  单模型 mean ≥ {args.single_threshold}: {len(single_ok)}/{len(extra)} → {single_ok}")
    print(f"  相关性均 < {args.corr_threshold}: {len(passed)}/{len(extra)} → {passed}")
    best_a, best_tag, _ = results[0]
    print(f"  最好组合 {best_tag} = {best_a:.6f}（基准 {base_mean:.6f}，{best_a - base_mean:+.6f}）")
    verdict = "集成仍有空间" if best_a - base_mean > 0.004 else "集成已饱和，新家族补不进来"
    print(f"  → {verdict}")

    lines.append("\n## 5. 判决\n")
    lines.append(f"- 单模型 mean ≥ {args.single_threshold}：{len(single_ok)}/{len(extra)} → {single_ok}")
    lines.append(f"- 相关性均 < {args.corr_threshold}：{len(passed)}/{len(extra)} → {passed}")
    lines.append(f"- 最好组合 **{best_tag}** = **{best_a:.6f}**"
                 f"（基准 {base_mean:.6f}，{best_a - base_mean:+.6f}）")
    lines.append(f"- **{verdict}**")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"\n报告已写：{args.out}")


if __name__ == "__main__":
    main()
