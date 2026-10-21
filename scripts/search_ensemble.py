#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""体积约束下的集成成员搜索 + 增益稳健性检验。

为什么要单独一个脚本：
  1. 500MB 是硬上限。基准 4 模型已占 489.7MB，只剩 10.3MB —— 而最小的新成员
     也要 26.6MB，所以「只加不换」的搜索永远只有一个合规解（基准自己）。
     正确的形式是【全子集枚举】：允许换掉又大又弱的成员。
  2. 在 859 个 study 上枚举上千个组合再取最大值，本身会放大选择噪声，
     所以最优组合必须附「逐类增益」和「bootstrap 区间」才算证据。

复用 analyze_ensemble.py 的聚合与 AUC 实现（口径与 train.py 一致，已自测复现
0.806587 / 0.808404）。
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_ensemble import load_npz, macro_auc, study_probs  # noqa: E402


def read_meta(npz_path: str) -> dict:
    """从 val_pred.npz 旁边的 metrics.json 读体积等元信息。"""
    mf = os.path.join(os.path.dirname(npz_path), "metrics.json")
    if not os.path.exists(mf):
        return {}
    with open(mf, encoding="utf-8") as fh:
        return json.load(fh)


def short(name: str) -> str:
    return name.split("_")[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", required=True)
    ap.add_argument("--base", nargs="+", required=True, help="当前提交用的成员短名")
    ap.add_argument("--max-mb", type=float, default=500.0)
    ap.add_argument("--min-single", type=float, default=0.780,
                    help="单模型 mean 聚合低于此值直接踢出候选（坏成员不是多样性）")
    ap.add_argument("--min-members", type=int, default=3)
    ap.add_argument("--max-members", type=int, default=6)
    ap.add_argument("--bootstrap", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    recs = {}
    for p in sorted(args.npz):
        r = load_npz(p)
        m = read_meta(p)
        r["mb"] = float(m.get("fp32_mb", 0.0))
        r["model"] = m.get("model", "?")
        recs[r["name"]] = r

    ref = next(iter(recs.values()))
    labels, ids = ref["labels"], ref["study_ids"]
    for r in recs.values():
        if not np.array_equal(r["labels"], labels):
            raise SystemExit(f"[FAIL] {r['name']} labels 不一致")

    probs = {n: study_probs(r, "mean") for n, r in recs.items()}
    single = {n: macro_auc(p, labels)[0] for n, p in probs.items()}

    print(f"study 数 = {len(ids)}，候选模型 = {len(recs)}\n")
    print(f"{'模型':46s} {'mean AUC':>10s} {'MB':>8s}")
    for n in sorted(recs, key=lambda k: -single[k]):
        print(f"  {n:44s} {single[n]:10.6f} {recs[n]['mb']:8.1f}")

    base = sorted(n for n in recs if short(n) in args.base)
    if not base:
        raise SystemExit(f"[FAIL] 找不到基准成员：{args.base}")
    base_auc = macro_auc(np.mean([probs[n] for n in base], axis=0), labels)[0]
    base_mb = sum(recs[n]["mb"] for n in base)
    base_set = frozenset(base)
    print(f"\n当前提交 = {[short(n) for n in base]}  MMAUC={base_auc:.6f}  {base_mb:.1f}MB")

    dropped = [n for n in recs if n not in base and single[n] < args.min_single]
    pool = [n for n in recs if n in base or single[n] >= args.min_single]
    if dropped:
        print(f"踢出（单模型 < {args.min_single}）："
              f"{[f'{short(n)}({single[n]:.3f})' for n in dropped]}")
    print(f"候选池 {len(pool)} 个，全子集枚举（{args.min_members}~{args.max_members} 个成员）")

    def tag_of(combo: tuple) -> str:
        if frozenset(combo) == base_set:
            return "当前提交"
        names = [short(n) for n in combo]
        add = [short(n) for n in combo if n not in base_set]
        drop = [short(n) for n in base if n not in combo]
        out = "+".join(names)
        note = []
        if add:
            note.append("加 " + "/".join(add))
        if drop:
            note.append("换掉 " + "/".join(drop))
        return out + ("（" + "，".join(note) + "）" if note else "")

    # ---- 全子集枚举，体积 ≤ max_mb
    results = []
    for k in range(args.min_members, args.max_members + 1):
        for combo in itertools.combinations(pool, k):
            mb = sum(recs[n]["mb"] for n in combo)
            if mb > args.max_mb:
                continue
            a = macro_auc(np.mean([probs[n] for n in combo], axis=0), labels)[0]
            results.append((a, mb, combo))
    if not results:
        raise SystemExit("[FAIL] 没有任何合规组合，放宽 --min-members 或 --max-mb")
    results.sort(reverse=True, key=lambda x: x[0])

    print(f"\n合规组合共 {len(results)} 个，前 12：")
    print(f"{'相对当前':>10s} {'MMAUC':>9s} {'体积':>7s}  组合")
    for a, mb, combo in results[:12]:
        print(f"  {a - base_auc:+10.6f} {a:9.6f} {mb:7.1f}  {tag_of(combo)}")

    best_a, best_mb, combo = results[0]
    members = list(combo)
    gain = best_a - base_auc

    # ---- 稳健性一：逐类增益
    print(f"\n=== 逐类增益（{tag_of(combo)} vs 当前）===")
    pb = np.mean([probs[n] for n in base], axis=0)
    pt = np.mean([probs[n] for n in members], axis=0)
    _, per_b = macro_auc(pb, labels)
    _, per_t = macro_auc(pt, labels)
    wins, rows = 0, []
    for c in range(10):
        k = str(c + 1)
        d = per_t[k] - per_b[k]
        wins += d > 0
        print(f"  类{k:>2s}  {per_b[k]:.4f} → {per_t[k]:.4f}  {d:+.4f} {'↑' if d > 0 else '↓'}")
        rows.append((k, per_b[k], per_t[k], d))
    print(f"  提升 {wins}/10 类")

    # ---- 稳健性二：按 study 重采样的 bootstrap
    rng = np.random.default_rng(20261021)
    deltas, n = [], len(labels)
    for _ in range(args.bootstrap):
        idx = rng.integers(0, n, n)
        lab = labels[idx]
        b = macro_auc(pb[idx], lab)[0]
        t = macro_auc(pt[idx], lab)[0]
        if not (np.isnan(b) or np.isnan(t)):
            deltas.append(t - b)
    deltas = np.array(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    pw = float((deltas > 0).mean())
    print(f"\n=== bootstrap（{len(deltas)} 次，按 study 重采样）===")
    print(f"  增益均值 {deltas.mean():+.6f}  95% 区间 [{lo:+.6f}, {hi:+.6f}]")
    print(f"  P(增益>0) = {pw:.3f}")

    if lo > 0 and wins >= 6:
        verdict = "可提交：增益稳健"
    elif lo <= 0:
        verdict = "存疑：增益落在噪声区间内，不建议据此提交"
    else:
        verdict = "偏正面但需复核"
    print(f"\n=== 判决：{verdict} ===")

    if args.out:
        tg = tag_of(combo)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write("# 体积约束下的集成全子集搜索\n\n")
            fh.write(f"- study 数：{len(ids)}\n")
            fh.write(f"- 当前提交：{[short(x) for x in base]}  "
                     f"MMAUC={base_auc:.6f}  {base_mb:.1f}MB\n")
            fh.write(f"- 上限 {args.max_mb:.0f}MB，成员数 {args.min_members}~{args.max_members}\n")
            fh.write(f"- 踢出（单模型<{args.min_single}）：{[short(x) for x in dropped] or '无'}\n")
            fh.write(f"- 合规组合数：{len(results)}\n\n")
            fh.write("## 单模型（mean 聚合）\n\n| 模型 | mean AUC | MB |\n|---|---|---|\n")
            for n in sorted(recs, key=lambda k: -single[k]):
                fh.write(f"| {n} | {single[n]:.6f} | {recs[n]['mb']:.1f} |\n")
            fh.write("\n## 前 12 个合规组合\n\n| 相对当前 | MMAUC | 体积 | 组合 |\n|---|---|---|---|\n")
            for a, mb, c2 in results[:12]:
                fh.write(f"| {a - base_auc:+.6f} | {a:.6f} | {mb:.1f} | {tag_of(c2)} |\n")
            fh.write(f"\n## 最优：{tg} = {best_a:.6f}（{gain:+.6f}，{best_mb:.1f}MB）\n")
            fh.write("\n### 逐类增益\n\n| 类 | 当前 | 最优 | 差 |\n|---|---|---|---|\n")
            for k, b, t, d in rows:
                fh.write(f"| {k} | {b:.4f} | {t:.4f} | {d:+.4f} |\n")
            fh.write(f"\n提升 {wins}/10 类。\n")
            fh.write(f"\n### bootstrap（{len(deltas)} 次）\n\n")
            fh.write(f"- 增益均值 {deltas.mean():+.6f}\n")
            fh.write(f"- 95% 区间 [{lo:+.6f}, {hi:+.6f}]\n")
            fh.write(f"- P(增益>0) = {pw:.3f}\n")
            fh.write(f"\n**判决：{verdict}**\n")
        print(f"报告已写：{args.out}")


if __name__ == "__main__":
    main()
