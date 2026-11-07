#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 0 诊断：c1(纵隔心影增大) 与 c6(心影扩大) 是不是在互相混淆。

为什么先做这个：c1 = 0.7506、c6 = 0.7926，两类同时被压低、且是解剖相邻的一对，
这是「标签混淆」的典型签名。如果成立，改标签图/加两个头的收益远大于再练一遍；
如果不成立，那 c6 是纯能力问题，直接走 Stage 1 长训练。

输入支持两种：
  A) 有标签  -> 全量诊断（逐类 AUC + 混淆矩阵 + 相关性）
  B) 无标签  -> 只报 c1/c6 的预测相关性与分布（仍能筛掉一半可能）

用法：
  # A：给 npz + 标签 csv
  python ops/diag_c6.py --npz valid_probs.npz --labels valid.csv

  # B：只有 npz
  python ops/diag_c6.py --npz valid_probs.npz

npz 格式兼容两种：
  - {"memberA": array[n_study, 10], ...}   多成员
  - {"probs": array[n_study, 10]}          单成员
标签 csv 需要 Study_id 列 + 10 个类别列（列名含 c1..c10 或 1..10 均可，按顺序取）
"""
from __future__ import annotations

import argparse
import itertools
import sys

import numpy as np

C1, C6, ND = 0, 5, 10  # 0-based：c1 -> 0, c6 -> 5


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mann-Whitney AUC，正确处理 ties。"""
    y = np.asarray(y).astype(np.int64)
    p = np.asarray(p, dtype=np.float64)
    npos = int(y.sum())
    nneg = int(len(y) - npos)
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    sp = p[order]
    i = 0
    r = 1.0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (r + (r + (j - i))) / 2.0
        r += (j - i + 1)
        i = j + 1
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def load_npz(path: str) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    out: dict[str, np.ndarray] = {}
    for k in z.files:
        if k.endswith("__meta") or k in ("study_ids", "study_idx", "view_idx", "n_images"):
            continue
        a = z[k]
        if a.ndim == 2 and a.shape[1] == ND:
            out[k] = a.astype(np.float64)
    if not out:
        raise SystemExit(f"npz 里没有找到 [n_study, 10] 的概率矩阵：{list(z.files)}")
    return out


def load_labels(path: str) -> np.ndarray:
    import csv
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("标签 csv 是空的")
    cols = [c for c in rows[0].keys() if c.strip().lower() != "study_id"]
    if len(cols) < ND:
        raise SystemExit(f"标签列只有 {len(cols)} 个，需要 {ND} 个：{cols}")
    M = np.array([[float(r[c]) for c in cols[:ND]] for r in rows], dtype=np.float64)
    # 不确定标签（-1）按缺失处理：本工具里当 0 并报出占比，避免把它当阴性
    unc = (M < 0).mean()
    M = np.where(M < 0, 0.0, M)
    return M, unc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--labels", default=None, help="带 Study_id + 10 列的标签 csv")
    ap.add_argument("--thr", type=float, default=0.7, help="判定高置信的阈值")
    args = ap.parse_args()

    members = load_npz(args.npz)
    names = sorted(members)
    n_study = members[names[0]].shape[0]
    print(f"[npz] {len(names)} 个成员 × {n_study} study")
    for n in names:
        print(f"   {n:52s} shape={members[n].shape}")

    # 成员平均（当集成为一票用）
    P = np.mean([members[n] for n in names], axis=0)

    # ---- 相关性：c1 与 c6 的预测是否高度相关（混淆的必要条件） ----
    print("\n" + "=" * 74)
    print("A. c1(纵隔心影增大) 与 c6(心影扩大) 的预测相关性")
    print("=" * 74)
    r_all = float(np.corrcoef(P[:, C1], P[:, C6])[0, 1])
    print(f"   集成平均后  r(c1, c6) = {r_all:+.3f}")
    rs = []
    for n in names:
        rr = float(np.corrcoef(members[n][:, C1], members[n][:, C6])[0, 1])
        rs.append(rr)
    print(f"   逐成员       min={min(rs):+.3f}  median={float(np.median(rs)):+.3f}  max={max(rs):+.3f}")
    # 对照：和别的类对的相关性做基准，看 c1-c6 是不是异常高
    pairs = []
    for i, j in itertools.combinations(range(ND), 2):
        pairs.append((float(np.corrcoef(P[:, i], P[:, j])[0, 1]), i + 1, j + 1))
    pairs.sort(reverse=True)
    print("   最相关的 5 对类别（1-based）：")
    for v, i, j in pairs[:5]:
        mark = "  <== c1-c6" if (i, j) == (1, 6) or (j, i) == (1, 6) else ""
        print(f"     c{i}-c{j}: {v:+.3f}{mark}")

    if not args.labels:
        print("\n[无标签模式] 只有上面的相关性。要出混淆矩阵请加 --labels。")
        return 0

    # ---- 有标签：逐类 AUC + 混淆矩阵 ----
    Y, unc = load_labels(args.labels)
    if Y.shape[0] != n_study:
        raise SystemExit(f"标签行数 {Y.shape[0]} ≠ npz study 数 {n_study}（顺序必须一致）")
    print(f"\n[labels] {Y.shape[0]} study，不确定标签占比 {unc:.4%}（已当 0 处理）")

    print("\n" + "=" * 74)
    print("B. 逐类 AUC（1-based 命名，与 ops/metrics.py 一致；c10 不计分）")
    print("=" * 74)
    per = []
    for c in range(ND):
        a = auc(Y[:, c], P[:, c])
        per.append(a)
        tag = "  ← 最弱" if c == C6 else ""
        print(f"   c{c + 1:<2} n_pos={int(Y[:, c].sum()):5d}  AUC={a:.4f}{tag}")
    macro9 = float(np.nanmean(per[:9]))
    macro10 = float(np.nanmean(per))
    print(f"\n   macro9 = {macro9:.6f}    macro10 = {macro10:.6f}  （本批基线，记下来）")

    print("\n" + "=" * 74)
    print(f"C. c1↔c6 混淆矩阵（高置信阈值 p={args.thr}）")
    print("=" * 74)
    hi6 = P[:, C6] >= args.thr
    fp6 = hi6 & (Y[:, C6] == 0)          # c6 说有病，其实没有
    n_fp6 = int(fp6.sum())
    miss = float((Y[fp6, C1] == 1).mean()) if n_fp6 else float("nan")
    print(f"   c6 高置信假阳 {n_fp6} 例，其中真实 label_c1=1 的占 {miss:.1%}" if n_fp6
          else "   c6 没有高置信假阳")

    hi1 = P[:, C1] >= args.thr
    fp1 = hi1 & (Y[:, C1] == 0)
    n_fp1 = int(fp1.sum())
    miss1 = float((Y[fp1, C6] == 1).mean()) if n_fp1 else float("nan")
    print(f"   c1 高置信假阳 {n_fp1} 例，其中真实 label_c6=1 的占 {miss1:.1%}" if n_fp1
          else "   c1 没有高置信假阳")

    print("\n   标签共现：")
    n11 = int(((Y[:, C1] == 1) & (Y[:, C6] == 1)).sum())
    n1 = int((Y[:, C1] == 1).sum())
    n6 = int((Y[:, C6] == 1).sum())
    print(f"     label_c1=1: {n1}   label_c6=1: {n6}   同时为 1: {n11}"
          f"（占 c1 的 {n11 / max(n1, 1):.1%}，占 c6 的 {n11 / max(n6, 1):.1%}）")

    print("\n" + "=" * 74)
    print("D. 判据")
    print("=" * 74)
    ok_r = r_all >= 0.50
    ok_m = (n_fp6 > 0 and miss >= 0.25) or (n_fp1 > 0 and miss1 >= 0.25)
    print(f"   预测相关 r={r_all:+.3f} ≥ 0.50 ?          {ok_r}")
    print(f"   假阳里跨类占比 ≥ 25% ?                   {ok_m}")
    verdict = "成立 → 做 Stage 2（c1↔c6 耦合 + MIL）" if (ok_r or ok_m) else "不成立 → 跳过 Stage 2，直接 Stage 1 长训练"
    print(f"\n   结论：混淆假设 {verdict}")
    print("   注意：这是必要条件不是充分条件；即便成立，也要用 cv5（3,703）复核，")
    print("         859 valid 的配对分辨力只有 0.005，别在它上面定参数。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
