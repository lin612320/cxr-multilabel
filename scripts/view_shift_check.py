#!/usr/bin/env python3
"""scripts/view_shift_check.py — 用体位（ViewPosition）解释本地与线上的落差。

为什么有这个脚本
----------------
线上 73.80 vs 本地 79.67，差 5.87 分；测试集自身的抽样标准误只有 0.77 分，
所以这是结构性偏差。查数据时发现一个候选原因：**三个 split 的体位分布不一样**。

    AP（床旁/仰卧）  train 40.1%  →  test 49.1%   （+9 个点）
    PA（站立后前位） train 25.1%  →  test 18.1%   （-7 个点）

AP 与 PA 的几何不同：AP 是球管靠得近、心脏被放大，而且 AP 多是**躺着的重病人**。
所以「心影扩大」「纵隔心影增大」这两类在两种体位上本来就不是同一个分布。

本脚本做三件事，全部用已有的数据（不需要模型、不需要 GPU）：
  1. 三个 split 的体位组成对比；
  2. 把 fold-0 验证集按「这个 study 有哪种体位」分组，逐组算宏平均 AUC；
  3. 按 **test 的体位组成** 给分组 AUC 重新加权 ⇒ 预测「如果只有体位偏移，
     线上应该看到多少分」，与真实线上分对照。

判据
----
  · 重加权后仍在 0.79 附近 ⇒ 体位偏移解释不了 5.87，排除。
  · 重加权后掉到 0.75–0.76   ⇒ 体位偏移解释了一部分，可作为校正项。
  · 重加权后掉到 0.73–0.74   ⇒ 体位偏移就是主因，**这条可以在训练侧直接修**
                               （按体位配平采样 / 按 test 组成重加权损失）。

用法
----
    python scripts/view_shift_check.py \\
        --val-pred <val_pred.npz> \\
        --train-csv D:/cxr_data/cxr_first/train.csv \\
        --test-csv  D:/cxr_data/cxr_first/test.csv \\
        --out reports/view_shift.md
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

NUM_CLASSES = 10

GROUP_ORDER = ["含PA", "只AP", "只侧位", "未知"]


def classify(views: list[str]) -> str:
    """把一个 study 的若干张图的体位归到一个组。

    为什么这么分组，而不是逐图分组：我们要预测的是 study 级 AUC，
    而 study 的图会被聚合成一个分数，所以分组必须落在 study 上。
    """
    v = {str(x).upper() for x in views if isinstance(x, str) and x and x != "nan"}
    if v & {"PA", "PA LLD"}:
        return "含PA"
    if "AP" in v:
        return "只AP"
    if v & {"LATERAL", "LL"}:
        return "只侧位"
    return "未知"


def study_groups(csv_path: Path) -> dict[str, str]:
    """study → 分组。"""
    d = pd.read_csv(csv_path, dtype=str)
    out: dict[str, str] = {}
    for sid, g in d.groupby("Study_id"):
        out[sid] = classify(list(g["ViewPosition"].dropna()))
    return out


def proportions(groups: dict[str, str], among: list[str] | None = None) -> dict[str, float]:
    keys = among if among is not None else list(groups)
    c = Counter(groups[k] for k in keys)
    n = sum(c.values()) or 1
    return {g: c.get(g, 0) / n for g in GROUP_ORDER}


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    v = [roc_auc_score(y[:, c], p[:, c])
         for c in range(NUM_CLASSES)
         if 0 < y[:, c].sum() < len(y)]
    return float(np.mean(v)) if v else float("nan")


def per_class(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    out = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        if 0 < y[:, c].sum() < len(y):
            out[c] = roc_auc_score(y[:, c], p[:, c])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="体位偏移能否解释本地 vs 线上落差")
    ap.add_argument("--val-pred", required=True, help="fold-0 的 val_pred.npz")
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    z = np.load(args.val_pred, allow_pickle=False)
    img_probs = z["img_probs"].astype(np.float64)
    img_sidx = z["img_sidx"].astype(np.int64)
    study_ids = [str(s) for s in z["study_ids"]]
    y = z["labels"].astype(np.float64)

    n_st = len(study_ids)
    sp = np.zeros((n_st, NUM_CLASSES))
    np.maximum.at(sp, img_sidx, img_probs)

    g_train = study_groups(Path(args.train_csv))
    g_test = study_groups(Path(args.test_csv))

    L: list[str] = []
    add = L.append

    add("# 体位偏移能否解释 79.67 → 73.80")
    add("")
    add(f"fold-0 验证集 {n_st:,} 个 study；"
        f"官方 test 共 {len(g_test):,} 个 study。")
    add("")

    # ---- 1. 三边组成 ----
    p_val = proportions(g_train, study_ids)
    p_test = proportions(g_test)
    add("## ① 体位组成")
    add("")
    add("| 分组 | fold-0 验证集 | 官方 test | 差 |")
    add("|---|---:|---:|---:|")
    for g in GROUP_ORDER:
        add(f"| {g} | {p_val[g] * 100:.1f}% | {p_test[g] * 100:.1f}% | "
            f"{(p_test[g] - p_val[g]) * 100:+.1f} pp |")
    add("")

    # ---- 2. 分组 AUC ----
    groups = np.array([g_train.get(s, "未知") for s in study_ids])
    overall = macro_auc(y, sp)
    add("## ② 各分组的宏平均 AUC（同一份权重，只按体位切）")
    add("")
    add("| 分组 | study 数 | 宏平均 AUC |")
    add("|---|---:|---:|")
    add(f"| **全部** | {n_st:,} | **{overall:.4f}** |")
    gauc: dict[str, float] = {}
    for g in GROUP_ORDER:
        m = groups == g
        if m.sum() >= 30:
            a = macro_auc(y[m], sp[m])
            gauc[g] = a
            add(f"| {g} | {int(m.sum()):,} | {a:.4f} |")
        else:
            add(f"| {g} | {int(m.sum()):,} | 样本太少，跳过 |")
    add("")

    # ---- 3. 按 test 组成为权重重算 ----
    west = {g: p_test[g] for g in gauc}
    tot = sum(west.values()) or 1.0
    reweighted = sum(gauc[g] * w for g, w in west.items()) / tot
    add("## ③ 按 test 体位组成重新加权")
    add("")
    add("假设「同一体位组内 AUC 不变」，只按组成变化外推到 test：")
    add("")
    add(f"- fold-0 原始（按验证集自身组成）：**{overall:.4f}**")
    add(f"- 按 test 组成重加权：**{reweighted:.4f}**")
    add(f"- 体位偏移造成的落差：**{reweighted - overall:+.4f}**")
    add(f"- 真实落差（本地 → 线上）：**-0.0587**")
    share = (reweighted - overall) / -0.0587 if reweighted != overall else 0.0
    add(f"- ⇒ 体位偏移可解释真实落差的 **{share * 100:.0f}%**")
    add("")

    # ---- 4. 逐类：哪些类对体位最敏感 ----
    a_all = per_class(y, sp)
    add("## ④ 逐类：体位敏感度")
    add("")
    add("| 类别 | 全部 | 含PA | 只AP | 差（只AP − 含PA） |")
    add("|---|---:|---:|---:|---:|")
    m_pa = groups == "含PA"
    m_ap = groups == "只AP"
    for c in range(NUM_CLASSES):
        a_pa = (roc_auc_score(y[m_pa, c], sp[m_pa, c])
                if 0 < y[m_pa, c].sum() < m_pa.sum() else np.nan)
        a_ap = (roc_auc_score(y[m_ap, c], sp[m_ap, c])
                if 0 < y[m_ap, c].sum() < m_ap.sum() else np.nan)
        add(f"| c{c + 1} | {a_all[c]:.4f} | {a_pa:.4f} | {a_ap:.4f} | {a_ap - a_pa:+.4f} |")
    add("")

    text = "\n".join(L)

    # ---- 5. 拆混淆：体位 × 图数 联合重加权 ----
    # 「只AP」的 study 绝大多数只有 1 张图，所以「AP 更难」可能只是「单图更难」。
    # 这两件事对训练策略的含义完全不同：
    #   若主因是体位 → 按体位配平采样 / 体位作为条件输入
    #   若主因是图数 → 聚合方式要改 / 单图 study 需要单独优化
    cnt_val = np.bincount(img_sidx, minlength=n_st)
    d_test = pd.read_csv(args.test_csv, dtype=str)
    cnt_test_map = d_test.groupby("Study_id").size().to_dict()

    def cell(view_g: str, single: bool) -> str:
        return f"{view_g}/{'单图' if single else '多图'}"

    val_cell = np.array([cell(groups[i], cnt_val[i] == 1) for i in range(n_st)])
    test_cells = []
    for sid, g in g_test.items():
        test_cells.append(cell(g, cnt_test_map.get(sid, 1) == 1))
    test_p = Counter(test_cells)
    n_test = sum(test_p.values()) or 1

    L2: list[str] = []
    L2.append("## ⑤ 拆混淆：体位 × 图数")
    L2.append("")
    L2.append("「只AP」的 study 绝大多数只有 1 张图，所以必须先分清到底是"
              "**体位**更难还是**单图**更难。")
    L2.append("")
    L2.append("| 单元格 | fold-0 study 数 | fold-0 占比 | test 占比 | 宏平均 AUC |")
    L2.append("|---|---:|---:|---:|---:|")
    cell_auc: dict[str, float] = {}
    for cname in sorted(set(val_cell) | set(test_p)):
        m = val_cell == cname
        w_t = test_p.get(cname, 0) / n_test
        if m.sum() >= 30:
            a = macro_auc(y[m], sp[m])
            cell_auc[cname] = a
            L2.append(f"| {cname} | {int(m.sum()):,} | "
                      f"{m.mean() * 100:.1f}% | {w_t * 100:.1f}% | {a:.4f} |")
        else:
            L2.append(f"| {cname} | {int(m.sum()):,} | "
                      f"{m.mean() * 100:.1f}% | {w_t * 100:.1f}% | 样本太少 |")
    L2.append("")

    if cell_auc:
        wsum = sum(test_p.get(c, 0) / n_test for c in cell_auc)
        joint = sum(cell_auc[c] * (test_p.get(c, 0) / n_test)
                    for c in cell_auc) / (wsum or 1.0)
        L2.append(f"- 按 test 的 **体位 × 图数** 联合重加权：**{joint:.4f}**"
                  f"（相对 fold-0 原始 {overall:.4f} 差 {joint - overall:+.4f}）")
        L2.append(f"- 只看体位重加权（上一节）：{reweighted:.4f}")
        L2.append(f"- 真实落差：-0.0587")
        L2.append(f"- ⇒ 联合重加权可解释真实落差的 "
                  f"**{(joint - overall) / -0.0587 * 100:.0f}%**")
        L2.append("")
        L2.append("**这是全项目第一个「可迁移的本地分数」。** 它按 test 的实际组成加权，"
                  "所以和线上分同口径 —— 以后判断模型好坏要用它，不用原始 fold-0 分数。")

    text = text + "\n" + "\n".join(L2)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(text.encode("utf-8"))
        print(f"\n-> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"[INTERNAL] view_shift_check.py 异常: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        sys.exit(3)
