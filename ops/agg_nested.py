"""ops/agg_nested.py —— study 内聚合形式的**嵌套**结算（唯一还没被诚实检验过的零成本旋钮）

背景：attn_agg 的「诊断 2」报了一个 +0.004094
=============================================
逐类选聚合形式（mean / max / top2 / blend_w），按患者 5 折 OOF，得到
    OOF 全 mean 0.817568  →  OOF 逐类最优 0.821662   增益 +0.004094
如果这个数是真的，它比 subject 平滑（+0.000822 → 线上 +0.16）大 5 倍。

但**它不能信**，两个原因叠在一起：
  1) **池化伪影**：`oof_mean`(0.817568) 比同一口径的全量 `insample_mean`(0.821252)
     低 0.0037。同一个 mean 聚合，逐折预测拼起来算一次 AUC 就掉了 0.0037 ——
     因为 5 折出来的分数量纲不一致，拼接本身就在破坏排序。基线被压低了。
  2) **选择偏差**：逐类在 7 种形式里挑最大，且挑的正是那组被伪影搅过的数。
     10 个类各自挑一次 = 10 次选择，用同一批 OOF 数选、又在同一批数上报。

正确做法是嵌套
==============
  留一折：用**其余 4 折**的逐折均值挑每类的形式，再在**留出的那一折**上评。
  5 折转一圈，得到 5 个「折外」AUC，取平均。基线同样按「逐折平均」算
  （不是池化），这样两边同口径，选择也不碰被评的那一折。
  再给一个**零决策对照**：全部 10 类用同一个形式（不选），逐折平均。

判据
====
- 只有在**嵌套**估计为正、且 5 折里多数为正、且 bootstrap CI 不跨 0 时，才算真增益。
- 折叠的随机划分本身是个自由度，所以整条流程跑两个 seed，两遍都要为正。
- 出件默认关闭（`--emit none`）：从 npz 重造 CSV 与线上件有 mean|Δ|≈1.5e-3 的偏差
  （采集用 fp32 权重、线上用 int8 量化的 w02），这个偏差必须先算清才敢拿去交。
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ops.attn_agg import (  # noqa: E402
    load_label_map, load_npz_img, load_per_class, load_subject_map,
    patient_folds, study_bags,
)
from ops.metrics import ALL_CLASSES, EVAL_CLASSES, macro_of  # noqa: E402

NUM_CLASSES = 10
#: ⚠️ 官方主指标只算前 9 类（c10 No Finding 不计分，2026-11-06 答疑）。
#: 凡以 macro 为判据的选择（聚合形式、blend w、超参）都必须用 EVAL_CLASSES。
FORMS = ("mean", "max", "top2", "blend0.25", "blend0.50", "blend0.75")


def _auc(x: np.ndarray, y: np.ndarray) -> float:
    """单类 AUC。attn_agg.macro_auc 吃的是 (n,10) 的全矩阵，这里只要一列。"""
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, x))


def die(msg: str):
    print(f"  [FAIL] {msg}")
    raise SystemExit(4)


def member_form_stats(rid_img, members, c: int, bags, n_study: int) -> dict:
    """每个成员在每个 study 上的 mean / max / top2（图级概率 → study 级）。"""
    acc = {f: np.zeros((len(members), n_study)) for f in ("mean", "max", "top2")}
    for mi, m in enumerate(members):
        p = rid_img[m][:, c - 1]
        for si, idx in enumerate(bags):
            if len(idx) == 0:
                continue
            v = p[idx]
            acc["mean"][mi, si] = v.mean()
            acc["max"][mi, si] = v.max()
            k2 = min(2, len(v))
            acc["top2"][mi, si] = np.sort(v)[-k2:].mean()
    return acc


def class_columns(rid_img, per_class, c: int, bags, n_study: int) -> dict:
    """某一类的 6 种聚合形式 → study 级列（成员等权）。"""
    ms = [m for m in per_class[c] if m in rid_img]
    if not ms:
        die(f"c{c} 的成员一个都不在 npz 里")
    st = member_form_stats(rid_img, ms, c, bags, n_study)
    out = {}
    for f in ("mean", "max", "top2"):
        out[f] = st[f].mean(axis=0)
    for w in (0.25, 0.50, 0.75):
        out[f"blend{w:.2f}"] = w * out["mean"] + (1 - w) * out["max"]
    return out


def build_all(rid_img, per_class, bags, n_study) -> dict:
    """{(c, form): 列}"""
    cols = {}
    for c in range(1, NUM_CLASSES + 1):
        cc = class_columns(rid_img, per_class, c, bags, n_study)
        for f, v in cc.items():
            cols[(c, f)] = v
    return cols


def fold_aucs(cols, Y, folds) -> dict:
    """{form: [每折 macro AUC]}，外加 {form: 池化 OOF 的 macro AUC} 作对照。"""
    per_fold = {f: [] for f in FORMS}
    pooled = {}
    for f in FORMS:
        # 池化：把 5 折的折外预测拼起来算一次（attn_agg 的口径，作对照用）
        P = np.zeros((len(Y), NUM_CLASSES))
        for rows in folds:
            for c in range(1, NUM_CLASSES + 1):
                P[rows, c - 1] = cols[(c, f)][rows]
        vals = []
        for c in range(1, NUM_CLASSES + 1):
            y = Y[:, c - 1]
            if 0 < y.sum() < len(y):
                vals.append(_auc(P[:, c - 1], y))
        pooled[f] = float(np.mean(vals)) if vals else float("nan")
        for rows in folds:
            vs = []
            for c in range(1, NUM_CLASSES + 1):
                y = Y[rows, c - 1]
                if 0 < y.sum() < len(y):
                    vs.append(_auc(cols[(c, f)][rows], y))
            per_fold[f].append(float(np.mean(vs)) if vs else float("nan"))
    return {"per_fold": per_fold, "pooled_oof": pooled}


def per_class_fold_auc(cols, Y, folds) -> dict:
    """{(c, form): [每折 AUC]}，嵌套选形式时要用逐类、逐折的读数。"""
    out = {}
    for c in range(1, NUM_CLASSES + 1):
        y_all = Y[:, c - 1]
        for f in FORMS:
            v = []
            for rows in folds:
                y = y_all[rows]
                v.append(_auc(cols[(c, f)][rows], y) if 0 < y.sum() < len(y)
                         else float("nan"))
            out[(c, f)] = v
    return out


def nested_selection(pc_auc: dict, folds) -> dict:
    """留一折选形式、在留出折上评。返回逐折 AUC、每折每类选了什么、稳定性。"""
    n_fold = len(folds)
    chosen_per_fold = []
    fold_vals = []
    for j in range(n_fold):
        picks = {}
        for c in range(1, NUM_CLASSES + 1):
            best, bv = None, -np.inf
            for f in FORMS:
                vals = [pc_auc[(c, f)][t] for t in range(n_fold) if t != j]
                vals = [v for v in vals if not np.isnan(v)]
                if not vals:
                    continue
                m = float(np.mean(vals))
                if m > bv:
                    best, bv = f, m
            picks[c] = best
        chosen_per_fold.append(picks)
        vs = []
        for c in range(1, NUM_CLASSES + 1):
            vs.append(pc_auc[(c, picks[c])][j])
        fold_vals.append(float(np.nanmean(vs)))
    stab = {}
    for c in range(1, NUM_CLASSES + 1):
        cnt = {}
        for picks in chosen_per_fold:
            cnt[picks[c]] = cnt.get(picks[c], 0) + 1
        stab[c] = cnt
    return {"fold_values": fold_vals, "chosen_per_fold": chosen_per_fold,
            "stability": stab}


def paired_stats(a: list, b: list) -> dict:
    d = np.array(a, dtype=float) - np.array(b, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return {"mean": float("nan"), "se": float("nan"), "positive": 0, "n": 0}
    return {"mean": float(d.mean()),
            "se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan"),
            "positive": int((d > 0).sum()), "n": int(len(d)),
            "diffs": [round(float(x), 6) for x in d]}


def bootstrap_gain(cols, Y, folds, pc_auc, picks_by_fold, chosen_form_by_class,
                   n_boot: int, seed: int) -> dict:
    """在每折内部按**患者**重采样，看「选出来的形式 − mean」这个差稳不稳。

    重采样只在折内做，所以不会把选择过程弄脏；每种抽样都重新算两边 AUC 的差，
    得到差值的分布。比只看 5 个点的均值靠谱。
    """
    rng = np.random.RandomState(seed)
    diffs = []
    for _ in range(n_boot):
        tot_sel, tot_mean = [], []
        for j, rows in enumerate(folds):
            draw = rng.choice(rows, size=len(rows), replace=True)
            vs_sel, vs_mean = [], []
            for c in range(1, NUM_CLASSES + 1):
                y = Y[draw, c - 1]
                if not (0 < y.sum() < len(y)):
                    continue
                f = chosen_form_by_class[c]
                vs_sel.append(_auc(cols[(c, f)][draw], y))
                vs_mean.append(_auc(cols[(c, "mean")][draw], y))
            if vs_sel:
                tot_sel.append(float(np.mean(vs_sel)))
                tot_mean.append(float(np.mean(vs_mean)))
        if tot_sel:
            diffs.append(float(np.mean(tot_sel) - np.mean(tot_mean)))
    if not diffs:
        return {"n": 0}
    d = np.array(diffs)
    return {"n": int(len(d)), "mean": float(d.mean()),
            "p05": float(np.percentile(d, 5)), "p95": float(np.percentile(d, 95)),
            "positive_ratio": float((d > 0).mean())}


def train_select(rid_tr, ids_tr, sidx_tr, per_class, Ytr, subj_tr, folds: int,
                 seed: int) -> dict:
    """在 **train** 上按患者分折选每类形式，再拿去评 valid。

    为什么这一条比 valid 内部嵌套更重要：选形式这件事本身是「学出来的」，
    在 valid 里选、又想在 valid 上看效果，天生有偏；而 train 有 18,513 个 study、
    11,055 个患者，选出来的东西是**真的折外** —— 选在 train、评在 valid，
    两边不共享任何患者。这才是能直接部署的协议。
    """
    bags = study_bags(sidx_tr, len(ids_tr))
    cols = build_all(rid_tr, per_class, bags, len(ids_tr))
    fl = patient_folds(ids_tr, subj_tr, folds, seed=seed)
    pc = per_class_fold_auc(cols, Ytr, fl)
    picks, table = {}, {}
    for c in range(1, NUM_CLASSES + 1):
        best, bv = "mean", -np.inf
        row = {}
        for f in FORMS:
            vals = [v for v in pc[(c, f)] if not np.isnan(v)]
            m = float(np.mean(vals)) if vals else -np.inf
            row[f] = m
            if m > bv:
                best, bv = f, m
        picks[c] = best
        table[c] = row
    form_mean = {f: float(np.mean([table[c][f] for c in range(1, NUM_CLASSES + 1)]))
                 for f in FORMS}
    return {"picks": picks, "per_class_train_auc": table, "train_form_mean": form_mean,
            "cols": cols, "fold_sizes": [len(r) for r in fl],
            "train_studies": len(ids_tr)}


def build_test_columns(rid_te, per_class, sidx_te, n_study) -> dict:
    bags = study_bags(sidx_te, n_study)
    return build_all(rid_te, per_class, bags, n_study)


def emit_candidate(cols_te, picks, test_ids, base_csv: Path, alpha: float,
                   out_csv: Path) -> dict:
    """按选中的形式生成提交表，并报告与底座（线上那一件）的偏差。"""
    import csv as _csv

    from ops.alpha_boot import load_subject_map, smooth_cols
    from ops.attn_agg import write_submission_like_base
    S = np.stack([cols_te[(c, picks[c])] for c in range(1, NUM_CLASSES + 1)], axis=1)
    if alpha < 1.0:
        subj = load_subject_map(base_csv)
        sm = smooth_cols({c: S[:, c - 1] for c in range(1, NUM_CLASSES + 1)},
                         test_ids, subj, alpha)
        S = np.stack([sm[c] for c in range(1, NUM_CLASSES + 1)], axis=1)
    p = write_submission_like_base(base_csv, S, test_ids, out_csv)

    def load(path):
        out = {}
        with path.open(encoding="utf-8-sig", newline="") as f:
            rd = _csv.reader(f)
            next(rd)
            for r in rd:
                if len(r) >= 4:
                    out[(r[1].strip(), int(r[2]))] = float(r[3])
        return out

    # 与底座逐格比：从 npz 重造天然带偏差（采集用 fp32 权重、线上用 int8 量化的 w02），
    # 这个偏差必须量化出来，否则不知道交上去的是「改了形式」还是「换了模型」。
    ref, mine = load(base_csv), load(p)
    keys = set(ref) & set(mine)
    d = np.array([abs(ref[k] - mine[k]) for k in keys]) if keys else np.zeros(1)
    return {"csv": str(p), "bytes": p.stat().st_size, "alpha": alpha,
            "n_cells": len(keys), "max_abs_vs_base": float(d.max()),
            "mean_abs_vs_base": float(d.mean())}


def blend_columns(cols, w: float) -> dict:
    """全局单一形式：blend_w = w·mean + (1−w)·max。w=1 就是 mean，w=0 就是 max。"""
    return {c: w * cols[(c, "mean")] + (1 - w) * cols[(c, "max")]
            for c in range(1, NUM_CLASSES + 1)}


def per_fold_macro(cc: dict, Y: np.ndarray, folds) -> list:
    """一组逐类列 → 每折的 macro AUC（逐折平均，不池化）。

    ⚠️ 官方主指标只算前 9 类（c10 No Finding 不计分，2026-11-06 答疑）。
    这里只累加 EVAL_CLASSES，c10 的列不参与。要算 10 类对照请用 metrics.macro_of。
    """
    out = []
    for rows in folds:
        vs = []
        for c in EVAL_CLASSES:
            y = Y[rows, c - 1]
            if 0 < y.sum() < len(y):
                vs.append(_auc(cc[c][rows], y))
        out.append(float(np.mean(vs)) if vs else float("nan"))
    return out


def emit_from_columns(class_cols: dict, test_ids, base_csv: Path, alpha: float,
                      out_csv: Path) -> dict:
    """按给定的逐类 study 级列生成提交表，并报告与底座（线上那一件）的偏差。"""
    import csv as _csv

    from ops.alpha_boot import load_subject_map, smooth_cols
    from ops.attn_agg import write_submission_like_base
    S = np.stack([class_cols[c] for c in range(1, NUM_CLASSES + 1)], axis=1)
    if alpha < 1.0:
        subj = load_subject_map(base_csv)
        sm = smooth_cols({c: S[:, c - 1] for c in range(1, NUM_CLASSES + 1)},
                         test_ids, subj, alpha)
        S = np.stack([sm[c] for c in range(1, NUM_CLASSES + 1)], axis=1)
    p = write_submission_like_base(base_csv, S, test_ids, out_csv)

    def load(path):
        out = {}
        with path.open(encoding="utf-8-sig", newline="") as f:
            rd = _csv.reader(f)
            next(rd)
            for r in rd:
                if len(r) >= 4:
                    out[(r[1].strip(), int(r[2]))] = float(r[3])
        return out

    # 与底座逐格比：从 npz 重造天然带偏差（采集 fp32 权重 / 线上 int8 的 w02），
    # 这个偏差必须量化，否则不知道交上去的是「改了聚合」还是「换了东西」。
    ref, mine = load(base_csv), load(p)
    keys = set(ref) & set(mine)
    d = np.array([abs(ref[k] - mine[k]) for k in keys]) if keys else np.zeros(1)
    return {"csv": str(p), "bytes": p.stat().st_size, "alpha": alpha,
            "n_cells": len(keys), "max_abs_vs_base": float(d.max()),
            "mean_abs_vs_base": float(d.mean())}


def main() -> int:
    ap = argparse.ArgumentParser(description="study 内聚合形式的嵌套结算")
    ap.add_argument("--valid-npz", required=True)
    ap.add_argument("--per-class-json", required=True)
    ap.add_argument("--labels-csv", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", default="0,1", help="折叠划分的随机种子，两遍都要为正")
    ap.add_argument("--boot", type=int, default=800)
    ap.add_argument("--train-npz", default=None, help="在 train 上选形式、再评 valid（可部署协议）")
    ap.add_argument("--train-labels", default=None)
    ap.add_argument("--train-folds", type=int, default=5)
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261103,
                    help="bootstrap 自己的随机种子（b1124k 崩在漏了这个参数：代码里用了 args.seed）")
    ap.add_argument("--test-npz", default=None)
    ap.add_argument("--base-csv", default=None, help="线上那一件（出件时按它的顺序与换行符）")
    ap.add_argument("--alpha", type=float, default=0.80, help="出件时叠加的 subject 平滑系数")
    ap.add_argument("--min-gain", type=float, default=0.0)
    ap.add_argument("--global-w-grid", default="",
                    help="全局单一 blend 的 w 网格，如 0.50,0.60,0.70,0.80,0.90")
    ap.add_argument("--global-boot", type=int, default=0,
                    help="对「全局 blend vs mean」做折内 patient bootstrap 的次数")
    ap.add_argument("--global-alpha-grid", default="",
                    help="选定 w 之后再扫 α（如 1.0,0.9,0.85,0.8,0.75,0.7），"
                         "因为 blend 会改变 α 的最优点")
    ap.add_argument("--emit", default="none",
                    choices=["none", "train-select", "global-form"])
    ap.add_argument("--out-dir", default=None, help="出件目录")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    rid, ids, sidx = load_npz_img(Path(args.valid_npz))
    n_study = len(ids)
    per_class = load_per_class(Path(args.per_class_json))
    lab = load_label_map(Path(args.labels_csv))
    subj_of = load_subject_map(Path(args.labels_csv))
    miss = [s for s in ids if s not in lab]
    if miss:
        die(f"valid 有 {len(miss)} 个 study 没标签")
    Y = np.stack([lab[s] for s in ids])
    bags = study_bags(sidx, n_study)

    print("=" * 78)
    print(f"valid {n_study} study / {len(set(subj_of.get(s) for s in ids))} 患者")
    print(f"聚合形式 {len(FORMS)} 种：{' / '.join(FORMS)}")
    print("=" * 78)
    print("")
    print("构建 6 种形式的逐类列 …")
    cols = build_all(rid, per_class, bags, n_study)

    # 全量（不折）口径，作为读数基准
    full_mean, full_best = [], []
    for c in range(1, NUM_CLASSES + 1):
        y = Y[:, c - 1]
        if not (0 < y.sum() < len(y)):
            continue
        full_mean.append(_auc(cols[(c, "mean")], y))
        full_best.append(max(_auc(cols[(c, f)], y) for f in FORMS))
    print(f"  全量口径：all-mean {np.mean(full_mean):.6f}   "
          f"逐类取最好（**严重过拟合，只看作上界**）{np.mean(full_best):.6f}")

    report = {"valid_studies": n_study, "forms": list(FORMS),
              "full_all_mean": float(np.mean(full_mean)),
              "full_best_oracle": float(np.mean(full_best)),
              "seeds": {}}

    for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
        folds = patient_folds(ids, subj_of, args.folds, seed=seed)
        print("")
        print("=" * 78)
        print(f"[折叠 seed={seed}]  {len(folds)} 折，按患者分组，折大小 "
              f"{[len(r) for r in folds]}")
        fa = fold_aucs(cols, Y, folds)
        pc_auc = per_class_fold_auc(cols, Y, folds)

        print(f"  {'形式':<12}{'逐折平均':>11}{'±se':>9}{'池化 OOF':>11}{'逐折':>34}")
        rows = []
        for f in FORMS:
            v = np.array(fa["per_fold"][f], dtype=float)
            se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
            rows.append({"form": f, "fold_mean": float(v.mean()), "se": float(se),
                         "pooled_oof": fa["pooled_oof"][f],
                         "per_fold": [round(float(x), 6) for x in v]})
            print(f"  {f:<12}{v.mean():>11.6f}{se:>9.6f}{fa['pooled_oof'][f]:>11.6f}"
                  f"   {' '.join(f'{x:.4f}' for x in v)}")
        # 零决策对照：全局单一形式里最好的那个（也带选择，但只有 1 次而不是 10 次）
        best_global = max(rows, key=lambda r: r["fold_mean"])
        mean_row = next(r for r in rows if r["form"] == "mean")
        print(f"  → 零决策最优形式 {best_global['form']}  "
              f"逐折平均 {best_global['fold_mean']:.6f}  "
              f"（相对 mean {best_global['fold_mean'] - mean_row['fold_mean']:+.6f}）")

        ns = nested_selection(pc_auc, folds)
        gains = paired_stats(ns["fold_values"], fa["per_fold"]["mean"])
        print("")
        print(f"  【嵌套选择】留一折选形式、在留出折评")
        print(f"    嵌套估计 {np.mean(ns['fold_values']):.6f}   "
              f"对照 mean {np.mean(fa['per_fold']['mean']):.6f}"
              f"   Δ {gains['mean']:+.6f} ± {gains['se']:.6f}")
        print(f"    逐折 Δ {gains.get('diffs')}  正 {gains['positive']}/{gains['n']} 折")
        for c in range(1, NUM_CLASSES + 1):
            print(f"    c{c:<2} 各折选：{ns['stability'][c]}")
        # 用最后一折的选择作为「如果真要部署会用哪套」（多数票更稳）
        picks = {}
        for c in range(1, NUM_CLASSES + 1):
            cnt = ns["stability"][c]
            picks[c] = max(cnt, key=lambda k: cnt[k])
        print(f"    多数票形式：{[picks[c] for c in range(1, NUM_CLASSES + 1)]}")

        boot = bootstrap_gain(cols, Y, folds, pc_auc, ns["chosen_per_fold"], picks,
                             args.boot, seed=1000 + seed)
        print(f"    折内 bootstrap {boot.get('n')} 次：Δ 均值 {boot.get('mean', float('nan')):+.6f}"
              f"  [p05 {boot.get('p05', float('nan')):+.6f}, "
              f"p95 {boot.get('p95', float('nan')):+.6f}]  "
              f"正的比例 {boot.get('positive_ratio', float('nan')):.3f}")

        report["seeds"][str(seed)] = {
            "fold_sizes": [len(r) for r in folds], "forms": rows,
            "best_global_form": best_global["form"],
            "global_gain": best_global["fold_mean"] - mean_row["fold_mean"],
            "nested": {"fold_values": [round(float(x), 6) for x in ns["fold_values"]],
                       "gain": gains, "picks_by_majority": {str(k): v for k, v in picks.items()},
                       "stability": {str(k): v for k, v in ns["stability"].items()}},
            "bootstrap": boot,
        }

    # ---------------- 判据 ----------------
    print("")
    print("=" * 78)
    print("判据（两条都要满足才算真增益）")
    ok = True
    for seed, d in report["seeds"].items():
        g = d["nested"]["gain"]
        b = d["bootstrap"]
        pos = g["mean"] > 0 and g["positive"] >= 3
        sig = (b.get("p05") is not None and b["p05"] > 0)
        print(f"  seed={seed}: 嵌套 Δ {g['mean']:+.6f} ({g['positive']}/{g['n']} 折为正)"
              f"  bootstrap p05 {b.get('p05')}")
        if not pos:
            print("    → 嵌套 Δ 不为主或多折为负：**不认**")
            ok = False
        elif not sig:
            print("    → Δ 为正但 CI 跨 0：**证据不足，先不出件**")
            ok = False
    if ok:
        print("  ✅ 两个折叠 seed 的嵌套 Δ 都为正、且 bootstrap CI 不跨 0")
    else:
        print("  ❌ 聚合形式这条轴**不再往出件方向走**"
              "（attn_agg 那个 +0.004094 是池化伪影 + 选择偏差，已排除）")

    # ---------------- 全局单一形式（零决策）：blend w 网格 ----------------
    gres = None
    w_grid = [float(x) for x in args.global_w_grid.split(",") if x.strip()]
    if w_grid:
        print("")
        print("=" * 78)
        print("【零决策：全局单一 blend_w】w·mean + (1−w)·max，10 类用同一个 w")
        per_seed = {}
        for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
            fl = patient_folds(ids, subj_of, args.folds, seed=seed)
            base_mean = per_fold_macro(blend_columns(cols, 1.0), Y, fl)
            row = {}
            for w in w_grid:
                fm = per_fold_macro(blend_columns(cols, w), Y, fl)
                row[w] = {"per_fold": [round(x, 6) for x in fm],
                          "fold_mean": float(np.mean(fm)),
                          "delta": float(np.mean(fm) - np.mean(base_mean))}
            per_seed[seed] = {"baseline_fold_mean": float(np.mean(base_mean)),
                              "w": {f"{w:.2f}": v for w, v in row.items()}}
        print(f"  {'w':>6}" + "".join(f"{'seed' + str(sd):>12}" for sd in per_seed)
              + f"{'均值':>12}{'最小值':>12}")
        summary = {}
        for w in w_grid:
            ds = [per_seed[sd]["w"][f"{w:.2f}"]["delta"] for sd in per_seed]
            summary[w] = ds
            print(f"  {w:>6.2f}" + "".join(f"{d:>+12.6f}" for d in ds)
                  + f"{np.mean(ds):>+12.6f}{np.min(ds):>+12.6f}")
        # 选 w：先要求**每个 seed 都为正**，再在平顶里按**最差 seed** 选（不按平均）。
        # b1124k 的实测高台：w∈[0.55,0.95] 共 9 档在 3 个 seed 上全为正，平均
        # +0.0002~+0.0011。这种平顶上取「平均最高」等于挑噪声，部署要看最坏情况。
        all_pos = [w for w in w_grid if min(summary[w]) > 0]
        pick_pool = all_pos or w_grid
        w_best = max(pick_pool,
                     key=lambda w: (float(np.min(summary[w])), float(np.mean(summary[w]))))
        w_best_avg = max(pick_pool, key=lambda w: float(np.mean(summary[w])))
        print(f"  → 三个 seed 全为正的 w：{[round(w, 2) for w in all_pos] or '无'}")
        print(f"  → 按**最差 seed** 采用 w={w_best:.2f}"
              f"（最差 seed {np.min(summary[w_best]):+.6f}，平均 "
              f"{np.mean(summary[w_best]):+.6f}）")
        print(f"    对照：按平均最高会选 w={w_best_avg:.2f}"
              f"（平均 {np.mean(summary[w_best_avg]):+.6f}，最差 "
              f"{np.min(summary[w_best_avg]):+.6f}）—— 平顶上这个差不该被当信号")

        gboot = None
        if args.global_boot > 0:
            rng = np.random.RandomState(args.seed)
            bc = blend_columns(cols, w_best)
            bm = blend_columns(cols, 1.0)
            diffs = []
            for _ in range(args.global_boot):
                tot_a, tot_b = [], []
                for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
                    fl = patient_folds(ids, subj_of, args.folds, seed=seed)
                    for rows in fl:
                        draw = rng.choice(rows, size=len(rows), replace=True)
                        va, vb = [], []
                        for c in range(1, NUM_CLASSES + 1):
                            y = Y[draw, c - 1]
                            if not (0 < y.sum() < len(y)):
                                continue
                            va.append(_auc(bc[c][draw], y))
                            vb.append(_auc(bm[c][draw], y))
                        if va:
                            tot_a.append(float(np.mean(va)))
                            tot_b.append(float(np.mean(vb)))
                if tot_a:
                    diffs.append(float(np.mean(tot_a) - np.mean(tot_b)))
            if diffs:
                dd = np.array(diffs)
                gboot = {"n": int(len(dd)), "mean": float(dd.mean()),
                         "p05": float(np.percentile(dd, 5)),
                         "p95": float(np.percentile(dd, 95)),
                         "positive_ratio": float((dd > 0).mean())}
                print(f"  折内 bootstrap {gboot['n']} 次：Δ {gboot['mean']:+.6f}"
                      f"  [p05 {gboot['p05']:+.6f}, p95 {gboot['p95']:+.6f}]"
                      f"  正比例 {gboot['positive_ratio']:.3f}")
        ag = [float(x) for x in args.global_alpha_grid.split(",") if x.strip()]
        ares = None
        if ag:
            from ops.alpha_boot import smooth_cols as _smooth
            bc = blend_columns(cols, w_best)
            print("")
            print(f"  【w={w_best:.2f} 之后再扫 α】subject 平滑与 blend 作用在同一列上，"
                  f"α 的最优点可能移动")
            a_rows = {}
            for a in ag:
                per = []
                for seed in [int(x) for x in args.seeds.split(",") if x.strip()]:
                    fl = patient_folds(ids, subj_of, args.folds, seed=seed)
                    sm = _smooth({c: bc[c] for c in range(1, NUM_CLASSES + 1)},
                                 ids, subj_of, a)
                    per.append(float(np.mean(per_fold_macro(sm, Y, fl))))
                a_rows[a] = {"per_seed": [round(x, 6) for x in per],
                             "min": float(np.min(per)), "mean": float(np.mean(per))}
            print(f"  {'α':>6}" + "".join(f"{'seed' + str(sd):>12}" for sd in per_seed)
                  + f"{'均值':>12}{'最小':>12}")
            for a in ag:
                r = a_rows[a]
                print(f"  {a:>6.2f}" + "".join(f"{x:>+12.6f}" for x in
                                               [r["per_seed"][i] - a_rows[ag[0]]["per_seed"][i]
                                                for i in range(len(r["per_seed"]))])
                      + f"{r['mean'] - a_rows[ag[0]]['mean']:>+12.6f}"
                      f"{r['min'] - a_rows[ag[0]]['min']:>+12.6f}")
            a_best = max(ag, key=lambda a: (a_rows[a]["min"], a_rows[a]["mean"]))
            print(f"  → 按最差 seed 选 α={a_best:.2f}"
                  f"（第一行 α={ag[0]:.2f} 是参照，Δ 都是相对它算的）")
            ares = {"grid": ag, "rows": {f"{a:.2f}": a_rows[a] for a in ag},
                    "alpha_best": a_best, "ref_alpha": ag[0]}
        gres = {"w_grid": w_grid, "per_seed": {str(k): v for k, v in per_seed.items()},
                "alpha_after_blend": ares,
                "w_best": w_best, "w_best_by_mean": w_best_avg, "all_positive_w": [round(w, 3) for w in all_pos],
                "bootstrap": gboot}
        report["global_form"] = gres

        if args.emit == "global-form":
            if not (args.test_npz and args.base_csv):
                print("  ⚠️ 缺 --test-npz / --base-csv，只报数不出件")
            else:
                rid_te, ids_te, sidx_te = load_npz_img(Path(args.test_npz))
                cte = build_test_columns(rid_te, per_class, sidx_te, len(ids_te))
                out_dir = Path(args.out_dir or ".")
                out_dir.mkdir(parents=True, exist_ok=True)
                # α 用 w×α 扫描选出来的那个（按最差 seed），没有扫描才退回 --alpha
                _emit_alpha = (ares["alpha_best"] if ares else args.alpha)
                cand = emit_from_columns(
                    blend_columns(cte, w_best), ids_te, Path(args.base_csv), _emit_alpha,
                    out_dir / f"attn_blend{w_best:.2f}_a{_emit_alpha:.2f}.csv")
                print(f"  ✅ {cand['csv']}  {cand['bytes']:,} B  w={w_best:.2f}"
                      f" α={cand['alpha']}"
                      f"（来自 w×α 扫描：{ares['alpha_best'] if ares else '无，用默认'}）")
                print(f"     与底座 max|Δ|={cand['max_abs_vs_base']:.3e} "
                      f"mean|Δ|={cand['mean_abs_vs_base']:.3e}"
                      f"（重造自带偏差：采集 fp32 / 线上 int8）")
                report.setdefault("candidates", []).append(cand)

    # ---------------- 在 train 上选形式、评 valid（可部署协议） ----------------
    ts_ok = False
    if args.train_npz and args.train_labels:
        print("")
        print("=" * 78)
        print("【train 选形式 → valid 评】这是能直接部署的协议（选与评不共享患者）")
        rid_tr, ids_tr, sidx_tr = load_npz_img(Path(args.train_npz))
        lab_tr = load_label_map(Path(args.train_labels))
        subj_tr = load_subject_map(Path(args.train_labels))
        m_tr = [s for s in ids_tr if s not in lab_tr]
        if m_tr:
            die(f"train 有 {len(m_tr)} 个 study 没标签")
        Ytr = np.stack([lab_tr[s] for s in ids_tr])
        over = set(subj_tr.get(s) for s in ids_tr) & set(subj_of.get(s) for s in ids)
        if over:
            die(f"train/valid 患者重叠 {len(over)} 个 —— 选出来的形式会污染评估")
        ts = train_select(rid_tr, ids_tr, sidx_tr, per_class, Ytr, subj_tr,
                          args.train_folds, args.train_seed)
        print(f"  train {ts['train_studies']} study，{args.train_folds} 折，"
              f"折大小 {ts['fold_sizes']}")
        print(f"  {'形式':<12}{'train 折外':>12}")
        for f in FORMS:
            print(f"  {f:<12}{ts['train_form_mean'][f]:>12.6f}")
        print(f"  选出来的逐类形式：{[ts['picks'][c] for c in range(1, NUM_CLASSES + 1)]}")

        def _valid_macro(picks):
            """valid 上的 macro —— 只算 9 个计分类（c10 不计分）。"""
            per = {}
            for c in ALL_CLASSES:
                y = Y[:, c - 1]
                if 0 < y.sum() < len(y):
                    per[c] = _auc(cols[(c, picks[c])], y)
            return macro_of(per, EVAL_CLASSES)

        m_mean = _valid_macro({c: "mean" for c in ALL_CLASSES})
        m_pick = _valid_macro(ts["picks"])
        best_global = max(FORMS, key=lambda f: ts["train_form_mean"][f])
        m_global = _valid_macro({c: best_global for c in ALL_CLASSES})
        print(f"  valid: all-mean {m_mean:.6f}   train 逐类选 {m_pick:.6f} "
              f"(Δ {m_pick - m_mean:+.6f})"
              f"   零决策 {best_global} {m_global:.6f} (Δ {m_global - m_mean:+.6f})"
              f"   [口径: 前 {len(EVAL_CLASSES)} 类, c10 不计分]")
        report["train_select"] = {
            "train_studies": ts["train_studies"],
            "train_form_mean": ts["train_form_mean"],
            "picks": {str(c): ts["picks"][c] for c in range(1, NUM_CLASSES + 1)},
            "valid_all_mean": m_mean, "valid_selected": m_pick,
            "valid_gain": m_pick - m_mean,
            "best_global_form": best_global, "valid_global": m_global,
            "valid_global_gain": m_global - m_mean,
        }
        ts_ok = m_pick - m_mean > args.min_gain
        print("  → " + ("train 选出来的形式在 valid 上为正，可以考虑出件"
                        if ts_ok else "train 选出来的形式在 valid 上不为正：**不出件**"))

        if args.emit == "train-select" and ts_ok:
            if not (args.test_npz and args.base_csv):
                print("  ⚠️ 缺 --test-npz / --base-csv，只报数不出件")
            else:
                rid_te, ids_te, sidx_te = load_npz_img(Path(args.test_npz))
                cte = build_test_columns(rid_te, per_class, sidx_te, len(ids_te))
                out_dir = Path(args.out_dir or ".")
                out_dir.mkdir(parents=True, exist_ok=True)
                cand = emit_candidate(cte, ts["picks"], ids_te, Path(args.base_csv),
                                      args.alpha, out_dir / "attn_form_trainsel.csv")
                print(f"  ✅ {cand['csv']}  {cand['bytes']:,} B  α={cand['alpha']}")
                print(f"     与底座 max|Δ|={cand['max_abs_vs_base']:.3e} "
                      f"mean|Δ|={cand['mean_abs_vs_base']:.3e}"
                      f"（重造自带偏差：采集 fp32 / 线上 int8）")
                report["candidates"] = [cand]
    else:
        print("")
        print("  [SKIP] 没给 --train-npz / --train-labels，跳过「train 选 → valid 评」")

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  报告 {p}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:                                        # noqa: BLE001
        traceback.print_exc()
        print(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(4)
