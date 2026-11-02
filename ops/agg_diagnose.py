#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""agg_diagnose.py —— 给「study 内聚合方式」这条轴定价

背景（为什么需要这个脚本）
------------------------------------------------------------------
提交件是 **study 级**概率。测试集 2,218 张图 / 1,414 个 study ≈ 1.57 图/study。
一张 study 的多张图怎么聚合成一个概率，直接决定提交值 —— 但整条链上它被写死成 mean：

  src/train.py:1743   选 best.pth 用 cfg.agg（g04/k01/k04/m02 是 **max**，i05/t02/w02 是 mean）
  scripts/collect_member_probs.py:135   存 npz 用 **mean**
  submit/code/utils.py:312 agg_study_mean   提交用 **mean**

也就是说 7 个部署成员里有 4 个是「在 max 口径下被选为最优」的，提交时却按 mean 使用；
而所有历史融合结论也都是在 mean 口径下求出来的。这个错配从未被检查过。

本脚本做三件事
------------------------------------------------------------------
1. **定价**：算图级 macro-AUC 与 study 级 mean AUC 的差。图级是「不可提交的上界」
   （提交必须是 study 级），差值就是聚合这一步损耗掉的排序能力。
2. **对比**：同一批成员，study 级分别用 mean / max / per-member（各自训练口径）聚合，
   再用逐类成员表融合，比较 macro-AUC。
3. **锚点**：--expect-auc 用来验证口径。study-mean 融合必须等于现方案的分
   （w02 表 = 0.8212526），对不上说明标签或聚合实现有问题，直接退出。

用法
------------------------------------------------------------------
  python ops/agg_diagnose.py --npz valid_img.npz --labels-csv $CXR_DATA/cxr_first/valid.csv \
      --per-class-json ops/perclass_w02.json --expect-auc 0.8212526 --out report.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

NUM_CLASSES = 10


def fail(msg: str) -> int:
    print(f"  [FAIL] {msg}")
    return 4


def die(msg: str):
    print(f"  [FAIL] {msg}")
    raise SystemExit(4)


# ---------------------------------------------------------------- 标签
def load_subject_map(path: Path) -> dict[str, str]:
    """study_id -> subject_id。患者分组用（折划分要按患者切，避免同一患者跨折泄漏）。"""
    m: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip().lower() for h in next(rd)]
        if "study_id" not in head or "subject_id" not in head:
            return {}
        i_s, i_j = head.index("study_id"), head.index("subject_id")
        for r in rd:
            if len(r) <= max(i_s, i_j):
                continue
            m.setdefault(r[i_s].strip(), r[i_j].strip())
    return m


def load_labels(path: Path) -> dict[str, np.ndarray]:
    """官方标签 CSV -> {study_id: 10 维 0/1}。

    与 src/dataset.py:load_label_map 同口径：按 Study_id 为**每个出现过的 study**
    建条目（空标签=全 0）+ 解析分号多标签串。
    2026-10-28 的故障就是只认纯数字，把多标签串整行丢掉，859 个 study 里丢了 348。
    """
    y: dict[str, np.ndarray] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip() for h in next(rd)]
        low = [h.lower() for h in head]
        if "study_id" not in low or "predict_class" not in low:
            die(f"标签表头要含 Study_id/Predict_class，实际 {head}")
        i_s, i_c = low.index("study_id"), low.index("predict_class")
        for r in rd:
            if not r or len(r) <= max(i_s, i_c):
                continue
            s = r[i_s].strip()
            if not s:
                continue
            v = y.get(s)
            if v is None:
                v = np.zeros(NUM_CLASSES, dtype=np.float64)
                y[s] = v
            raw = r[i_c].strip()
            if not raw or raw.lower() in ("nan", "none", "null"):
                continue
            for p in raw.split(";"):
                p = p.strip()
                if p.isdigit() and 1 <= int(p) <= NUM_CLASSES:
                    v[int(p) - 1] = 1.0
    return y


def macro_auc(P: np.ndarray, Y: np.ndarray, tag: str = "") -> tuple[float, list]:
    """逐类 AUC 再平均。单类只有一个取值的类跳过（AUC 未定义）。"""
    from sklearn.metrics import roc_auc_score

    if P.shape != Y.shape:
        die(f"形状不符 {P.shape} vs {Y.shape} {tag}")
    per = []
    for c in range(NUM_CLASSES):
        y = Y[:, c]
        per.append(float("nan") if y.min() == y.max() else float(roc_auc_score(y, P[:, c])))
    ok = [v for v in per if v == v]
    return (float(sum(ok) / len(ok)) if ok else float("nan")), per


# ---------------------------------------------------------------- 聚合
def agg_study(img: np.ndarray, sidx: np.ndarray, n_study: int, how: str) -> np.ndarray:
    """图级 (n_img,10) -> study 级 (n_study,10)。how ∈ {mean, max}。"""
    out = np.zeros((n_study, NUM_CLASSES), dtype=np.float64)
    if how == "mean":
        np.add.at(out, sidx, img.astype(np.float64))
        cnt = np.bincount(sidx, minlength=n_study).astype(np.float64)
        return out / np.maximum(cnt, 1)[:, None]
    if how == "max":
        np.maximum.at(out, sidx, img.astype(np.float64))
        return out
    die(f"未知聚合 {how}")


def fuse(per_member: dict[str, np.ndarray], per_class: dict[int, list[str]],
         names: list[str]) -> np.ndarray:
    """按逐类成员表融合：每类对该类成员取等权平均。"""
    n = next(iter(per_member.values())).shape[0]
    out = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    for c in range(1, NUM_CLASSES + 1):
        ms = [m for m in per_class[c] if m in per_member]
        if not ms:
            die(f"c{c} 的成员一个都不在 npz 里")
        out[:, c - 1] = np.mean([per_member[m][:, c - 1] for m in ms], axis=0)
    return out


# ---------------------------------------------------------------- 逐类聚合
def per_class_agg_analysis(rid_img, sidx, study_ids, labels, per_class,
                           keep, subject_of, folds: int, min_pos: int) -> dict:
    """**逐类**比较聚合方式 —— 直接对应评测结构。

    评测是「10 个独立的逐类 AUC 再等权平均」，所以「study 内怎么聚合」也不该全局统一：
    弥漫性病变（多张图都该高）适合 mean，局灶性病变（只要一张图拍到）适合 max。
    全局选一种 = 强迫 10 个结构不同的类用同一个函数。

    过拟合风险与对策：每类在 {mean, max} 里选，10 类就是 2^10 种组合。直接在 valid 上
    选会过拟合，所以做**按患者分组的 K 折折外验证**：在 K-1 折上选每类最优聚合，
    在留出的那一折上评，汇总得到 OOF macro。in-sample 的「逐类最优」只作上界参考。

    返回 {per_class: [...], insample_macro, oof_macro, folds: [...]}
    """
    from sklearn.metrics import roc_auc_score

    n_study = len(study_ids)
    S = {how: {rid: agg_study(rid_img[rid], sidx, n_study, how) for rid in rid_img}
         for how in ("mean", "max")}
    hows = ("mean", "max")

    # 每类融合后的 study 级概率（按各聚合方式），形状 (n_study,)
    col = {how: {} for how in hows}
    for c in range(1, NUM_CLASSES + 1):
        ms = [m for m in per_class[c] if m in rid_img]
        if not ms:
            continue
        for how in hows:
            col[how][c] = np.mean([S[how][m][:, c - 1] for m in ms], axis=0)

    Y = np.asarray([labels[study_ids[i]] for i in keep])
    rows, insample_best = [], []
    for c in range(1, NUM_CLASSES + 1):
        if c not in col["mean"]:
            continue
        y = Y[:, c - 1]
        pos = int(y.sum())
        rec = {"class": c, "positives": pos}
        for how in hows:
            p = col[how][c][keep]
            rec[how] = (float(roc_auc_score(y, p)) if 0 < pos < len(y) else float("nan"))
        ok = [rec[h] for h in hows if rec[h] == rec[h]]
        rec["best"] = max(hows, key=lambda h: rec[h] if rec[h] == rec[h] else -9) if ok else "-"
        rec["gain_vs_mean"] = (rec[rec["best"]] - rec["mean"]) if rec["best"] in hows else 0.0
        rec["usable"] = pos >= int(min_pos)
        rows.append(rec)
        # 只有「阳性数够 + 该类的 AUC 可算」才进入 in-sample 上界统计；
        # 否则 nan 会被算进均值，把整个上界变成 nan。
        if rec["usable"] and rec["best"] in hows:
            insample_best.append(rec[rec["best"]])
        elif rec["mean"] == rec["mean"]:
            insample_best.append(rec["mean"])

    insample_macro = float(np.mean(insample_best)) if insample_best else float("nan")

    # ---- 按患者分组的 K 折折外验证 ----
    subj = [subject_of.get(study_ids[i], study_ids[i]) for i in keep]
    uniq = sorted(set(subj))
    rng = np.random.default_rng(20261102)
    order = rng.permutation(len(uniq))
    fold_of_subj = {uniq[k]: int(idx % folds) for idx, k in enumerate(order)}

    fold_rows = []
    oof_correct_choices = []
    for f in range(folds):
        te = [j for j, s in enumerate(subj) if fold_of_subj[s] == f]
        tr = [j for j, s in enumerate(subj) if fold_of_subj[s] != f]
        if len(te) < 5 or len(tr) < 20:
            continue
        chosen, fold_macro = {}, []
        for c in range(1, NUM_CLASSES + 1):
            if c not in col["mean"]:
                continue
            y_tr = Y[tr, c - 1]
            pos_tr = int(y_tr.sum())
            how = "mean"
            if pos_tr >= int(min_pos) and 0 < pos_tr < len(y_tr):
                best, best_auc = "mean", -9.0
                for h in hows:
                    v = roc_auc_score(y_tr, col[h][c][keep][tr])
                    if v > best_auc:
                        best, best_auc = h, v
                how = best
            chosen[c] = how
            y_te = Y[te, c - 1]
            if 0 < y_te.sum() < len(y_te):
                fold_macro.append(float(roc_auc_score(y_te, col[how][c][keep][te])))
        if fold_macro:
            fold_rows.append({"fold": f, "n_test": len(te),
                              "macro": float(np.mean(fold_macro)), "chosen": chosen})
        oof_correct_choices.append(chosen)

    # 基线：全部 mean 的折外 macro
    base_rows = []
    for f in range(folds):
        te = [j for j, s in enumerate(subj) if fold_of_subj[s] == f]
        if len(te) < 5:
            continue
        vals = []
        for c in range(1, NUM_CLASSES + 1):
            if c not in col["mean"]:
                continue
            y_te = Y[te, c - 1]
            if 0 < y_te.sum() < len(y_te):
                vals.append(float(roc_auc_score(y_te, col["mean"][c][keep][te])))
        if vals:
            base_rows.append(float(np.mean(vals)))

    oof_macro = float(np.mean([r["macro"] for r in fold_rows])) if fold_rows else float("nan")
    base_macro = float(np.mean(base_rows)) if base_rows else float("nan")
    return {"per_class": rows,
            "insample_macro_best_per_class": insample_macro,
            "oof_macro": oof_macro,
            "oof_control_all_mean": base_macro,
            "oof_gain": (oof_macro - base_macro) if (oof_macro == oof_macro and base_macro == base_macro) else float("nan"),
            "folds": fold_rows}


# ---------------------------------------------------------------- 成员×逐类
def member_class_table(rid_img, sidx, study_ids, labels, keep, agg_how="mean") -> dict:
    """**每个成员 × 每一类** 的 AUC —— 这块之前从没算过。

    为什么需要：评测是逐类等权平均，所以「某个弱类上池里有没有更强的单模」是
    零训练成本就能回答的问题；而「每类的阳性数」决定这个类的 AUC 是不是噪声。
    c1 只有 24 个阳性，它的 AUC 标准误约 ±0.05，不可验证；c8 有 214 个，
    样本量足够，才是真正可打的弱类。
    """
    from sklearn.metrics import roc_auc_score

    n_study = len(study_ids)
    Y = np.asarray([labels[study_ids[i]] for i in keep])
    pos = [int(Y[:, c].sum()) for c in range(NUM_CLASSES)]
    rows = []
    for rid in sorted(rid_img):
        S = agg_study(rid_img[rid], sidx, n_study, agg_how)
        rec = {"rid": rid, "per_class": {}}
        for c in range(NUM_CLASSES):
            y = Y[:, c]
            rec["per_class"][c + 1] = (float(roc_auc_score(y, S[keep, c]))
                                       if 0 < pos[c] < len(y) else float("nan"))
        ok = [v for v in rec["per_class"].values() if v == v]
        rec["macro"] = float(np.mean(ok)) if ok else float("nan")
        rows.append(rec)
    best = {}
    for c in range(1, NUM_CLASSES + 1):
        cand = [(r["per_class"][c], r["rid"]) for r in rows if r["per_class"][c] == r["per_class"][c]]
        best[c] = max(cand) if cand else (float("nan"), "-")
    # n_study 一并返回：判断某个类的 AUC 是"可打"还是"噪声"时，
    # 光有阳性数不够，还要阴性数才能算 Hanley–McNeil 的标准误。
    return {"rows": rows, "positives": pos, "n_study": int(n_study),
            "class_best": best}


# ---------------------------------------------------------------- 逐类换成员
def _auc_or_nan(y, p) -> float:
    from sklearn.metrics import roc_auc_score
    if len(y) == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, p))


def _paired_bootstrap_auc(y, p_cur, p_new, groups: dict[str, list[int]], rounds: int,
                          seed: int = 0) -> tuple[float, float]:
    """按**患者聚类**做配对 bootstrap，返回 **Δ AUC** 的 95% 区间。

    为什么必须配对 + 按患者：同一个患者的多个 study 不是独立样本，按 study 重采样
    会把区间算窄；而两个方案用的是同一批 study，差值必须逐样本配对才有意义。
    这与 candidate_manifest.json 里现成的 `bootstrap.unit = paired patient clusters` 同口径。

    ⚠️ 重采样的统计量必须是 **AUC 的差**，不是「概率差的均值」：
    2026-11-02 的第一版就错算成后者，于是报出「Δ=+0.0027，95%[+0.037,+0.058]」——
    点估计和区间根本不是一个量纲，等于没算。
    """
    from sklearn.metrics import roc_auc_score

    keys = [k for k, idx in groups.items() if idx]
    if len(keys) < 5:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(rounds):
        pick = rng.integers(0, len(keys), len(keys))
        idx = np.concatenate([groups[keys[i]] for i in pick])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        ds.append(float(roc_auc_score(yy, p_new[idx]) - roc_auc_score(yy, p_cur[idx])))
    if len(ds) < max(10, rounds // 2):
        return float("nan"), float("nan")
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return float(lo), float(hi)


def per_class_sweep(rid_img, sidx, study_ids, labels, per_class, keep,
                    subject_of: dict[str, str], topk: int = 5,
                    bootstrap_rounds: int = 0, min_gain: float = 0.0) -> dict:
    """**逐类**枚举「换掉一个成员」的所有方案，用 study-mean 口径在 valid 上实测。

    为什么需要：2026-11-02 那次只拿「单模逐类 AUC 谁高」当判据，就换了一个成员，
    结果 `--replace` 是**成员级**的，t02 在 c1/c4/c6/c8 四个类里一起被换掉 ——
    目标类 c8 涨了 +0.0134，c4 却换成了全场最弱的那个。单模 AUC 的高低**不等于**
    融合 AUC 的高低，必须直接量融合。

    口径说明：交付管线里每个成员的 study 概率都是「图级概率的 study 内均值」，
    所以这里一律用 study-mean（不加权、不按成员训练口径），与底座 CSV 同源。

    bootstrap 只跑 **Δ 最高的 topk 个**方案：每次都要重算两遍 AUC，
    全枚举（每类最多 ~50 个）跑 1000 轮会很慢，而只有靠前的几个才可能被采纳。
    """
    n_study = len(study_ids)
    S = {rid: agg_study(rid_img[rid], sidx, n_study, "mean") for rid in rid_img}
    Y = np.asarray([labels[study_ids[i]] for i in keep])

    gmap: dict[str, list[int]] = {}
    if bootstrap_rounds:
        for j, i in enumerate(keep):
            sub = subject_of.get(study_ids[i], study_ids[i])
            gmap.setdefault(sub, []).append(j)

    rows = []
    for c in range(1, NUM_CLASSES + 1):
        cur = [m for m in per_class[c] if m in S]
        if not cur:
            rows.append({"class": c, "skipped": "成员都不在 npz 里", "variants": []})
            continue
        y = Y[:, c - 1]
        pos = int(y.sum())

        def fused(ms):
            return np.mean([S[m][keep, c - 1] for m in ms], axis=0)

        base_p = fused(cur)
        base_auc = _auc_or_nan(y, base_p)
        var = []
        for o in cur:
            for nw in S:
                if nw in cur:
                    continue
                ms = [nw if m == o else m for m in cur]
                p = fused(ms)
                auc = _auc_or_nan(y, p)
                if auc != auc:
                    continue
                var.append({"kind": "replace", "old": o, "new": nw, "auc": auc,
                            "delta": auc - base_auc, "_p": p})
        # 「加一个成员」是**另一个动作**，不能漏：有些类上单个成员就比整组融合强
        # （c8 的 i04 0.7317 vs 融合 0.7306），这时换掉弱的不如把强的加进来。
        for nw in S:
            if nw in cur:
                continue
            p = fused(list(cur) + [nw])
            auc = _auc_or_nan(y, p)
            if auc != auc:
                continue
            var.append({"kind": "add", "old": None, "new": nw, "auc": auc,
                        "delta": auc - base_auc, "_p": p})
        var.sort(key=lambda r: -r["delta"])
        for v in var[:topk]:
            if bootstrap_rounds:
                v["ci95"] = _paired_bootstrap_auc(y, base_p, v.pop("_p"),
                                                  gmap, bootstrap_rounds)
            else:
                v.pop("_p", None)
        for v in var[topk:]:
            v.pop("_p", None)

        singles = sorted(((_auc_or_nan(y, S[m][keep, c - 1]), m) for m in S),
                         key=lambda t: -(t[0] if t[0] == t[0] else -1))
        best_single = {"rid": singles[0][1], "auc": singles[0][0]} if singles else None

        rows.append({
            "class": c, "positives": pos, "n_members": len(cur),
            "current_members": cur, "current_auc": base_auc,
            "best_single": best_single,
            "variants": var[:topk],
            "n_variants": len(var),
            "adoptable": [v for v in var[:topk] if v["delta"] >= min_gain
                          and ("ci95" not in v or v["ci95"][0] > 0)],
        })
    return {"rows": rows, "bootstrap_rounds": bootstrap_rounds, "min_gain": min_gain}


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="含 <rid>__img / study_idx 的 npz")
    ap.add_argument("--labels-csv", required=True)
    ap.add_argument("--per-class-json", default=None,
                    help="逐类成员表；给了才算融合口径对比")
    ap.add_argument("--expect-auc", type=float, default=None,
                    help="锚点：study-mean 融合的 macro-AUC 必须等于它")
    ap.add_argument("--expect-tol", type=float, default=5e-6)
    ap.add_argument("--agg-map", default="",
                    help="手工指定训练口径，格式 g04=max,k01=max,i05=mean；"
                         "不给则优先读 npz 里的 agg_trained")
    ap.add_argument("--per-class-agg", action="store_true",
                    help="逐类比较聚合方式（对应评测的「10 个独立逐类 AUC 再平均」结构）。"
                         "带按患者分组的 K 折折外验证，防止 2^10 种组合过拟合。")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--min-pos", type=int, default=30,
                    help="某类阳性 study 少于这个数就不给它单独选聚合（噪声大），退回 mean")
    ap.add_argument("--member-class-table", action="store_true",
                    help="输出「每个成员 × 每一类」的 AUC 表 + 每类阳性数 + 每类最强成员。"
                         "用来回答：某个弱类上池里是不是已经有更强的单模（零训练成本）")
    ap.add_argument("--per-class-sweep", action="store_true",
                    help="逐类枚举「换掉一个成员」的所有方案，用 study-mean 口径**实测融合 AUC**。"
                         "单模逐类 AUC 高 ≠ 融合 AUC 高，且 --replace 是成员级的会一次动好几类；"
                         "这个开关就是用来把这种猜测变成测量。")
    ap.add_argument("--sweep-topk", type=int, default=5)
    ap.add_argument("--sweep-bootstrap", type=int, default=0,
                    help="配对 patient-cluster bootstrap 轮数，0=不算。"
                         "开了之后每个方案会带 Δ 的 95% 区间；区间下界 ≤0 就别当真有增益")
    ap.add_argument("--sweep-min-gain", type=float, default=0.0,
                    help="只把这些方案标成 adoptable（Δ ≥ 该值）")
    ap.add_argument("--out", default=None, help="写 report.json")
    args = ap.parse_args()

    d = np.load(Path(args.npz), allow_pickle=True)
    if "study_idx" not in d.files:
        return fail("npz 里没有 study_idx —— 采集时要用 --save-image-level")
    sidx = np.asarray(d["study_idx"], dtype=np.int64)
    study_ids = [str(s) for s in d["study_ids"]]
    n_study = len(study_ids)
    n_img = len(sidx)

    print("=" * 78)
    print(f"npz {Path(args.npz).name}  {n_img:,} 图 / {n_study:,} study"
          f"  ≈ {n_img / max(n_study, 1):.2f} 图/study")

    rid_img = {k[: -len("__img")]: np.asarray(d[k], dtype=np.float64)
               for k in d.files if k.endswith("__img")}
    if not rid_img:
        return fail("npz 里没有任何 <rid>__img —— 采集时要用 --save-image-level")
    for rid, a in rid_img.items():
        if a.shape != (n_img, NUM_CLASSES):
            die(f"{rid} 图级形状 {a.shape} 不是 ({n_img},{NUM_CLASSES})")

    # 训练口径：优先 npz 里的 agg_trained，其次 --agg-map
    manual = {}
    if args.agg_map:
        for kv in args.agg_map.split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                manual[k.strip()] = v.strip().lower()
    agg_of: dict[str, str] = {}
    for rid in rid_img:
        how = None
        mk = f"{rid}__meta"
        if mk in d.files:
            try:
                how = json.loads(str(d[mk])).get("agg_trained")
            except Exception:                                  # noqa: BLE001
                how = None
        if not how:
            short = rid.split("_")[0]
            how = manual.get(short) or manual.get(rid)
        agg_of[rid] = str(how).lower() if how in ("mean", "max") else "mean"

    labels = load_labels(Path(args.labels_csv))
    keep = [i for i, s in enumerate(study_ids) if s in labels]
    miss = n_study - len(keep)
    print(f"标签 {len(labels)} study；study 里缺标签 {miss}")
    if miss and args.expect_auc is not None:
        return fail(f"缺 {miss} 个 study 的标签，锚点校验没有意义")
    Y = np.asarray([labels[study_ids[i]] for i in keep])

    # ---- 1) 逐成员：图级 vs study-mean vs study-max ----
    print("")
    print(f"  {'成员':<12}{'训练agg':>8}{'图级AUC':>10}{'study-mean':>12}{'study-max':>11}"
          f"{'图级-mean':>11}")
    print("  " + "-" * 65)
    rows = []
    for rid in sorted(rid_img):
        img = rid_img[rid]
        y_img = np.asarray([labels[study_ids[j]] for j in sidx])      # 图沿用所属 study 的标签
        a_img, _ = macro_auc(img, y_img, "img")
        s_mean = agg_study(img, sidx, n_study, "mean")
        s_max = agg_study(img, sidx, n_study, "max")
        a_mean, _ = macro_auc(s_mean[keep], Y, "mean")
        a_max, _ = macro_auc(s_max[keep], Y, "max")
        rows.append({"rid": rid, "agg_trained": agg_of[rid],
                     "auc_image": a_img, "auc_study_mean": a_mean, "auc_study_max": a_max})
        print(f"  {rid.split('_')[0]:<12}{agg_of[rid]:>8}{a_img:>10.6f}{a_mean:>12.6f}"
              f"{a_max:>11.6f}{a_img - a_mean:>+11.6f}")

    # ---- 2) 融合口径对比 ----
    fused = None
    if args.per_class_json:
        pj = json.loads(Path(args.per_class_json).read_text(encoding="utf-8"))
        pc = pj.get("per_class_members") or pj.get("perclass", {}).get("per_class_members")
        if not pc:
            die("per-class json 里找不到 per_class_members")
        per_class = {}
        for k, v in pc.items():
            ks = str(k).strip().lstrip("cC")
            if ks.isdigit():
                per_class[int(ks)] = list(v)

        def build(how_map: dict[str, str]) -> dict[str, np.ndarray]:
            out = {}
            for rid, img in rid_img.items():
                out[rid] = agg_study(img, sidx, n_study, how_map[rid])
            return out

        need = {m for ms in per_class.values() for m in ms}
        lack = sorted(need - set(rid_img))
        if lack:
            print(f"\n  [WARN] 逐类表引用的成员缺图级概率：{[m.split('_')[0] for m in lack]}")
            print(f"         融合只按现有成员平均，口径会变，结果仅供参考")

        cands = {
            "study-mean（现状）": {r: "mean" for r in rid_img},
            "study-max（全部）": {r: "max" for r in rid_img},
            "per-member（各自训练口径）": agg_of,
        }
        print("")
        print("  融合后 macro-AUC（逐类成员表，成员内等权）：")
        print("  " + "-" * 65)
        frows = {}
        for tag, hm in cands.items():
            pm = build(hm)
            P = fuse(pm, per_class, list(rid_img))
            a, _ = macro_auc(P[keep], Y, tag)
            frows[tag] = a
            print(f"  {tag:<28}{a:.6f}")
        # 图级上界的融合（不可提交，仅作参照）
        y_img = np.asarray([labels[study_ids[j]] for j in sidx])
        Pf = np.zeros((n_img, NUM_CLASSES), dtype=np.float64)
        for c in range(1, NUM_CLASSES + 1):
            ms = [m for m in per_class[c] if m in rid_img]
            if ms:
                Pf[:, c - 1] = np.mean([rid_img[m][:, c - 1] for m in ms], axis=0)
        a_up, _ = macro_auc(Pf, y_img, "image-level")
        print(f"  {'图级融合（上界，不可提交）':<28}{a_up:.6f}")

        cur = frows["study-mean（现状）"]
        if args.expect_auc is not None:
            dev = abs(cur - args.expect_auc)
            if dev > args.expect_tol:
                print(f"\n  [FAIL] 口径锚点不符：study-mean 融合 {cur:.7f}，"
                      f"期望 {args.expect_auc:.7f}，偏差 {dev:.2e}")
                return fail("口径不对，上面的对比都不可用")
            print(f"\n  [OK] 口径锚点通过：study-mean 融合 = {cur:.7f}")

        print("")
        print("  ── 结论 ──")
        print(f"  聚合损耗（图级 − study-mean）= {a_up - cur:+.6f}")
        for tag in ("study-max（全部）", "per-member（各自训练口径）"):
            print(f"  {tag} 相对现状 = {frows[tag] - cur:+.6f}")
        fused = {"current": cur, "image_upper": a_up, **{k: v for k, v in frows.items()}}

    pcres = None
    if args.per_class_agg:
        if not args.per_class_json:
            return fail("--per-class-agg 需要同时给 --per-class-json")
        pj = json.loads(Path(args.per_class_json).read_text(encoding="utf-8"))
        pcj = pj.get("per_class_members") or pj.get("perclass", {}).get("per_class_members")
        per_class = {}
        for k, v in pcj.items():
            ks = str(k).strip().lstrip("cC")
            if ks.isdigit():
                per_class[int(ks)] = list(v)
        subject_of = load_subject_map(Path(args.labels_csv))
        pcres = per_class_agg_analysis(
            rid_img, sidx, study_ids, labels, per_class, keep,
            subject_of, args.cv_folds, args.min_pos)

        print("")
        print("  逐类聚合分析：每类在 {mean, max} 间选，按患者分组 "
              f"{args.cv_folds} 折折外验证")
        print(f"  {'类':>4}{'阳性数':>8}{'mean':>10}{'max':>10}{'选':>7}{'该类增益':>11}")
        print("  " + "-" * 52)
        for r in pcres["per_class"]:
            mark = "" if r["usable"] else "  (阳性少，不选)"
            print(f"  c{r['class']:<3}{r['positives']:>8}{r['mean']:>10.6f}"
                  f"{r['max']:>10.6f}{str(r['best']):>7}{r['gain_vs_mean']:>+11.6f}{mark}")
        print("")
        print(f"  in-sample 逐类最优（上界，不可采信）  {pcres['insample_macro_best_per_class']:.6f}")
        print(f"  折外 OOF（逐类选聚合）              {pcres['oof_macro']:.6f}")
        print(f"  折外基线（全 mean）                 {pcres['oof_control_all_mean']:.6f}")
        print(f"  OOF 增益                            {pcres['oof_gain']:+.6f}")
        for fr in pcres["folds"]:
            print(f"    折{fr['fold']} n={fr['n_test']:<4} macro={fr['macro']:.6f}  "
                  f"选择={{{', '.join(f'c{k}:{v}' for k, v in sorted(fr['chosen'].items()))}}}")
        # 选 max 的类占多少比例 —— 如果全折都选 mean，说明这道题上聚合方式改不动
        n_max = sum(1 for fr in pcres["folds"] for v in fr["chosen"].values() if v == "max")
        n_all = sum(len(fr["chosen"]) for fr in pcres["folds"])
        print(f"  折叠中选择 max 的比例：{n_max}/{n_all}"
              f"（{'逐类选择没起作用，全选 mean' if n_max == 0 else '有类偏好 max'}）")
        print("")
        if pcres["oof_gain"] != pcres["oof_gain"]:
            print("  → OOF 无法计算，结论不可用")
        elif pcres["oof_gain"] >= 0.002:
            print(f"  → OOF 增益 {pcres['oof_gain']:+.6f} ≥ +0.002，逐类聚合值得改提交管线")
        else:
            print(f"  → OOF 增益 {pcres['oof_gain']:+.6f} < +0.002，逐类聚合不成立")

    mct = None
    if args.member_class_table:
        mct = member_class_table(rid_img, sidx, study_ids, labels, keep, "mean")
        pos = mct["positives"]
        print("")
        print("  每个成员 × 每一类 的 study-mean AUC（括号里是该类阳性 study 数）")
        hdr = "  成员        " + "".join(f"{'c' + str(c):>9}" for c in range(1, NUM_CLASSES + 1)) + f"{'macro':>9}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        print("  阳性数      " + "".join(f"{pos[c - 1]:>9}" for c in range(1, NUM_CLASSES + 1)))
        for r in sorted(mct["rows"], key=lambda x: -x["macro"]):
            short = r["rid"].split("_")[0]
            cells = "".join(f"{v:>9.4f}" if v == v else f"{'--':>9}"
                            for v in (r["per_class"][c] for c in range(1, NUM_CLASSES + 1)))
            print(f"  {short:<12}{cells}{r['macro']:>9.4f}")
        print("")
        print(f"  {'类':>4}{'阳性数':>8}{'最强单模':>12}{'该类AUC':>10}{'判定':>10}")
        print("  " + "-" * 46)
        for c in range(1, NUM_CLASSES + 1):
            v, rid = mct["class_best"][c]
            tag = "样本少,噪声" if pos[c - 1] < 30 else "可打"
            print(f"  c{c:<3}{pos[c - 1]:>8}{rid.split('_')[0]:>12}"
                  f"{(v if v == v else float('nan')):>10.4f}{tag:>10}")

    swp = None
    if args.per_class_sweep:
        if not args.per_class_json:
            return fail("--per-class-sweep 需要同时给 --per-class-json")
        pj = json.loads(Path(args.per_class_json).read_text(encoding="utf-8"))
        pcj = pj.get("per_class_members") or pj.get("perclass", {}).get("per_class_members")
        per_class = {}
        for k, v in pcj.items():
            ks = str(k).strip().lstrip("cC")
            if ks.isdigit():
                per_class[int(ks)] = list(v)
        subject_of = load_subject_map(Path(args.labels_csv))
        swp = per_class_sweep(rid_img, sidx, study_ids, labels, per_class, keep,
                              subject_of, args.sweep_topk,
                              args.sweep_bootstrap, args.sweep_min_gain)
        print("")
        print("  逐类换成员实测（study-mean 口径，直接量融合 AUC；")
        print(f"  配对 patient-cluster bootstrap {args.sweep_bootstrap} 轮，"
              f"adoptable 门槛 Δ ≥ {args.sweep_min_gain:+.4f}）")
        print(f"  {'类':>4}{'阳性':>6}{'n':>3}{'现状融合':>10}{'最强单模':>20}{'单模AUC':>9}"
              f"{'最佳改动 Δ':>12}{'95%区间':>20}{'可采纳':>7}")
        print("  " + "-" * 96)
        for r in swp["rows"]:
            if r.get("skipped"):
                print(f"  c{r['class']:<3}{'--':>6}{'--':>3}{r['skipped']}")
                continue
            bs = r["best_single"] or {"rid": "-", "auc": float("nan")}
            v0 = r["variants"][0] if r["variants"] else None
            ci = ""
            if v0 and "ci95" in v0:
                lo, hi = v0["ci95"]
                ci = f"[{lo:+.4f},{hi:+.4f}]" if lo == lo else "(区间不可算)"
            what = ""
            if v0:
                what = (f"+{v0['new'].split('_')[0]}" if v0["kind"] == "add"
                        else f"{v0['old'].split('_')[0]}→{v0['new'].split('_')[0]}")
            print(f"  c{r['class']:<3}{r['positives']:>6}{r['n_members']:>3}"
                  f"{r['current_auc']:>10.4f}{bs['rid'].split('_')[0]:>20}"
                  f"{(bs['auc'] if bs['auc'] == bs['auc'] else float('nan')):>9.4f}"
                  f"{what:>14}"
                  f"{(v0['delta'] if v0 else float('nan')):>+12.4f}{ci:>20}"
                  f"{(len(r['adoptable']) if r['adoptable'] else 0):>7}")
        print("")
        print("  每类 Top 改动明细（只列 Δ 最高的几个；成员级 --replace 会同时动好几个类，")
        print("  所以真要换必须用 --class-replace 逐类换）：")
        for r in swp["rows"]:
            if r.get("skipped") or not r["variants"]:
                continue
            print(f"    c{r['class']}  现状 {r['current_auc']:.4f}  "
                  f"成员 {[m.split('_')[0] for m in r['current_members']]}")
            for v in r["variants"]:
                ci = ""
                if "ci95" in v:
                    lo, hi = v["ci95"]
                    ci = f"  95%[{lo:+.4f},{hi:+.4f}]" if lo == lo else ""
                act = ("加 " + v["new"].split("_")[0] if v["kind"] == "add"
                       else f"{v['old'].split('_')[0]:>6} → {v['new'].split('_')[0]:<6}")
                print(f"      {act}"
                      f"AUC {v['auc']:.4f}  Δ {v['delta']:+.4f}{ci}")
        n_ad = sum(len(r.get("adoptable") or []) for r in swp["rows"])
        print("")
        print(f"  → 过门槛（Δ ≥ {args.sweep_min_gain:+.4f}）的方案共 {n_ad} 个")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"npz": str(args.npz), "n_img": int(n_img), "n_study": int(n_study),
             "members": rows, "fused": fused, "per_class_agg": pcres,
             "member_class_table": mct, "per_class_sweep": swp,
             "agg_of": agg_of}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n  报告 {args.out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:                                   # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(4)
