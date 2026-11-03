"""ops/alpha_boot.py —— α 该取多少：bootstrap 置信区间 + 按 test 的 k 分布重加权

为什么不能只用「valid 全局最优 0.80」
=====================================
线上 α=0.80 拿到 77.88（+0.16），我给 77.80 —— 说明**机制是对的**。但 0.80 是
valid 上 k=3.77 study/患者 处的最优，线上是 k=10.40。组内均值在 group 越大时
估得越准 ⇒ 越该信组均值 ⇒ α 越该小。所以 0.80 几乎肯定不是 test 上的最优点。

`ops/alpha_vs_k.py` 的做法是**分箱取最优再线性外推**。外推有两个软肋：
  1) 假设 α*(k) 线性；
  2) 最大只有 9+ 这一箱，外推到 10.40 只是刚好越过边界，而且 valid 里 k=62
     这种规模根本没有。
这个工具给两条更硬的证据：

方案 A：普通 patient-cluster bootstrap
  按患者有放回重采样 B 次，每次算所有 α 的 macro AUC，得到 α* 的分布而不是
  一个点。用来看「0.80 和 0.70 差的那 0.0003 到底是不是噪声」。

方案 B：**按 test 的 k 分布重加权重采样**（这是关键）
  官方 test 是 136 患者 / 1414 study = 10.40，且最大 62。valid 是 228/859=3.77。
  与其外推，不如**直接把 test 的患者 k 分布搬到 valid 上**：给每个 valid 患者
  一个权重 w = test_hist[bin] / valid_hist[bin]，按 w 有放回重采样，
  再在这个「长得像 test」的集合上扫 α。这是零参数、不拟合、只利用 test 自身
  结构的做法，和 subject 平滑本身是同一个思想。

    ⚠️ 权重必须**截顶**（默认 10 倍）。valid 里 9+ 只有几十个患者，
       若 test 的比例高出十几倍，不加顶会让重采样退化成反复抽同几个患者，
       AUC 的方差假性变小、α* 假性偏移。

方案 C：test 侧的「改动量」与「排序位移」
  没有 test 标签，但可以量化每一档 α 相对当前 77.88：
  多少比例的格子变了、（逐类）Spearman 与当前排序差多少。
  这是「交这一档风险多大」的直接读数，比猜「兑现率」靠谱。

纪律
====
- 平滑永远基于**完整患者组**的组均值（就是部署时的算法），重采样只改变**评估样本**。
  这样每个 α 的平滑列只算一次，成本可接受，统计含义也干净。
- 所有 α 都作用在**同一份** study 级列上，不吃任何 test 标签。
- 只有方案 B 的 α* 与方案 A 的 CI 同时支持「比 0.80 低」时，才建议动。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

import numpy as np

NUM_CLASSES = 10
# 与 alpha_vs_k.py 一致的分箱；最后一箱开口
BIN_EDGES = (1, 2, 3, 5, 9)
DEFAULT_GRID = "1.0,0.95,0.9,0.875,0.85,0.825,0.8,0.775,0.75,0.725,0.7,0.675,0.65,0.6,0.55,0.5"


def die(msg: str):
    print(f"  [FAIL] {msg}")
    raise SystemExit(4)


# ------------------------------------------------------------------ 读数据
def load_labels(path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip().lower() for h in next(rd)]
        i_s, i_c = head.index("study_id"), head.index("predict_class")
        for r in rd:
            if len(r) <= max(i_s, i_c):
                continue
            s = r[i_s].strip()
            if not s:
                continue
            v = out.setdefault(s, np.zeros(NUM_CLASSES, dtype=np.float32))
            raw = r[i_c].strip()
            if raw and raw.lower() not in ("nan", "none", "null"):
                for p in raw.split(";"):
                    p = p.strip()
                    if p.isdigit() and 1 <= int(p) <= NUM_CLASSES:
                        v[int(p) - 1] = 1.0
    return out


def load_subject_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip().lower() for h in next(rd)]
        i_s, i_st = head.index("subject_id"), head.index("study_id")
        for r in rd:
            if len(r) <= max(i_s, i_st):
                continue
            if r[i_st].strip():
                out[r[i_st].strip()] = r[i_s].strip()
    return out


def load_img_npz(path: Path, suffix: str = "__img"):
    d = np.load(path, allow_pickle=True)
    for k in ("study_idx", "study_ids"):
        if k not in d.files:
            die(f"{path.name} 里没有 {k}（要 --save-image-level）")
    sidx = np.asarray(d["study_idx"], dtype=np.int64)
    ids = [str(s) for s in d["study_ids"]]
    rid = {k[: -len(suffix)]: np.asarray(d[k], dtype=np.float64)
           for k in d.files if k.endswith(suffix)}
    if not rid:
        die(f"{path.name} 里没有 <rid>{suffix}")
    return rid, ids, sidx


def per_class_members(path: Path) -> dict[int, list[str]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    pcm = d.get("per_class_members") or d.get("perclass", {}).get("per_class_members")
    out = {}
    for k, v in pcm.items():
        ks = str(k).strip().lstrip("cC")
        if ks.isdigit() and 1 <= int(ks) <= NUM_CLASSES:
            out[int(ks)] = list(v)
    if len(out) != NUM_CLASSES:
        die(f"逐类表只解析出 {len(out)} 类")
    return out


def study_columns(rid_img, per_class, sidx, n_study) -> dict:
    """部署口径：先各成员 study 内图均值，再成员等权平均。"""
    cnt = np.bincount(sidx, minlength=n_study).astype(np.float64)
    out = {}
    for c in range(1, NUM_CLASSES + 1):
        ms = [m for m in per_class[c] if m in rid_img]
        if not ms:
            die(f"c{c} 成员一个都不在 npz 里")
        acc = np.zeros(n_study)
        for m in ms:
            num = np.zeros(n_study)
            np.add.at(num, sidx, rid_img[m][:, c - 1])
            acc += num / np.maximum(cnt, 1.0)
        out[c] = acc / len(ms)
    return out


# ------------------------------------------------------------------ 平滑
def smooth_cols(cols: dict, study_ids, subj_of, alpha: float) -> dict:
    """p' = α·p + (1−α)·组内均值；单 study 的 subject 必须逐位不变。"""
    if alpha >= 1.0:
        return {c: np.array(v, dtype=np.float64, copy=True) for c, v in cols.items()}
    grp: dict[str, list[int]] = {}
    for i, s in enumerate(study_ids):
        sub = subj_of.get(s)
        if sub is not None:
            grp.setdefault(sub, []).append(i)
    out = {}
    for c, v in cols.items():
        v = np.asarray(v, dtype=np.float64)
        w = v.copy()
        for _, idx in grp.items():
            if len(idx) < 2:
                continue                      # 单元素组原样跳过（浮点下 αp+(1−α)p ≠ p）
            w[idx] = alpha * v[idx] + (1.0 - alpha) * v[idx].mean()
        out[c] = w
    return out


def macro_auc_cols(cols: dict, Y: np.ndarray, rows=None) -> float:
    from sklearn.metrics import roc_auc_score
    if rows is not None:
        Y = Y[rows]
    v = []
    for c in range(1, NUM_CLASSES + 1):
        y = Y[:, c - 1]
        x = cols[c] if rows is None else cols[c][rows]
        if 0 < y.sum() < len(y):
            v.append(float(roc_auc_score(y, x)))
    return float(np.mean(v)) if v else float("nan")


# ------------------------------------------------------------------ 权重
def bin_of(ks: np.ndarray, edges=BIN_EDGES) -> np.ndarray:
    """箱号：1→0, 2→1, 3-4→2, 5-8→3, 9+→4。

    ⚠️ 阈值必须取 `edges[1:]`（= 2,3,5,9），不能取 `edges[1:-1]`：
    后者会把最后一箱的上界 9 丢掉，于是 9、40、62 全被并进「5-8」那一箱，
    「大 k 更该信组均值」这个核心变量就被抹平了。
    """
    lab = np.digitize(ks, list(edges[1:]), right=False)
    return np.minimum(lab, len(edges) - 1)


def k_hist(ks: np.ndarray, edges=BIN_EDGES) -> np.ndarray:
    h = np.zeros(len(edges), dtype=np.float64)
    for b in bin_of(ks, edges):
        h[int(b)] += 1
    return h


def reweight_probs(valid_ks: np.ndarray, test_ks: np.ndarray,
                   edges=BIN_EDGES, cap: float = 10.0) -> tuple[np.ndarray, dict]:
    """让 valid 的患者构成长得像 test：每个患者的权重 = test 箱频率 / valid 箱频率。

    test 在某个箱里一个都没有 ⇒ 该箱权重 0（合理：那个规模在 test 上不存在）。
    但若**所有** valid 患者都落在这种箱里（两个分布完全不相交），归一化会除零，
    此时退回均匀权重并打标 `disjoint=True` —— 静默退出等于把「测不出东西」
    伪装成「α*=0.80」，那是更坏的错。
    """
    hv, ht = k_hist(valid_ks, edges), k_hist(test_ks, edges)
    fv = hv / max(hv.sum(), 1.0)
    ft = ht / max(ht.sum(), 1.0)
    ratio = np.where(fv > 0, ft / np.maximum(fv, 1e-12), 0.0)
    ratio = np.minimum(ratio, cap)
    lab = bin_of(valid_ks, edges)
    w = ratio[lab]
    info = {"valid_hist": hv.astype(int).tolist(), "test_hist": ht.astype(int).tolist(),
            "ratio": [round(float(x), 3) for x in ratio], "cap": cap,
            "disjoint": False}
    if w.sum() <= 0:
        print("  ⚠️ test 与 valid 的 k 分布完全不相交，退回均匀权重"
              "（结论只能当参考，不能当 test 上的最优）")
        w = np.ones(len(valid_ks), dtype=np.float64)
        info["disjoint"] = True
    w = w / w.sum()
    return w, info


# ------------------------------------------------------------------ test 侧改动量
def test_shift(base_csv: Path, cols_by_alpha: dict, test_ids, alpha_ref: float) -> dict:
    """每一档 α 相对「α=参考值」在 test 上动了多少：格子比例 + 逐类 Spearman。"""
    ref = {}
    order = []
    with base_csv.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            if len(r) < 4:
                continue
            s = r[1].strip()
            if s not in ref:
                order.append(s)
            ref[(s, int(r[2]))] = float(r[3])
    pos = {s: i for i, s in enumerate(test_ids)}
    use = [s for s in order if s in pos]
    if not use:
        die("底座里的 study 在 test 排序里一个都找不到")
    out = {}
    for a, cols in cols_by_alpha.items():
        cell = 0
        tot = 0
        rhos = []
        for c in range(1, NUM_CLASSES + 1):
            mine = np.array([cols[c][pos[s]] for s in use])
            theirs = np.array([ref[(s, c)] for s in use])
            tot += len(mine)
            cell += int((np.abs(mine - theirs) > 1e-9).sum())
            r1 = np.argsort(np.argsort(mine)).astype(float)
            r2 = np.argsort(np.argsort(theirs)).astype(float)
            if r1.std() > 0 and r2.std() > 0:
                rhos.append(float(np.corrcoef(r1, r2)[0, 1]))
        out[a] = {"cells_changed": cell, "cells": tot,
                  "changed_ratio": cell / max(tot, 1),
                  "mean_spearman_vs_ref": float(np.mean(rhos)) if rhos else None}
    return {"ref_alpha": alpha_ref, "per_alpha": out}


# ------------------------------------------------------------------ 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="α 的 bootstrap 置信区间 + 按 test k 分布重加权")
    ap.add_argument("--valid-npz", required=True)
    ap.add_argument("--valid-suffix", default="__img")
    ap.add_argument("--per-class-json", required=True)
    ap.add_argument("--labels-csv", required=True)
    ap.add_argument("--test-npz", default=None, help="给方案 C 用（test 侧改动量）")
    ap.add_argument("--base-csv", default=None, help="线上那一件（α 参考值来自它）")
    ap.add_argument("--test-k-json", default=None,
                    help="可选：{study_id: k} 覆盖，缺省用 --base-csv 里的 subject 分组")
    ap.add_argument("--grid", default=DEFAULT_GRID)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--cap", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=20261103)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    rid, ids, sidx = load_img_npz(Path(args.valid_npz), args.valid_suffix)
    n_study = len(ids)
    per_class = per_class_members(Path(args.per_class_json))
    lab = load_labels(Path(args.labels_csv))
    subj_of = load_subject_map(Path(args.labels_csv))
    miss = [s for s in ids if s not in lab]
    if miss:
        die(f"valid 有 {len(miss)} 个 study 没标签")
    Y = np.stack([lab[s] for s in ids])
    cols = study_columns(rid, per_class, sidx, n_study)

    # 每个 subject 的 study 数
    k_of: dict[str, int] = {}
    idx_of: dict[str, list[int]] = {}
    for i, s in enumerate(ids):
        sub = subj_of.get(s)
        if sub is None:
            continue
        k_of[sub] = k_of.get(sub, 0) + 1
        idx_of.setdefault(sub, []).append(i)
    subs = sorted(idx_of)
    ks = np.array([k_of[s] for s in subs], dtype=np.int64)
    if len(subs) < 10:
        die(f"valid 只有 {len(subs)} 个患者，bootstrap 无意义")

    grid = [float(x) for x in args.grid.split(",") if x.strip()]
    grid = sorted(set(grid), reverse=True)
    print("=" * 78)
    print(f"valid {n_study} study / {len(subs)} 患者 / {len(sidx)} 图")
    print(f"患者 study 数：均值 {ks.mean():.2f} 中位 {np.median(ks):.0f} 最大 {ks.max()}")
    print(f"α 网格 {len(grid)} 档  bootstrap {args.boot} 次  权重截顶 {args.cap}")
    print("=" * 78)

    # 平滑列只算一次（组均值来自完整患者组，重采样只改评估样本）
    print("")
    print("预计算各 α 的平滑列 …")
    sm = {a: smooth_cols(cols, ids, subj_of, a) for a in grid}
    base_rows = np.arange(n_study)
    full = {a: macro_auc_cols(sm[a], Y) for a in grid}
    ref_a = max(full, key=lambda a: full[a])
    print(f"  全量（不重采样）最优 α = {ref_a}  macro = {full[ref_a]:.6f}")

    rng = np.random.RandomState(args.seed)

    def run_scheme(tag: str, probs: np.ndarray | None):
        """probs=None ⇒ 等概率（方案 A）；否则按 probs（方案 B）。"""
        aucs = {a: np.zeros(args.boot) for a in grid}
        for b in range(args.boot):
            draw = rng.choice(len(subs), size=len(subs), replace=True,
                              p=probs if probs is not None else None)
            rows = np.concatenate([idx_of[subs[j]] for j in draw])
            for a in grid:
                aucs[a][b] = macro_auc_cols(sm[a], Y, rows)
        rows_out = []
        for a in grid:
            v = aucs[a]
            rows_out.append({"alpha": a, "mean": float(v.mean()),
                             "p05": float(np.percentile(v, 5)),
                             "p95": float(np.percentile(v, 95)),
                             "delta_vs_ref": float(v.mean() - aucs[ref_a].mean())})
        best = max(rows_out, key=lambda r: r["mean"])
        print("")
        print(f"[{tag}]  {args.boot} 次 patient-cluster bootstrap")
        print(f"  {'α':>6}{'mean AUC':>11}{'p05':>10}{'p95':>10}{'Δ vs α*':>11}")
        for r in rows_out:
            mark = "  ←" if r["alpha"] == best["alpha"] else ""
            print(f"  {r['alpha']:>6.3f}{r['mean']:>11.6f}{r['p05']:>10.6f}"
                  f"{r['p95']:>10.6f}{r['delta_vs_ref']:>+11.6f}{mark}")
        # 与 0.80 的配对差（同一批抽样内比较，方差更小）
        if 0.8 in aucs and best["alpha"] != 0.8:
            d = aucs[best["alpha"]] - aucs[0.8]
            print(f"  配对差 {best['alpha']:.3f} − 0.800 = {d.mean():+.6f}"
                  f"  [p05 {np.percentile(d, 5):+.6f}, p95 {np.percentile(d, 95):+.6f}]"
                  f"  正的比例 {float((d > 0).mean()):.3f}")
        return {"tag": tag, "rows": rows_out, "best": best["alpha"],
                "ref_full_alpha": ref_a, "boot": args.boot}

    sch_a = run_scheme("A 普通 bootstrap（valid 原分布）", None)

    # ---------------- 方案 B：按 test 的 k 分布重加权 ----------------
    sch_b = None
    test_ks = None
    if args.base_csv:
        subj_base = load_subject_map(Path(args.base_csv))
        cnt: dict[str, int] = {}
        for s in subj_base.values():
            cnt[s] = cnt.get(s, 0) + 1
        test_ks = np.array(list(cnt.values()), dtype=np.int64)
        print("")
        print(f"test（按底座分组）：{len(test_ks)} 患者 / {test_ks.sum()} study"
              f" = {test_ks.mean():.2f} study/患者，最大 {test_ks.max()}")
        w, winfo = reweight_probs(ks, test_ks, cap=args.cap)
        print(f"  分箱 test/valid 比例 {winfo['ratio']}（截顶 {args.cap}）")
        sch_b = run_scheme("B 按 test 的 k 分布重加权", w)
        sch_b["weight_info"] = winfo

    # ---------------- 方案 C：test 侧改动量 ----------------
    sch_c = None
    if args.test_npz and args.base_csv:
        rid_t, ids_t, sidx_t = load_img_npz(Path(args.test_npz), args.valid_suffix)
        cols_t = study_columns(rid_t, per_class, sidx_t, len(ids_t))
        subj_t = load_subject_map(Path(args.base_csv))
        by_alpha = {}
        for a in grid:
            by_alpha[a] = smooth_cols(cols_t, ids_t, subj_t, a)
        print("")
        print("[C] test 侧改动量（相对线上那一件）")
        ref = 0.8 if 0.8 in by_alpha else min(grid, key=lambda a: abs(a - 0.8))
        sc = test_shift(Path(args.base_csv), by_alpha, ids_t, ref)
        print(f"  {'α':>6}{'改动格子':>10}{'占比':>9}{'平均 Spearman':>15}")
        for a in grid:
            r = sc["per_alpha"][a]
            print(f"  {a:>6.3f}{r['cells_changed']:>10}{r['changed_ratio']*100:>8.2f}%"
                  f"{(r['mean_spearman_vs_ref'] or 0):>15.6f}")
        sch_c = sc

    # ---------------- 判据 ----------------
    print("")
    print("=" * 78)
    print("判据")
    if sch_b is not None:
        a_b = float(sch_b["best"])
        print(f"  方案 B（最像 test 的那个集合）最优 α = {a_b}")
        if a_b < 0.8:
            print(f"  → 支持「比 0.80 更低」，下一步交 α={max(a_b, 0.5):.2f} 那一档需人工确认")
        elif a_b == 0.8:
            print("  → 与 0.80 打平：**不要动**，0.80 已经是对的选择")
        else:
            print(f"  → 反而更高（{a_b}）：说明我「k 越大 α 越小」的推理在数据上不成立，"
                  "0.80 保持")
    else:
        print("  没给 --base-csv，方案 B 跳过 ⇒ 无法判断 test 侧该用哪个 α")

    rep = {"valid_studies": n_study, "valid_patients": len(subs),
           "valid_k_mean": float(ks.mean()), "grid": grid,
           "full_best_alpha": ref_a,
           "full_macro": {str(a): full[a] for a in grid},
           "scheme_a": sch_a, "scheme_b": sch_b, "scheme_c": sch_c,
           "test_k_mean": None if test_ks is None else float(test_ks.mean()),
           "test_patients": None if test_ks is None else int(len(test_ks)),
           "cap": args.cap, "boot": args.boot, "seed": args.seed}
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  报告 {p}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:                                       # noqa: BLE001
        traceback.print_exc()
        print(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(4)
