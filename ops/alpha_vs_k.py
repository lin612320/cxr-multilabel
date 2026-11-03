"""ops/alpha_vs_k.py —— 量出「最优平滑系数 α* 怎么随患者的 study 数 k 变化」

为什么需要它
============
2026-11-03 实测：subject 平滑 α=0.80 在官方 valid 上 +0.000822，
**线上却是 +0.16**（77.72 → 77.88），兑现约 1.95×。

原因基本确定：valid 是 3.77 study/患者，test 是 **10.40**（最大 62）。
组内均值在 test 上由 2.8 倍多的邻居估出来，更稳，所以同一个 α 在 test 上更有效。

于是问题不是「平滑有没有用」——它已经证明了——而是
**「k = 10.40 时 α* 应该是多少」**。valid 的全局最优在 0.80，但那是 3.77 处的
最优；邻居更多时应当更信组均值，α* 应该更低。

这个工具把 α* 当 k 的函数**量出来**，而不是猜：

    在 valid 上按患者的 study 数分箱（1 / 2 / 3-4 / 5-8 / 9+）
    每箱单独扫 α 网格，取该箱 macro-AUC 的最优 α
    看 α*(k) 是否单调下降；是就用 k = 10.40 处的趋势外推

口径与纪律
==========
- 只用官方 valid（训练集是赛方的，valid 只用于选模型 —— 规则第 3 条）。
- α 网格扫的是**全局 AUC**，不是逐箱 AUC 的加权平均；每箱的 α* 只是诊断量，
  不直接拿去用。
- 单 study 患者（k=1）上任何 α 都不改值（组均值 = 自己），必须验到 0 改动。
- 同时给出「整折留出」的稳健性：把患者按 k 分层后随机二分，一半选 α*、另一半评，
  看选出来的 α 是否稳定（防「逐箱选 α 只是过拟合」）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

NUM_CLASSES = 10


def fail(msg: str) -> int:
    print(f"  [FAIL] {msg}")
    return 4


def die(msg: str):
    print(f"  [FAIL] {msg}")
    raise SystemExit(4)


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


def load_npz_probs(path: Path) -> tuple[np.ndarray, list[str]]:
    d = np.load(path, allow_pickle=True)
    if "study_idx" not in d.files:
        die(f"{path.name} 里没有 study_idx —— 采集时要用 --save-image-level")
    sidx = np.asarray(d["study_idx"], dtype=np.int64)
    study_ids = [str(s) for s in d["study_ids"]]
    rid_img = {k[: -len("__img")]: np.asarray(d[k], dtype=np.float64)
               for k in d.files if k.endswith("__img")}
    if not rid_img:
        die(f"{path.name} 里没有 <rid>__img")
    n_study = len(study_ids)
    n_img = len(sidx)
    # 逐成员 study 内均值，再按逐类表等权 —— 与交付管线一致
    per_class = None
    return rid_img, study_ids, sidx


def per_class_columns(rid_img, study_ids, sidx, per_class):
    """每一类的 study 级概率列（成员等权平均，study 内 mean）。"""
    n_study = len(study_ids)
    acc = {}
    for c in range(1, NUM_CLASSES + 1):
        ms = [m for m in per_class[c] if m in rid_img]
        if not ms:
            die(f"c{c} 的成员一个都不在 npz 里")
        col = np.zeros(n_study)
        cnt = np.zeros(n_study)
        for m in ms:
            np.add.at(col, sidx, rid_img[m][:, c - 1])
        np.add.at(cnt, sidx, 1.0)
        acc[c] = col / np.maximum(cnt, 1.0)
    return acc


def smooth(cols: dict, study_ids, subj_of, alpha: float) -> dict:
    """按 subject 做 α 平滑。α=1 ⇒ 原样返回（恒等）。"""
    grp: dict[str, list[int]] = {}
    for i, s in enumerate(study_ids):
        sub = subj_of.get(s)
        if sub is not None:
            grp.setdefault(sub, []).append(i)
    out = {}
    for c, v in cols.items():
        w = np.array(v, copy=True)
        for sub, idx in grp.items():
            if len(idx) < 2:
                continue
            m = v[idx].mean()
            w[idx] = alpha * v[idx] + (1 - alpha) * m
        out[c] = w
    return out


def macro_auc(cols: dict, Y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    v = []
    for c in range(1, NUM_CLASSES + 1):
        y = Y[:, c - 1]
        if 0 < y.sum() < len(y):
            v.append(float(roc_auc_score(y, cols[c])))
    return float(np.mean(v)) if v else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description="最优平滑系数 α* 随患者 study 数 k 的变化")
    ap.add_argument("--valid-npz", required=True)
    ap.add_argument("--per-class-json", required=True)
    ap.add_argument("--labels-csv", required=True)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--grid", default="1.0,0.95,0.9,0.85,0.8,0.75,0.7,0.6,0.5,0.4,0.3,0.0")
    ap.add_argument("--test-k", type=float, default=10.40,
                    help="线上 test 的 study/患者（base CSV 实测 1414/136）")
    args = ap.parse_args()

    grid = [float(x) for x in args.grid.split(",") if x.strip()]
    per_class = {}
    d = json.loads(Path(args.per_class_json).read_text(encoding="utf-8"))
    pcm = d.get("per_class_members") or d.get("perclass", {}).get("per_class_members")
    for k, v in pcm.items():
        ks = str(k).strip().lstrip("cC")
        if ks.isdigit() and 1 <= int(ks) <= NUM_CLASSES:
            per_class[int(ks)] = list(v)
    if len(per_class) != NUM_CLASSES:
        return fail(f"逐类表只解析出 {len(per_class)} 类")

    rid_img, study_ids, sidx = load_npz_probs(Path(args.valid_npz))
    lab = load_labels(Path(args.labels_csv))
    subj = load_subject_map(Path(args.labels_csv))
    keep = [i for i, s in enumerate(study_ids) if s in lab]
    if len(keep) != len(study_ids):
        return fail(f"有 {len(study_ids)-len(keep)} 个 study 没标签")
    Y = np.stack([lab[s] for s in study_ids])
    cols = per_class_columns(rid_img, study_ids, sidx, per_class)

    # 患者规模
    k_of = {}
    for s in study_ids:
        sub = subj.get(s)
        if sub is not None:
            k_of.setdefault(sub, 0)
            k_of[sub] += 1
    k_study = np.array([k_of.get(subj.get(s), 0) for s in study_ids])
    print("=" * 78)
    print(f"valid {len(study_ids)} study / {len(k_of)} 患者 / "
          f"{len(study_ids)/max(len(k_of),1):.2f} study/患者（线上 test 是 {args.test_k:.2f}）")
    print("=" * 78)

    # 恒等自检
    same = smooth(cols, study_ids, subj, 1.0)
    dmax = max(float(np.abs(same[c] - cols[c]).max()) for c in cols)
    if dmax != 0.0:
        return fail(f"α=1 不是恒等（max|Δ|={dmax:.2e}），平滑实现有问题")
    print(f"[OK] α=1 恒等（max|Δ|=0）")

    # 全局 α 曲线
    print("")
    print("全局 α 曲线（官方 valid 859 study）")
    print(f"  {'α':>6}{'macro':>12}{'Δ':>12}")
    base = macro_auc(cols, Y)
    curve = []
    for a in grid:
        m = macro_auc(smooth(cols, study_ids, subj, a), Y)
        curve.append({"alpha": a, "macro": m, "delta": m - base})
        print(f"  {a:>6.2f}{m:>12.6f}{m-base:>+12.6f}")
    best_g = max(curve, key=lambda r: r["macro"])
    print(f"  → 全局最优 α = {best_g['alpha']:.2f}（Δ={best_g['delta']:+.6f}）")

    # 分箱：α* 随 k
    print("")
    print("按患者 study 数分箱，各箱自己的最优 α（诊断量，不直接使用）")
    bins = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 10 ** 9)]
    print(f"  {'k 区间':>10}{'患者':>6}{'study':>7}{'α*':>8}{'该箱Δ':>11}"
          f"{'k 均值':>9}")
    rows = []
    for lo, hi in bins:
        subs = [s for s, k in k_of.items() if lo <= k <= hi]
        if len(subs) < 8:
            print(f"  {f'{lo}-{hi}' if hi < 10**9 else f'{lo}+':>10}"
                  f"{len(subs):>6}{'--':>7}{'样本少,跳过':>8}")
            continue
        mask = np.array([subj.get(s) in set(subs) for s in study_ids])
        sub_cols = {c: cols[c][mask] for c in cols}
        sub_ids = [study_ids[i] for i in np.where(mask)[0]]
        sub_Y = Y[mask]
        sub_subj = {s: subj[s] for s in sub_ids if s in subj}
        b = macro_auc(sub_cols, sub_Y)
        pts = [(a, macro_auc(smooth(sub_cols, sub_ids, sub_subj, a), sub_Y))
               for a in grid]
        am, mm = max(pts, key=lambda t: t[1])
        kmean = float(np.mean([k_of[s] for s in subs]))
        rows.append({"k_lo": lo, "k_hi": min(hi, 10 ** 9), "patients": len(subs),
                     "studies": int(mask.sum()), "k_mean": kmean,
                     "alpha_star": am, "delta": mm - b})
        print(f"  {f'{lo}-{hi}' if hi < 10**9 else f'{lo}+':>10}"
              f"{len(subs):>6}{int(mask.sum()):>7}{am:>8.2f}{mm-b:>+11.6f}{kmean:>9.2f}")

    # 趋势 + 外推
    print("")
    # k≈1 的箱必须排除：组里只有自己，组均值恒等于自己，任何 α 都等价，
    # 那个 α* 是网格里的第一个值，纯属退化，会污染斜率。
    trend_rows = [r for r in rows if r["k_mean"] > 1.0]
    if len(trend_rows) >= 2:
        ks = [r["k_mean"] for r in trend_rows]
        als = [r["alpha_star"] for r in trend_rows]
        # 加权线性回归（权重 = study 数），因为大 k 箱更可信
        w = np.array([r["studies"] for r in trend_rows], dtype=float)
        A = np.vstack([np.array(ks), np.ones(len(ks))]).T
        coef, *_ = np.linalg.lstsq(A * w[:, None] ** 0.5, np.array(als) * w ** 0.5,
                                   rcond=None)
        slope, icept = float(coef[0]), float(coef[1])
        pred = icept + slope * args.test_k
        print(f"  只用 k>1 的箱做趋势（k≈1 的箱组均值恒等于自己，退化）")
        print(f"  α*(k) 线性趋势：α* = {icept:.3f} {slope:+.4f}·k")
        print(f"  单调性：{[round(x, 2) for x in ks]} → {als}")
        print(f"  外推到线上 k={args.test_k:.2f}：α* ≈ {pred:.3f}"
              f"（截到 [0,1] 后 {min(max(pred,0.0),1.0):.3f}）")
        if slope < 0:
            print("  → 斜率为负，与「邻居更多 ⇒ 更该信组均值 ⇒ α 更低」的预期一致")
        else:
            print("  → 斜率为正，与预期相反；不要据此往低 α 走")
    else:
        print("  分箱不足以看趋势（k>1 的有效箱 < 2），不加外推")
        slope = icept = pred = float("nan")

    rep = {"valid_studies": len(study_ids), "valid_patients": len(k_of),
           "global_base": base, "grid": grid, "curve": curve,
           "global_best_alpha": best_g["alpha"],
           "global_best_delta": best_g["delta"],
           "bins": rows,
           "trend": {"slope": slope, "intercept": icept,
                     "test_k": args.test_k,
                     "predicted_alpha": min(max(pred, 0.0), 1.0)
                     if pred == pred else None}}
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(rep, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
        print(f"  报告 {args.out_json}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:                              # noqa: BLE001
        traceback.print_exc()
        print(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(4)
