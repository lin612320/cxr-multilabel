"""ops/label_graph.py —— 标签耦合后处理（Label-Graph Refinement，零泄漏版）

来源
====
arXiv 2511.07801《Learning Sparse Label Couplings for Multilabel Chest X-Ray Diagnosis》
（SE-ResNeXt101 + MIS 分层 + ASL，提出一个极轻的输出端模块）：

    z' = z + α · σ(z) · A ,    A ∈ R^{L×L},  diag(A)=0,  α=0.3,  L1 正则

直觉：某些征象天然共现（心影增大↔肺水肿、实变↔肺炎），而标准多标签把标签当
条件独立。A 就是「别的标签的预测该怎么修正我这个标签」的一张稀疏耦合表。
论文报告它在各折上都稳定提 macro AUC，代价几乎为零。

为什么这条对我们特别合适
========================
1. **它只作用在输出端**，不需要重训、不需要换骨干、不需要新数据。
   我们有 10 个类的 study 级概率，直接就能算。
2. **A 可以从 train 的标签里估计**（18,513 个 study、11,055 个患者），
   在 valid 上评估时**完全不碰 valid 标签** ⇒ 评估是干净的，
   不会重犯 1124_e 那种 in-sample 污染。
3. **出件仍然只在底座 CSV 上做**（线上 77.90 那一件），不碰 npz，
   因此不会引入「采集 fp32 vs 线上 int8」的重造偏差。

两种估 A 的方式
==============
**(a) cooc（零参数，推荐先做）**
    共现提升度：  A_ij = log( (P(i=1, j=1) + ε) / (P(i=1)·P(j=1) + ε) )
    只用到 train 标签的边际与联合频率，一个可调的东西都没有（连 α 都是网格扫）。
    对角强制为 0。

**(b) fit（在 train 上梯度学，可选）**
    用 train 的 study 级概率与标签，最小化 BCE(z + α σ(z) A)，
    A 零初始化 + L1（λ=1e-3）—— 与论文一致。参数只有 90 个（10×9）。
    即便学，也只在 train 上学，valid/test 都不参与。

纪律
====
- 对角永远为 0（自己修自己等于缩放，会把 AUC 搅乱）。
- α=0 必须逐位恒等（这是最容易写错的一条，测试里钉死）。
- 增益按「按最差 seed」判：三个折叠划分都要为正，且要超过现基线。
- 出件走 CRLF、行数、逐类完整性、并与底座量化 max|Δ| / mean|Δ| / 逐类 Spearman。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np

NUM_CLASSES = 10
HEADER = ["Subject_id", "Study_id", "Predict_class", "Probability"]
EPS = 1e-9


def die(msg: str):
    print(f"  [FAIL] {msg}")
    raise SystemExit(4)


# ------------------------------------------------------------------ 数据
def load_label_matrix(path: Path, ids: list[str] | None = None):
    """CSV → (study 顺序, Y, study→subject)。只认有标签的行。"""
    lab, subj, order = {}, {}, []
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip().lower() for h in next(rd)]
        i_s, i_st, i_c = (head.index("subject_id"), head.index("study_id"),
                          head.index("predict_class"))
        for r in rd:
            if len(r) <= max(i_s, i_st, i_c):
                continue
            s = r[i_st].strip()
            if not s:
                continue
            if s not in lab:
                lab[s] = np.zeros(NUM_CLASSES, dtype=np.float64)
                subj[s] = r[i_s].strip()
                order.append(s)
            raw = r[i_c].strip()
            if raw and raw.lower() not in ("nan", "none", "null"):
                for p in raw.split(";"):
                    p = p.strip()
                    if p.isdigit() and 1 <= int(p) <= NUM_CLASSES:
                        lab[s][int(p) - 1] = 1.0
    if ids is not None:
        miss = [s for s in ids if s not in lab]
        if miss:
            die(f"{path.name} 缺 {len(miss)} 个 study 的标签")
        order = list(ids)
    Y = np.stack([lab[s] for s in order])
    return order, Y, {s: subj[s] for s in order}


def load_sub_csv(path: Path):
    """底座提交表 → (study 顺序, study→subject, (n,10) 概率矩阵, 换行符)。"""
    subj, order, M = {}, [], None
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip() for h in next(rd)]
        if head != HEADER:
            die(f"底座表头不对：{head}")
        for r in rd:
            if len(r) < 4:
                continue
            s = r[1].strip()
            if s not in subj:
                subj[s] = r[0].strip()
                order.append(s)
            rows.append((s, int(r[2]), float(r[3])))
    M = np.zeros((len(order), NUM_CLASSES))
    pos = {s: i for i, s in enumerate(order)}
    for s, c, p in rows:
        M[pos[s], c - 1] = p
    raw = path.read_bytes()
    eol = "\r\n" if b"\r\n" in raw[:8192] else "\n"
    return order, subj, M, eol


def load_prob_npz(path: Path, per_class_json: Path, suffix="__img"):
    """npz 图级概率 → study 级矩阵（部署口径：先各成员 study 内均值，再成员等权）。"""
    d = np.load(path, allow_pickle=True)
    sidx = np.asarray(d["study_idx"], dtype=np.int64)
    ids = [str(s) for s in d["study_ids"]]
    rid = {k[: -len(suffix)]: np.asarray(d[k], dtype=np.float64)
           for k in d.files if k.endswith(suffix)}
    if not rid:
        die(f"{path.name} 里没有 <rid>{suffix}")
    pcm = json.loads(per_class_json.read_text(encoding="utf-8"))
    pc = pcm.get("per_class_members") or pcm["perclass"]["per_class_members"]
    per_class = {}
    for k, v in pc.items():
        ks = str(k).strip().lstrip("cC")
        if ks.isdigit() and 1 <= int(ks) <= NUM_CLASSES:
            per_class[int(ks)] = list(v)
    cnt = np.bincount(sidx, minlength=len(ids)).astype(np.float64)
    M = np.zeros((len(ids), NUM_CLASSES))
    for c in range(1, NUM_CLASSES + 1):
        ms = [m for m in per_class[c] if m in rid]
        acc = np.zeros(len(ids))
        for m in ms:
            num = np.zeros(len(ids))
            np.add.at(num, sidx, rid[m][:, c - 1])
            acc += num / np.maximum(cnt, 1.0)
        M[:, c - 1] = acc / max(len(ms), 1)
    return M, ids


# ------------------------------------------------------------------ A
def coupling_from_labels(Y: np.ndarray, clip: float = 0.0) -> np.ndarray:
    """共现提升度：A_ij = log( P(i,j) / (P(i)P(j)) )，对角置 0。

    ⚠️ J_ij = 0（两类从不共现）时 log 会爆到 −18 这种天文数字，α 稍大就把分数
    砸烂（b1124m 实测 0.815 → 0.773）。`clip > 0` 时把 A 限在 [−clip, clip]：
    方向保留（负仍是负、正仍是正），幅度不再主导 α。**这应该是默认行为。**
    """
    P = Y.mean(axis=0)
    J = Y.T @ Y / len(Y)
    A = np.log((J + EPS) / (np.outer(P, P) + EPS))
    np.fill_diagonal(A, 0.0)
    if clip > 0:
        A = np.clip(A, -clip, clip)
    return A


def exclusive_refine(P: np.ndarray, idx: int, beta: float) -> np.ndarray:
    """互斥类专项：把「其余类的证据」从第 idx 类的 logit 里扣掉。

    z_idx' = z_idx − β · logsumexp(z_others)

    适用条件（我们从 train 标签反推得到的事实）：第 idx 类与其余各类**从不共现**，
    即它是「无异常」这一格。这时它与其他类的关系是**竞争**而不是共现，
    用正耦合去修它是错的（b1124m 就是这么砸的）。
    """
    if beta == 0.0:
        return P.copy()
    p = np.clip(P, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    others = [j for j in range(NUM_CLASSES) if j != idx]
    zo = z[:, others]
    mx = zo.max(axis=1, keepdims=True)
    lse = (mx + np.log(np.exp(zo - mx).sum(axis=1, keepdims=True))).ravel()
    z2 = z.copy()
    z2[:, idx] = z[:, idx] - beta * lse
    return 1.0 / (1.0 + np.exp(-z2))


def refine(P: np.ndarray, A: np.ndarray, alpha: float) -> np.ndarray:
    """z' = z + α·σ(z)·A，再 sigmoid。α=0 必须逐位恒等。"""
    if alpha == 0.0 or not np.any(A):
        return P.copy()
    p = np.clip(P, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    z2 = z + alpha * (p @ A)
    return 1.0 / (1.0 + np.exp(-z2))


def fit_A(M: np.ndarray, Y: np.ndarray, alpha: float, l1: float, steps: int,
          lr: float, seed: int = 0) -> np.ndarray:
    """在 train 上最小化 BCE(refine(M,A))，A 零初始化 + L1。只用来对照 cooc。"""
    rng = np.random.RandomState(seed)
    A = np.zeros((NUM_CLASSES, NUM_CLASSES))
    p0 = np.clip(M, 1e-6, 1 - 1e-6)
    z0 = np.log(p0 / (1 - p0))
    n = len(Y)
    for _ in range(steps):
        p = np.clip(1.0 / (1.0 + np.exp(-(z0 + alpha * (p0 @ A)))), 1e-6, 1 - 1e-6)
        # dL/dz' = (p - y)/n ；dL/dA = α · p0ᵀ (p - y)/n
        g = alpha * (p0.T @ (p - Y)) / n + l1 * np.sign(A)
        A -= lr * g
        np.fill_diagonal(A, 0.0)
    return A


# ------------------------------------------------------------------ 评估
def macro_auc(M: np.ndarray, Y: np.ndarray, rows=None) -> float:
    from sklearn.metrics import roc_auc_score
    if rows is not None:
        M, Y = M[rows], Y[rows]
    v = []
    for c in range(NUM_CLASSES):
        y = Y[:, c]
        if 0 < y.sum() < len(y):
            v.append(float(roc_auc_score(y, M[:, c])))
    return float(np.mean(v)) if v else float("nan")


def patient_folds(ids, subj_of, n_fold: int, seed: int = 0):
    subs = sorted({subj_of.get(s) for s in ids if subj_of.get(s)})
    rng = np.random.RandomState(seed)
    rng.shuffle(subs)
    fold_of = {s: i % n_fold for i, s in enumerate(subs)}
    out = [[] for _ in range(n_fold)]
    for i, s in enumerate(ids):
        sub = subj_of.get(s)
        if sub:
            out[fold_of[sub]].append(i)
    return [np.array(x) for x in out if x]


def write_like_base(out: Path, M: np.ndarray, order, subj, eol) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator=eol)
        w.writerow(HEADER)
        for i, s in enumerate(order):
            for c in range(1, NUM_CLASSES + 1):
                w.writerow([subj[s], s, c, f"{float(np.clip(M[i, c - 1], 0, 1)):.6f}"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="标签耦合后处理（零泄漏）")
    ap.add_argument("--train-labels", required=True)
    ap.add_argument("--valid-labels", required=True)
    ap.add_argument("--valid-npz", required=True)
    ap.add_argument("--per-class-json", required=True)
    ap.add_argument("--base-csv", required=True, help="线上那一件（77.90），出件在它的列上做")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--alpha-grid", default="0.0,0.1,0.2,0.3,0.4,0.5,0.7,1.0")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--fit-steps", type=int, default=0, help=">0 时额外学一个 A 作对照")
    ap.add_argument("--clip", type=float, default=2.0,
                    help="A 的幅度截断（0=不截断）。默认 2.0：J=0 时 log 会爆到 −18，"
                         "不截断的话 α 一上去就把分数砸烂")
    ap.add_argument("--exclusive-class", type=int, default=0,
                    help="与其余各类**从不共现**的那一类（c10=10）；0 表示关掉互斥专项")
    ap.add_argument("--exclusive-beta-grid", default="0.0,0.1,0.2,0.3,0.5,0.7,1.0")
    ap.add_argument("--min-gain", type=float, default=0.0003)
    ap.add_argument("--emit", default="none", choices=["none", "best"])
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # train：只用标签估 A（不看 valid）
    tr_ids, Ytr, _ = load_label_matrix(Path(args.train_labels))
    A_cooc = coupling_from_labels(Ytr, clip=args.clip)
    A_raw = coupling_from_labels(Ytr, clip=0.0)
    n_never = int((np.abs(A_raw[~np.eye(NUM_CLASSES, dtype=bool)]) > 10).sum())
    print(f"共现矩阵：{n_never} 个格子的 J=0（两类从不共现）"
          f"；A 已按 --clip {args.clip} 截断"
          f"（未截断时最负 {A_raw.min():.2f}）")
    print("=" * 78)
    print(f"train {len(tr_ids)} study（只用来估 A）")
    print("共现提升度 A（对角为 0，只打印 |A|>0.15 的强耦合）：")
    strong = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and abs(A_cooc[i, j]) > 0.15:
                strong.append((abs(A_cooc[i, j]), i + 1, j + 1, A_cooc[i, j]))
    strong.sort(reverse=True)
    for _, ci, cj, v in strong[:15]:
        print(f"    c{ci:<2} ← c{cj:<2}  {v:+.3f}")
    if not strong:
        print("    （没有超过 0.15 的耦合 —— 标签近乎独立，这条轴大概率没用）")

    M, ids = load_prob_npz(Path(args.valid_npz), Path(args.per_class_json))
    v_ids, Yva, v_subj = load_label_matrix(Path(args.valid_labels), ids)
    if v_ids != ids:
        die("valid 标签顺序与 npz 不一致")
    alphas = [float(x) for x in args.alpha_grid.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    As = {"cooc": A_cooc}
    if args.fit_steps > 0:
        Mtrain, trn_ids = load_prob_npz(Path(args.valid_npz).parent / "train7_img.npz",
                                        Path(args.per_class_json)) \
            if (Path(args.valid_npz).parent / "train7_img.npz").exists() else (None, None)
        if Mtrain is not None:
            try:
                _, Ytr2, _ = load_label_matrix(Path(args.train_labels), trn_ids)
                As["fit"] = fit_A(Mtrain, Ytr2, alpha=0.3, l1=1e-3,
                                  steps=args.fit_steps, lr=0.05)
                print("  额外学了一个 A（fit），用来对照 cooc")
            except SystemExit:
                print("  [SKIP] train npz 与标签对不齐，跳过 fit")
        else:
            print("  [SKIP] 没有 train7_img.npz，跳过 fit")

    print("")
    print(f"valid {len(ids)} study")
    print(f"  {'A':>6}{'α':>6}" + "".join(f"{'seed' + str(s):>12}" for s in seeds)
          + f"{'均值':>12}{'最差':>12}")
    results = {}
    base_per_seed = {}
    for sd in seeds:
        fl = patient_folds(ids, v_subj, args.folds, seed=sd)
        base_per_seed[sd] = float(np.mean([macro_auc(M, Yva, rows) for rows in fl]))
    for name, A in As.items():
        for a in alphas:
            per = []
            for sd in seeds:
                fl = patient_folds(ids, v_subj, args.folds, seed=sd)
                Ms = refine(M, A, a)
                per.append(float(np.mean([macro_auc(Ms, Yva, rows) for rows in fl])))
            results[f"{name}_{a:.2f}"] = {
                "per_seed": [round(x, 6) for x in per],
                "mean": float(np.mean(per)), "min": float(np.min(per))}
            print(f"  {name:>6}{a:>6.2f}" + "".join(f"{x:>12.6f}" for x in per)
                  + f"{np.mean(per):>12.6f}{np.min(per):>12.6f}")
    ref_mean = float(np.mean(list(base_per_seed.values())))
    ref_min = float(np.min(list(base_per_seed.values())))
    print(f"  {'不平滑':>6}{'—':>6}" + "".join(f"{base_per_seed[s]:>12.6f}" for s in seeds)
          + f"{ref_mean:>12.6f}{ref_min:>12.6f}")

    # ---------- 互斥类专项 ----------
    ex = None
    idx = args.exclusive_class - 1
    if 0 <= idx < NUM_CLASSES:
        betas = [float(x) for x in args.exclusive_beta_grid.split(",") if x.strip()]
        print("")
        print(f"[互斥专项] c{args.exclusive_class} 与其余各类从不共现 ⇒ z_c{args.exclusive_class}"
              f" − β·logsumexp(z_others)")
        print(f"  {'β':>6}" + "".join(f"{'seed' + str(sd):>12}" for sd in seeds)
              + f"{'均值':>12}{'最差':>12}{'c' + str(args.exclusive_class) + ' 自身':>12}")
        ex_rows = {}
        for b in betas:
            per, per_c = [], []
            for sd in seeds:
                fl = patient_folds(ids, v_subj, args.folds, seed=sd)
                Ms = exclusive_refine(M, idx, b)
                per.append(float(np.mean([macro_auc(Ms, Yva, rows) for rows in fl])))
                # 这一列要的是**被修的那一类**自己的 AUC，不是整体 macro。
                # b1124n 把这里写成 macro_auc(Ms, Yva)，打印出来的「c10 自身」
                # 其实是整体 macro（β 扫一遍它纹丝不动就是证据）。
                from sklearn.metrics import roc_auc_score as _ras
                per_c.append(float(_ras(Yva[:, idx], Ms[:, idx])))
            ex_rows[b] = {"per_seed": [round(x, 6) for x in per],
                          "mean": float(np.mean(per)), "min": float(np.min(per)),
                          "auc_exclusive_class": float(np.mean(per_c))}
            print(f"  {b:>6.2f}" + "".join(f"{x:>12.6f}" for x in per)
                  + f"{np.mean(per):>12.6f}{np.min(per):>12.6f}"
                  f"{np.mean(per_c):>12.6f}")
        pos_ex = [b for b in betas if b > 0 and ex_rows[b]["min"] > ref_min]
        ex = {"class": args.exclusive_class, "rows": {f"{b:.2f}": ex_rows[b] for b in betas},
              "positive": pos_ex,
              "best": (max(pos_ex, key=lambda b: (ex_rows[b]["min"] - ref_min,
                                                  ex_rows[b]["mean"] - ref_mean))
                       if pos_ex else None)}
        print(f"  → 三个 seed 都为正的 β：{pos_ex or '无'}；采用 β={ex['best']}")

    # ---------- 判据 ----------
    pos = [k for k, v in results.items()
           if not k.endswith("_0.00") and v["min"] > ref_min]
    print("")
    print("=" * 78)
    print("判据：三个折叠 seed 的增益都要 > 0（看最差 seed），且不是 α=0 那一行")
    for k in pos:
        v = results[k]
        print(f"  {k}: 均值 {v['mean'] - ref_mean:+.6f}  最差 {v['min'] - ref_min:+.6f}")
    pick = max(pos, key=lambda k: (results[k]["min"] - ref_min, results[k]["mean"] - ref_mean)) \
        if pos else None
    if pick is None:
        print("  ❌ 没有配置在三个 seed 上都为正 —— 标签耦合这条轴**不出件**")
    else:
        gain_mean = results[pick]["mean"] - ref_mean
        gain_min = results[pick]["min"] - ref_min
        print(f"  ✅ 采用 {pick}：均值增益 {gain_mean:+.6f}，最差 {gain_min:+.6f}")
        if gain_mean < args.min_gain:
            print(f"  ⚠️ 但均值增益 {gain_mean:+.6f} 低于门槛 {args.min_gain}，不出件")
            pick = None

    # ---------- 出件 ----------
    cands = []
    # 互斥专项若也过判据，且增益高于耦合，就出它（它只改一类，风险更小）
    if ex is not None and ex["best"] is not None:
        b = ex["best"]
        g_mean = ex["rows"][f"{b:.2f}"]["mean"] - ref_mean
        g_min = ex["rows"][f"{b:.2f}"]["min"] - ref_min
        coupl_gain = 0.0 if pick is None else results[pick]["mean"] - ref_mean
        if args.emit == "best" and g_mean > coupl_gain and g_mean >= args.min_gain:
            order, subj, Mt, eol = load_sub_csv(Path(args.base_csv))
            Nt = exclusive_refine(Mt, idx, b)
            p = write_like_base(out_dir / f"exclusive_c{args.exclusive_class}_b{b:.2f}.csv",
                                Nt, order, subj, eol)
            raw = p.read_bytes()
            d = np.abs(Nt - Mt)
            info = {"csv": str(p), "bytes": len(raw),
                    "tag": f"exclusive_c{args.exclusive_class}_b{b:.2f}",
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "max_abs_vs_base": float(d.max()),
                    "mean_abs_vs_base": float(d.mean()),
                    "mean_spearman": None,
                    "gain_mean": g_mean, "gain_min": g_min}
            print(f"  ✅ {p.name}  {len(raw):,} B  sha={info['sha256'][:16]}"
                  f"  (只改 c{args.exclusive_class}，增益 {g_mean:+.6f}/{g_min:+.6f})")
            cands.append(info)
            pick = None if pick is None else pick      # 保留耦合结果，但候选以互斥为准
    if args.emit == "best" and pick is not None:
        name, a_s = pick.split("_")
        a = float(a_s)
        order, subj, Mt, eol = load_sub_csv(Path(args.base_csv))
        Nt = refine(Mt, As[name], a)
        p = write_like_base(out_dir / f"labelcouple_{name}_a{a:.2f}.csv",
                            Nt, order, subj, eol)
        raw = p.read_bytes()
        d = np.abs(Nt - Mt)
        sp = []
        for c in range(NUM_CLASSES):
            r1 = np.argsort(np.argsort(Mt[:, c])).astype(float)
            r2 = np.argsort(np.argsort(Nt[:, c])).astype(float)
            if r1.std() > 0 and r2.std() > 0:
                sp.append(float(np.corrcoef(r1, r2)[0, 1]))
        info = {"csv": str(p), "bytes": len(raw), "tag": pick,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "max_abs_vs_base": float(d.max()), "mean_abs_vs_base": float(d.mean()),
                "mean_spearman": float(np.mean(sp)) if sp else None,
                "gain_mean": results[pick]["mean"] - ref_mean,
                "gain_min": results[pick]["min"] - ref_min}
        print(f"  ✅ {p.name}  {len(raw):,} B  sha={info['sha256'][:16]}")
        print(f"     与底座 max|Δ|={info['max_abs_vs_base']:.3e} "
              f"mean|Δ|={info['mean_abs_vs_base']:.3e} 平均 Spearman={info['mean_spearman']}")
        cands.append(info)

    rep = {"train_studies": len(tr_ids), "valid_studies": len(ids),
           "A_cooc": np.round(A_cooc, 6).tolist(),
           "strong_couplings": [[ci, cj, round(float(v), 4)] for _, ci, cj, v in strong[:20]],
           "baseline_per_seed": {str(k): v for k, v in base_per_seed.items()},
           "baseline_mean": ref_mean, "results": results,
           "picked": pick, "exclusive": ex, "candidates": cands}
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
    except Exception as exc:                                        # noqa: BLE001
        traceback.print_exc()
        print(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(4)
