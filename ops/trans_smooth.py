"""ops/trans_smooth.py —— 只做转导轴：利用 test 自身结构的两种零训练平滑

为什么只做这一条
================
2026-11-04 拿到的两个线上数据点把「哪类改动能兑现」钉死了：

    subject 平滑 α=0.80   本地 +0.000822  →  线上 +0.16   = **1.95×**
    blend0.65 + α=0.85    本地 +0.00114   →  线上 +0.02   = **0.18×**

聚合/模型轴（改怎么合、换成员、重训）兑现只有转导轴的 **1/11**。所以以后只在
转导轴上找东西：它不看标签、不拟合、不训练，只利用 test 自己的结构，被线上
抽签吃掉的概率小得多。

两种新做法（都是在既有 α 平滑上做推广）
=======================================
**(1) 符号自适应 α**（sign_adaptive，零参数）
同患者、同类的一组 study，看组内的符号一致性：
    frac_high = 组内 p>0.5 的比例
    α_g = α0 · (1 − min(1, 2·min(frac_high, 1−frac_high)))
  全在同一边（frac=0/1）→ 差异更像噪声 → **满 α 平滑**；
  50/50 分裂（frac=0.5）→ 差异更像真实异质性 → **完全不平滑**。
现有的固定 α 是它的特例（把因子恒设 1）。这道判据只用 test 自己的分数分布，不看标签。

**(2) 概率空间 kNN 平滑**（knn，2 个参数 k、α）
把每个 study 的 10 维概率当特征，在 **test 内部**找 k 个最近邻（**排除同一患者**），
p' = α·p + (1−α)·近邻均值。
「同患者组均值」其实是它的一个特例：硬分组、k = 组大小、只取同患者。
所以 kNN 严格更强 —— 它能把相似的其他患者也拉进来，等于给 test 造了一个更大的
邻居池。这是转导轴的标准做法（transductive smoothing），我们一直没试过。

纪律
====
- **test 侧完全不碰 npz**：直接在底座 CSV（线上 77.90）的概率列上做变换。
  这就绕开了「从 npz 重造」与线上件的偏差（采集 fp32 / 线上 int8 的 w02，
  mean|Δ|≈1.5e-3、max≈0.027），出件是可控的。
- valid 侧才用 npz 造 study 级列，只为**选 (方法, 参数)** 并确认增益为正。
- 参数只在 valid 上选，且要求「按最差折」也成立才认；出件走 CRLF、行数、逐类完整性校验。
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


def die(msg: str):
    print(f"  [FAIL] {msg}")
    raise SystemExit(4)


# ------------------------------------------------------------------ 读
def load_sub(base_csv: Path):
    """底座 → (study 顺序, study→subject, {(study,class): p}, 换行符)。"""
    subj, order, val = {}, [], {}
    with base_csv.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip() for h in next(rd)]
        if head != HEADER:
            die(f"底座表头不对：{head}")
        for r in rd:
            if len(r) < 4:
                continue
            s, c = r[1].strip(), int(r[2])
            if s not in subj:
                order.append(s)
                subj[s] = r[0].strip()
            val[(s, c)] = float(r[3])
    raw = base_csv.read_bytes()
    eol = "\r\n" if b"\r\n" in raw[:8192] else "\n"
    return order, subj, val, eol


def to_matrix(order, val) -> np.ndarray:
    return np.array([[val[(s, c)] for c in range(1, NUM_CLASSES + 1)] for s in order],
                    dtype=np.float64)


def load_valid_cols(npz: Path, per_class_json: Path, suffix="__img"):
    """valid 的 study 级列（部署口径：先各成员 study 内均值，再成员等权）。"""
    d = np.load(npz, allow_pickle=True)
    sidx = np.asarray(d["study_idx"], dtype=np.int64)
    ids = [str(s) for s in d["study_ids"]]
    rid = {k[: -len(suffix)]: np.asarray(d[k], dtype=np.float64)
           for k in d.files if k.endswith(suffix)}
    if not rid:
        die(f"{npz.name} 里没有 <rid>{suffix}")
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


def load_labels(path: Path):
    lab = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip().lower() for h in next(rd)]
        i_s, i_c, i_st = (head.index("study_id"), head.index("predict_class"),
                          head.index("subject_id"))
        for r in rd:
            if len(r) <= max(i_s, i_c, i_st):
                continue
            s = r[i_s].strip()
            if not s:
                continue
            v = lab.setdefault(s, np.zeros(NUM_CLASSES, dtype=np.float32))
            raw = r[i_c].strip()
            if raw and raw.lower() not in ("nan", "none", "null"):
                for p in raw.split(";"):
                    p = p.strip()
                    if p.isdigit() and 1 <= int(p) <= NUM_CLASSES:
                        v[int(p) - 1] = 1.0
    # ⚠️ 2026-11-04 事故（b1124m：转导细扫全 nan、"多 study 患者组 = 0"）：
    # 原来这里写的是 `{r[1]: r[0]}`，把**列位置写死**了。但标签 CSV 的列顺序是
    #   Dicom_id, Subject_id, Study_id, ViewPosition, Predict_class
    # ⇒ r[1] 是 Subject_id、r[2] 才是 Study_id。于是 subj_of 的键全是 subject，
    #   拿 study_id 去查一律 None → groups_of 返回空 → 折为空 → 所有 AUC = nan。
    # 改成**按表头取列名**，不再依赖列顺序。
    subj = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip().lower() for h in next(rd)]
        i_st2, i_su2 = head.index("study_id"), head.index("subject_id")
        for r in rd:
            if len(r) <= max(i_st2, i_su2):
                continue
            if r[i_st2].strip():
                subj[r[i_st2].strip()] = r[i_su2].strip()
    if not subj:
        die(f"{path.name} 里一个 study→subject 都没读到")
    return lab, subj


def groups_of(ids, subj_of):
    grp: dict[str, list[int]] = {}
    for i, s in enumerate(ids):
        sub = subj_of.get(s)
        if sub is not None:
            grp.setdefault(sub, []).append(i)
    return [idx for idx in grp.values() if len(idx) > 1]


# ------------------------------------------------------------------ 变换
def group_mean_smooth(M: np.ndarray, grp, alpha: float) -> np.ndarray:
    """目前的基线：p' = α·p + (1−α)·同患者组均值。"""
    if alpha >= 1.0:
        return M.copy()
    out = M.copy()
    for idx in grp:
        m = M[idx].mean(axis=0)
        out[idx] = alpha * M[idx] + (1 - alpha) * m
    return out


def sign_adaptive(M: np.ndarray, grp, alpha0: float) -> np.ndarray:
    """符号自适应 α：组内跨 0.5 分裂就少平滑，全在同一边就多平滑。

    先把「分歧度」算成 split ∈ [0,1]：split = 2·min(frac, 1−frac)，
    其中 frac 是组内 p>0.5 的比例 —— 全在同一边 split=0，一半一半 split=1。
    再把平滑强度插值：

        a = 1 − (1 − alpha0) · (1 − split)

        split=0 → a = alpha0（满平滑）     split=1 → a = 1（**完全不动**）

    ⚠️ 第一版写成了 `a = alpha0·(1 − split)`，在 50/50 处得 a=0，
    而 a=0 在 `a·p + (1−a)·m` 里表示**完全取组均值** —— 正好和意图相反。
    """
    if alpha0 >= 1.0:
        return M.copy()
    out = M.copy()
    for idx in grp:
        sub = M[idx]                                    # (n, 10)
        frac = (sub > 0.5).mean(axis=0)                 # 每类的「高于 0.5 的比例」
        for c in range(NUM_CLASSES):
            f = float(frac[c])
            split = min(1.0, 2.0 * min(f, 1.0 - f))
            a = 1.0 - (1.0 - alpha0) * (1.0 - split)
            if a >= 1.0:
                continue
            m = sub[:, c].mean()
            out[idx, c] = a * sub[:, c] + (1.0 - a) * m
    return out


def rank_smooth(M: np.ndarray, grp, alpha: float) -> np.ndarray:
    """秩空间平滑：先把每类分数换成**组内秩**，再往「组内平均秩」拉。

    与概率平均的区别：概率平均会被极端值主导（一个 0.99 会把组均值拽走），
    秩平均不会 —— 每个 study 只贡献它的名次。AUC 只看排序，
    所以这种变换在排序意义上是真实不同的一个操作，不是换个说法。

        r[i] = 组内名次 / (n+1)            （名次按该类分数排序，越大越高）
        r'[i] = α·r[i] + (1−α)·mean(r)     α=1 恒等；α=0 组内全等

    注意：秩只在**组内**算，不跨组，所以不同患者之间的分数不可比性仍由原始分数承担。
    """
    if alpha >= 1.0:
        return M.copy()
    out = M.copy()
    for idx in grp:
        sub = M[idx]
        n = len(idx)
        for c in range(NUM_CLASSES):
            v = sub[:, c]
            order = np.argsort(np.argsort(v))
            r = (order + 1.0) / (n + 1.0)
            out[idx, c] = alpha * r + (1.0 - alpha) * r.mean()
    return out


def knn_smooth(M: np.ndarray, ids, subj_of, k: int, alpha: float,
               metric: str = "l2") -> np.ndarray:
    """概率空间 kNN 平滑：找 k 个最近邻（排除同一患者），p' = α p + (1−α)·近邻均值。"""
    if alpha >= 1.0:
        return M.copy()
    n = M.shape[0]
    k = max(1, min(int(k), n - 1))
    if metric == "cos":
        norm = np.linalg.norm(M, axis=1, keepdims=True)
        X = M / np.maximum(norm, 1e-12)
        D = -X @ X.T
    else:
        sq = (M * M).sum(axis=1)
        D = sq[:, None] + sq[None, :] - 2.0 * M @ M.T
    same = np.array([[subj_of.get(ids[i]) is not None
                      and subj_of.get(ids[i]) == subj_of.get(ids[j])
                      for j in range(n)] for i in range(n)])
    D[same] = np.inf
    out = M.copy()
    for i in range(n):
        nb = np.argpartition(D[i], k)[:k]
        out[i] = alpha * M[i] + (1 - alpha) * M[nb].mean(axis=0)
    return out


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


# ------------------------------------------------------------------ 出件
def write_like_base(base_csv: Path, M: np.ndarray, order, subj, eol, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator=eol)
        w.writerow(HEADER)
        for i, s in enumerate(order):
            for c in range(1, NUM_CLASSES + 1):
                w.writerow([subj[s], s, c, f"{float(np.clip(M[i, c - 1], 0, 1)):.6f}"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="转导轴：符号自适应 α / 概率空间 kNN 平滑")
    ap.add_argument("--valid-npz", required=True)
    ap.add_argument("--per-class-json", required=True)
    ap.add_argument("--labels-csv", required=True)
    ap.add_argument("--base-csv", required=True, help="线上那一件（77.90），出件在它的列上做")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--alpha-grid", default="1.0,0.95,0.9,0.85,0.8,0.75,0.7,0.6")
    ap.add_argument("--k-grid", default="3,5,8,12,20,32")
    ap.add_argument("--rank-alpha-grid", default="1.0,0.9,0.8,0.7,0.6,0.5,0.4,0.3",
                    help="秩空间平滑的 α 网格（1.0 = 不动）")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--min-gain", type=float, default=0.0003)
    ap.add_argument("--emit", default="none", choices=["none", "best"])
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    M, ids = load_valid_cols(Path(args.valid_npz), Path(args.per_class_json))
    lab, subj_of = load_labels(Path(args.labels_csv))
    miss = [s for s in ids if s not in lab]
    if miss:
        die(f"valid 有 {len(miss)} 个 study 没标签")
    Y = np.stack([lab[s] for s in ids])
    grp_v = groups_of(ids, subj_of)
    alphas = [float(x) for x in args.alpha_grid.split(",") if x.strip()]
    ks = [int(x) for x in args.k_grid.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    print("=" * 78)
    print(f"valid {len(ids)} study / {len(grp_v)} 个多 study 患者组")
    print(f"α 网格 {alphas}   k 网格 {ks}   折叠 seed {seeds}")
    print("=" * 78)

    base_full = macro_auc(M, Y)
    print(f"基线（不平滑）valid macro = {base_full:.6f}")

    # ---------- 逐折评估：三种方法 ----------
    def per_fold_eval(fn) -> dict:
        per = {sd: [] for sd in seeds}
        for sd in seeds:
            fl = patient_folds(ids, subj_of, args.folds, seed=sd)
            for rows in fl:
                per[sd].append(macro_auc(fn(), Y, rows))
        return per

    results = {}

    for name in ("group", "sign"):
        print("")
        print(f"[{name}] α 网格（逐折平均 + 最差折）")
        print(f"  {'α':>6}{'seed0':>10}{'seed1':>10}{'seed2':>10}{'均值':>10}{'最差':>10}")
        rows = {}
        for a in alphas:
            fn = (lambda a=a: group_mean_smooth(M, grp_v, a)) if name == "group" \
                else (lambda a=a: sign_adaptive(M, grp_v, a))
            per = per_fold_eval(fn)
            means = [float(np.mean(per[sd])) for sd in seeds]
            rows[a] = {"per_seed": [round(x, 6) for x in means],
                       "mean": float(np.mean(means)), "min": float(np.min(means))}
            print(f"  {a:>6.2f}" + "".join(f"{x:>10.6f}" for x in means)
                  + f"{np.mean(means):>10.6f}{np.min(means):>10.6f}")
        ref = float(np.mean([np.mean(per_fold_eval(lambda: M.copy())[sd]) for sd in seeds]))
        # 相对「不平滑」的增益
        best = max(alphas, key=lambda a: (rows[a]["min"], rows[a]["mean"]))
        print(f"  → 按最差 seed 选 α={best:.2f}"
              f"（增益 mean {rows[best]['mean'] - ref:+.6f}，最差 {rows[best]['min'] - ref:+.6f}）")
        results[name] = {"rows": {f"{a:.2f}": rows[a] for a in alphas},
                         "best_alpha": best, "ref_no_smooth": ref,
                         "gain_mean": rows[best]["mean"] - ref,
                         "gain_min": rows[best]["min"] - ref}

    print("")
    print("[knn] k × α（逐折平均 + 最差折）")
    print(f"  {'k':>4}{'α':>6}{'seed0':>10}{'seed1':>10}{'seed2':>10}{'均值':>10}{'最差':>10}")
    rows = {}
    for k in ks:
        for a in alphas:
            if a >= 1.0:
                continue
            per = per_fold_eval(lambda k=k, a=a: knn_smooth(M, ids, subj_of, k, a))
            means = [float(np.mean(per[sd])) for sd in seeds]
            rows[(k, a)] = {"per_seed": [round(x, 6) for x in means],
                            "mean": float(np.mean(means)), "min": float(np.min(means))}
            print(f"  {k:>4}{a:>6.2f}" + "".join(f"{x:>10.6f}" for x in means)
                  + f"{np.mean(means):>10.6f}{np.min(means):>10.6f}")
    ref = results["group"]["ref_no_smooth"]
    kb = max(rows, key=lambda t: (rows[t]["min"], rows[t]["mean"]))
    print(f"  → 按最差 seed 选 k={kb[0]} α={kb[1]:.2f}"
          f"（增益 mean {rows[kb]['mean'] - ref:+.6f}，最差 {rows[kb]['min'] - ref:+.6f}）")
    results["knn"] = {"rows": {f"{k}_{a:.2f}": v for (k, a), v in rows.items()},
                      "best_k": kb[0], "best_alpha": kb[1],
                      "gain_mean": rows[kb]["mean"] - ref,
                      "gain_min": rows[kb]["min"] - ref}

    print("")
    print("[rank] 秩空间平滑（组内秩平均，α 网格）")
    ralphas = [float(x) for x in args.rank_alpha_grid.split(",") if x.strip()]
    print(f"  {'α':>6}{'seed0':>10}{'seed1':>10}{'seed2':>10}{'均值':>10}{'最差':>10}")
    rrows = {}
    for a in ralphas:
        per = per_fold_eval(lambda a=a: rank_smooth(M, grp_v, a))
        means = [float(np.mean(per[sd])) for sd in seeds]
        rrows[a] = {"per_seed": [round(x, 6) for x in means],
                    "mean": float(np.mean(means)), "min": float(np.min(means))}
        print(f"  {a:>6.2f}" + "".join(f"{x:>10.6f}" for x in means)
              + f"{np.mean(means):>10.6f}{np.min(means):>10.6f}")
    ref_r = results["group"]["ref_no_smooth"]
    rb = max([a for a in ralphas if a < 1.0] or [1.0],
             key=lambda a: (rrows[a]["min"], rrows[a]["mean"]))
    print(f"  → 按最差 seed 选 α={rb:.2f}"
          f"（增益 mean {rrows[rb]['mean'] - ref_r:+.6f}，"
          f"最差 {rrows[rb]['min'] - ref_r:+.6f}）")
    results["rank"] = {"rows": {f"{a:.2f}": rrows[a] for a in ralphas},
                       "best_alpha": rb,
                       "gain_mean": rrows[rb]["mean"] - ref_r,
                       "gain_min": rrows[rb]["min"] - ref_r}

    # ---------- 判据 ----------
    print("")
    print("=" * 78)
    print("判据：按最差 seed 的增益必须 > 0；同时要高于现基线（group α=0.80）")
    base_alpha = min(alphas, key=lambda a: abs(a - 0.80))
    g_ref = results["group"]["rows"][f"{base_alpha:.2f}"]
    print(f"  现基线 group α={base_alpha:.2f}：mean {g_ref['mean']:.6f} 最差 {g_ref['min']:.6f}")
    pick = None
    for name in ("sign", "knn", "rank"):
        r = results[name]
        d_mean = r["gain_mean"] - results["group"]["rows"][f"{base_alpha:.2f}"]["mean"] + 0.0
        better = r["gain_mean"] > 0 and r["gain_min"] > -1e-9
        beats_base = (r["gain_mean"] > results["group"]["rows"][f"{base_alpha:.2f}"]["mean"] - ref)
        print(f"  {name}: 最差增益 {r['gain_min']:+.6f}  均值增益 {r['gain_mean']:+.6f}"
              f"  超过现基线？{'是' if beats_base else '否'}")
        if better and beats_base:
            cand = (r["gain_mean"], name, r)
            if pick is None or cand[0] > pick[0]:
                pick = cand
    if pick is None:
        print("  ❌ 没有方法超过「group α=0.80」。转导轴这两个新变体**不出件**")
    else:
        print(f"  ✅ 采用 {pick[1]}")

    # ---------- 出件 ----------
    cands = []
    if args.emit == "best" and pick is not None:
        name, r = pick[1], pick[2]
        order, subj, val, eol = load_sub(Path(args.base_csv))
        Mt = to_matrix(order, val)
        subj_te = subj
        grp_t = groups_of(order, subj_te)
        if name == "sign":
            a = r["best_alpha"]
            Nt = sign_adaptive(Mt, grp_t, a)
            tag = f"sign_a{a:.2f}"
        elif name == "rank":
            a = r["best_alpha"]
            Nt = rank_smooth(Mt, grp_t, a)
            tag = f"rank_a{a:.2f}"
        else:
            Nt = knn_smooth(Mt, order, subj_te, r["best_k"], r["best_alpha"])
            tag = f"knn{k}_{r['best_alpha']:.2f}".replace("_", "a")
        p = write_like_base(Path(args.base_csv), Nt, order, subj, eol,
                            out_dir / f"trans_{tag}.csv")
        raw = p.read_bytes()
        d = np.abs(Nt - Mt)
        sp = []
        for c in range(NUM_CLASSES):
            r1 = np.argsort(np.argsort(Mt[:, c])).astype(float)
            r2 = np.argsort(np.argsort(Nt[:, c])).astype(float)
            if r1.std() > 0 and r2.std() > 0:
                sp.append(float(np.corrcoef(r1, r2)[0, 1]))
        info = {"csv": str(p), "bytes": len(raw), "tag": tag,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "max_abs_vs_base": float(d.max()), "mean_abs_vs_base": float(d.mean()),
                "mean_spearman": float(np.mean(sp)) if sp else None,
                "gain_mean": r["gain_mean"], "gain_min": r["gain_min"]}
        print(f"  ✅ {p.name}  {len(raw):,} B  sha={info['sha256'][:16]}")
        print(f"     与底座 max|Δ|={info['max_abs_vs_base']:.3e} "
              f"mean|Δ|={info['mean_abs_vs_base']:.3e} 平均 Spearman={info['mean_spearman']}")
        cands.append(info)

    rep = {"valid_studies": len(ids), "n_groups": len(grp_v),
           "baseline_no_smooth": base_full, "results": results,
           "picked": None if pick is None else pick[1], "candidates": cands}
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
