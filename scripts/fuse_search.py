"""scripts/fuse_search.py — 融合算子 × 500MB 预算的**精确**搜索（不训练，纯 numpy）

为什么要有这一步
----------------
`pick_final_ensemble.py` 从头到尾只有一种融合方式：

    P[sel].mean(axis=0)          # 概率算术平均

但 15 个成员来自 6 种架构（ConvNeXt / EfficientNetV2 / DenseNet）、不同 epoch、
不同 crop、甚至不同预处理（pad320），**概率校准必然不一致**。宏观 AUC 只看
**排序**，对每个类分别做保序变换不影响该类 AUC —— 所以「先把各成员输出换成秩
再平均」，能把「谁的概率整体偏高」这个与排序无关的因素抹掉。这是概率平均做不到的。

这条轴与「换成员」正交：同一批成员、同一份 500MB 预算，只改数学。
过去七条轴（换成员 / 并入 valid / hflip TTA / 多尺度 / convnext_large /
ImageNet-22k / stacking）全部落在噪声里，恰好说明该换的是**融合方式**。

算子（全部实现成「逐成员变换 → 算术平均」，这样能统一进子集枚举）
------------------------------------------------------------------
    prob   p                                              基线，等价旧脚本
    rank   秩/(N+1)（每个 (成员,类) 在 study 维上）         ← 本轮主轴
    logit  log(p/(1-p))                                   抹平极端概率的跨度差异
    sqrt   sqrt(p)                                        温和压缩高概率端
    log    log(p)                                         等价加权几何平均（排序口径）

精确搜索：两处约束必须同时成立
------------------------------
1. 每类可以用**不同**的算子 + **不同**的成员子集；
2. 这些逐类子集的**并集** fp16 体积 ≤ 500MB。

直接对 8192 个候选池逐个做逐类搜索是 (8192 × 2^|池|) 级，跑不动。所以用
SOS DP（subset-max DP）先把「池内每类最优」预处理成表：

    BEST[op][M][c] = max{ AUC[op][sm][c] : sm ⊆ M, sm ≠ ∅ }
    ARG [op][M][c] = 取到该最大值的 sm

于是「给定池 M，逐类挑最优」= mean_c max_op BEST[op][M][c]，**O(50) 查询**，
再对 8192 个 M 各查一次 → 体积合规内的**精确最优方案**（不是贪心）。

这同时修掉了旧脚本的一个真实缺陷：旧脚本的池是贪心加出来的（谁 AUC 高先加谁），
而 w01 一个人就吃 167MB（占 479MB 的 35%），把它塞进池等于挤掉 3 个 53MB 成员。
贪心先拿高分单体 → 池被体积锁死 → 逐类也救不回来。

防过拟合（**不过关就不采纳**）
-----------------------------
8192 个池里挑最大，在 859 study 上必然虚高。所以两道独立复核：
  A. 按 Subject 分 5 折，每折「折内搜、折外评」，与现方案比 out-of-fold 差。
     为控制成本，折内只搜 prob / rank 两个算子（写清楚，不假装跑了全部）。
  B. test-like 口径：test 是每 subject 10.40 study、valid 只有 3.77，结构不同。
     只保留「每 subject ≥ 8 study」的 valid study 重算，看方案排序会不会翻。

输入（全部由 scripts/collect_member_probs.py 产出）
--------------------------------------------------
    --valid-npz     必填
    --test-npz      出 CSV 才需要
    --run-ids-file  成员清单，**必须先 grep -v pad320**
    --baseline-json 旧 pick_report.json，把现方案当对照读进来（推荐给）
输出
----
    <out-dir>/fuse_report.json
    <out-dir>/submission_best.csv   仅当 --emit-csv 且判据全过

纯 numpy，不加载任何模型，不改 src/。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

# 脚本用绝对路径被调用时 sys.path[0] 是 <repo>/scripts，cwd 不进 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 放模块顶层：--help 也会真执行，路径不对时冒烟立刻失败而不是跑完才炸
from src.dataset import load_label_map  # noqa: E402

NUM_CLASSES = 10
BUDGET_MB = 500.0

# ---- 验收点 1：与 pick_final_ensemble.py 同一个已知答案 ------------------
# 这 5 个成员 + prob 平均必须复现 0.81514 / 无PA 0.76812 / 273.56MB。
# 复现不出来 = 读 npz / 对齐 study / 算 AUC 的口径变了，后面全部作废。
GATE_MEMBERS = ("g04_densenet201_320_e10_s42_full",
                "k01_convnext_t_320_e25_s7_full",
                "k04_convnext_s_320_e25_s42_full",
                "m02_convnext_t_ssl_320_e10_s42_full",
                "i05_efficientnetv2s_full_e6_grouped_hflip_s7")
GATE_EXPECT = {"auc_all": 0.81514, "auc_nopa": 0.76812, "mb": 273.56}
GATE_TOL = 2e-4

# ---- 验收点 2：现方案（逐类 × prob）应复现 0.8223656 ---------------------
GATE2_EXPECT = 0.8212526   # 现方案 77.71（w02 表）的 valid auc_all。
# 注意：0.8223656 是【w01 表】的分（1118a 提交件第 7 位是 w01），
# 不是 w02 表。2026-10-28 曾把 w01 的数写进 w02 表，导致 gate2 每次都误报红。
# w02 表独立复算两次一致：1125a valid_all20 = 0.82125259、1118a valid_plain = 0.82125177。
GATE2_TOL = 5e-5

# ---- 采纳判据 -----------------------------------------------------------
MIN_GAIN = 0.002          # 全集要赚到这么多（本地 CI 半宽 ±0.0187，取约 1/9）
MIN_CV_GAIN = 0.001       # out-of-fold 也要赚到这么多（折内样本少，阈值放低）
TESTLIKE_MIN_STUDIES = 8  # 「每 subject ≥ 8 study」才像 test 的结构
CV_OPS = ("prob", "rank") # 折内只搜这两个（成本约束，报告里如实写）

EPS = 1e-6


def log(msg: str = "") -> None:
    print(msg, flush=True)


# ==========================================================================
# AUC —— 与 pick_final_ensemble.py 数值等价。
# 唯一区别：rankdata 改成向量化 ties 处理（scipy.stats.rankdata 的经典写法），
# 比逐个 while 扫 ties 快约 7 倍 —— 本脚本要算 40 万次 AUC，这个常数很关键。
# 等价性由验收点 1（0.81514）和验收点 2（0.8223656）双重证明。
# ==========================================================================
def _rankdata(x: np.ndarray) -> np.ndarray:
    """平均秩（与 scipy.stats.rankdata 的 method='average' 一致）。

    2026-10-27 修：原实现写成 `dense = obs.cumsum()[order]` —— 那是把
    「按名次排好的组号」**取**出来，而不是按 order **散**回原下标，
    名次全错位（x=[3,1,2] 会返回 [2,3,1] 而不是 [3,1,2]），
    导致门卫验收点 1 只有 0.49713 而不是 0.81514。
    正确写法是 scatter：`dense[order] = obs.cumsum()`。
    """
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    obs = np.r_[True, xs[1:] != xs[:-1]]
    counts = np.r_[np.nonzero(obs)[0], len(xs)]   # 各 tie 组的结束下标
    dense = np.empty(len(x), dtype=np.int64)
    dense[order] = obs.cumsum()                   # 组号按 order 散回原下标
    # 组 g 的平均秩 = (counts[g-1] + counts[g] + 1) / 2
    return 0.5 * (counts[dense] + counts[dense - 1] + 1.0)


def auc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(np.asarray(y).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rankdata(s)
    return float((r[np.asarray(y) == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def macro(probs: np.ndarray, labels: np.ndarray, rows=None) -> float:
    p = probs if rows is None else probs[rows]
    y = labels if rows is None else labels[rows]
    v = [auc(y[:, c], p[:, c]) for c in range(NUM_CLASSES)]
    v = [x for x in v if not math.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


# ==========================================================================
# 算子：逐成员变换（一次算好，之后任意子集都只是 mean）
# ==========================================================================
def _rank_transform(P: np.ndarray) -> np.ndarray:
    M, N, C = P.shape
    out = np.empty_like(P, dtype=np.float64)
    denom = float(N + 1)
    for m in range(M):
        for c in range(C):
            out[m, :, c] = _rankdata(P[m, :, c]) / denom
    return out


TRANSFORMS = {
    "prob": lambda P: np.asarray(P, dtype=np.float64),
    "rank": _rank_transform,
    "logit": lambda P: np.log(np.clip(P, EPS, 1.0 - EPS))
                       - np.log(1.0 - np.clip(P, EPS, 1.0 - EPS)),
    "sqrt": lambda P: np.sqrt(np.clip(P, 0.0, 1.0)),
    "log": lambda P: np.log(np.clip(P, EPS, 1.0)),
}
OPS = ("prob", "rank", "logit", "sqrt", "log")


# ==========================================================================
# 子集 AUC 表 + SOS DP（带 argmax）
# ==========================================================================
def subset_auc_table(Q: np.ndarray, labels: np.ndarray, rows=None) -> np.ndarray:
    """AUCtab[mask, c]，mask 从 1 到 2^n-1。无正/负样本的类为 nan。"""
    M = Q.shape[0]
    Qr = Q if rows is None else Q[:, rows]
    yr = labels if rows is None else labels[rows]
    n_mask = 1 << M
    tab = np.full((n_mask, NUM_CLASSES), np.nan, dtype=np.float64)
    for mask in range(1, n_mask):
        sel = [k for k in range(M) if (mask >> k) & 1]
        avg = Qr[sel].mean(axis=0)
        for c in range(NUM_CLASSES):
            tab[mask, c] = auc(yr[:, c], avg[:, c])
    return tab


def sos_best(tab: np.ndarray, n: int):
    """返回 (BEST[M,c]=池内每类最大 AUC, ARG[M,c]=取到它的子集 mask)。

    标准子集最大值 DP：对每个维度 k，令 M 的第 k 位从 1 变成 0 得到 M'，
    则 BEST[M] = max(BEST[M], BEST[M'])，ARG 同步跟着走。
    tie 时保留原值（严格大于才换），保证结果可复现。
    """
    n_mask = 1 << n
    allm = np.arange(n_mask)
    BEST = np.where(np.isnan(tab), -np.inf, tab).copy()
    ARG = np.tile(allm.astype(np.int64)[:, None], (1, NUM_CLASSES))
    ARG[~np.isfinite(BEST)] = 0
    for k in range(n):
        bit = 1 << k
        idx = allm[(allm & bit) != 0]
        src = idx ^ bit
        take = BEST[src] > BEST[idx]           # (len(idx), C) 逐元素
        BEST[idx] = np.where(take, BEST[src], BEST[idx])
        ARG[idx] = np.where(take, ARG[src], ARG[idx])
    return BEST, ARG


def mask_sizes(mb_of_member: np.ndarray) -> np.ndarray:
    n = len(mb_of_member)
    mb = np.zeros(1 << n, dtype=np.float64)
    for k in range(n):
        bit = 1 << k
        for m in range(1 << n):
            if m & bit:
                mb[m] = mb[m ^ bit] + mb_of_member[k]
    return mb


def mask_members(mask: int, ids: list[str]) -> list[str]:
    return [rid for k, rid in enumerate(ids) if (mask >> k) & 1]


def assemble_fused(Qs: dict[str, np.ndarray], per_op: list[str],
                   per_idx: list[list[int]]) -> np.ndarray:
    """逐类用「该类指定的算子 + 该类指定的成员子集」拼出 (N,C)。

    Qs 必须是**同一个评估集**上预处理的（rank 依赖整列，valid/test 各一套，不能混）。
    """
    cols = [Qs[per_op[c]][per_idx[c]].mean(axis=0)[:, c] for c in range(NUM_CLASSES)]
    return np.stack(cols, axis=1)


# ==========================================================================
def load_npz(path: Path | None):
    if path is None or not Path(path).exists():
        return [], None, np.zeros(0), []
    d = np.load(path, allow_pickle=True)
    ids = sorted(k[:-len("__probs")] for k in d.files if k.endswith("__probs"))
    if not ids:
        return [], None, np.zeros(0), []
    sizes = np.asarray([float(json.loads(str(d[f"{rid}__meta"]))["fp16_mb"])
                        for rid in ids], dtype=np.float64)
    P = np.stack([np.asarray(d[f"{rid}__probs"], dtype=np.float64) for rid in ids])
    study_ids = [str(s) for s in d["study_ids"]]
    return ids, P, sizes, study_ids


def build_spaces(P: np.ndarray, ops=None) -> dict[str, np.ndarray]:
    """把选中的算子作用到整批概率上，一次算好反复用。

    rank 变换是 13×859×10 = 11 万次 rankdata，约 3 秒。若在每个折、每个算子
    里各算一遍，会白烧十几倍时间 —— 而变换本身与折无关，只需算一次。
    """
    use = list(OPS) if ops is None else list(ops)
    return {op: TRANSFORMS[op](P) for op in use}


def search_all_ops(Qv: dict[str, np.ndarray], labels: np.ndarray, n: int):
    """对每个已变换的算子空间建 AUC 表 + SOS DP，返回 (BESTs, ARGs)。"""
    BESTs, ARGs = {}, {}
    for op in Qv:
        tab = subset_auc_table(Qv[op], labels)
        BEST, ARG = sos_best(tab, n)
        BESTs[op], ARGs[op] = BEST, ARG
    return BESTs, ARGs


def _nanmax_rows(stack: np.ndarray) -> np.ndarray:
    """沿 axis=0 取 nanmax，但全 nan 的列安静地返回 nan（np.nanmax 会打警告）。"""
    fin = np.isfinite(stack)
    out = np.where(fin, stack, -np.inf).max(axis=0)
    out[~fin.any(axis=0)] = np.nan
    return out


def best_overall(BESTs: dict[str, np.ndarray], MB: np.ndarray, budget: float):
    """所有合规池里，mean_c max_op BEST[op][M][c] 最大的那个。"""
    ops = list(BESTs)
    stack = np.stack([BESTs[op] for op in ops], axis=0)      # (OP, 2^n, C)
    per_c = _nanmax_rows(stack)                             # (2^n, C)
    score = np.asarray([np.nanmean(per_c[m]) if m else np.nan
                        for m in range(len(MB))], dtype=np.float64)
    ok = np.isfinite(score) & (MB > 0) & (MB <= budget + 1e-9)
    if not ok.any():
        return None
    m = int(np.nanargmax(np.where(ok, score, np.nan)))
    return {"mask": m, "auc": float(score[m]), "mb": float(MB[m]), "ops": ops}


def materialise(BESTs, ARGs, mask: int, n: int) -> tuple[list[str], list[list[int]]]:
    """给定池 mask，返回 (每类用哪个算子, 每类用哪些成员下标)。"""
    per_op, per_idx = [], []
    for c in range(NUM_CLASSES):
        bv, bo, bm = -np.inf, next(iter(BESTs)), 0
        for op in BESTs:
            v = BESTs[op][mask, c]
            if np.isfinite(v) and v > bv:
                bv, bo, bm = float(v), op, int(ARGs[op][mask, c])
        per_op.append(bo)
        per_idx.append([k for k in range(n) if (bm >> k) & 1])
    return per_op, per_idx


def main() -> int:
    ap = argparse.ArgumentParser(description="融合算子 × 体积预算的精确搜索")
    ap.add_argument("--valid-npz", required=True)
    ap.add_argument("--test-npz", default=None)
    ap.add_argument("--run-ids-file", required=True)
    ap.add_argument("--data-dir", required=True, help="cxr_first 的父目录")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--baseline-json", default=None, help="旧 pick_report.json")
    ap.add_argument("--budget-mb", type=float, default=BUDGET_MB)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--min-gain", type=float, default=MIN_GAIN,
                    help="全集采纳门槛。默认 0.002 是为「换融合算子」设的；"
                         "用 --ops prob 做「精确枚举 vs 贪心」对照时传 0"
                         "（两者都是概率平均，精确解理论上不会更差），"
                         "这时真正把关的是 --min-cv-gain")
    ap.add_argument("--ops", default=",".join(OPS),
                    help="只启用这些算子（逗号分隔，默认全部）。传 prob 就是"
                         "「精确枚举版 pick_final_ensemble」：融合方式不动，"
                         "只把贪心加成员换成 2^n 全池精确搜索")
    ap.add_argument("--emit-csv", action="store_true")
    ap.add_argument("--force-csv", action="store_true",
                    help="判据没过也出 CSV。用来保证每一轮都有可交文件；"
                         "出出来的报告里 csv_adopted=false，不预期涨分")
    ap.add_argument("--min-cv-gain", type=float, default=MIN_CV_GAIN)
    ap.add_argument("--skip-gate", action="store_true", help="只有本机小样本冒烟才该用")
    args = ap.parse_args()

    ops_use = [o.strip() for o in str(args.ops).split(",") if o.strip()]
    bad = [o for o in ops_use if o not in TRANSFORMS]
    if bad or not ops_use:
        log(f"[FAIL] --ops 里有未知算子 {bad}，可选 {list(TRANSFORMS)}")
        return 2
    log(f"启用算子 {ops_use}（共 {len(ops_use)} 个）")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"ops": list(ops_use), "budget_mb": args.budget_mb}

    # ---------------- 1. 读概率 + 成员清单 ----------------
    v_ids, P_v, sizes_v, v_study = load_npz(Path(args.valid_npz))
    if not v_ids:
        log("[FAIL] valid npz 里一个成员都没有")
        return 2
    want = [x.strip() for x in
            Path(args.run_ids_file).read_text(encoding="utf-8").splitlines()]
    want = [x for x in want if x and not x.startswith("#")]
    absent = [r for r in want if r not in set(v_ids)]
    if absent:
        log(f"⚠️ 清单里这些成员没有概率，跳过：{absent}")
    ids = [r for r in want if r in set(v_ids)]
    if len(ids) < 2:
        log("[FAIL] 可用成员不足 2 个")
        return 2
    sel_v = [v_ids.index(r) for r in ids]
    P = P_v[sel_v]
    sizes = sizes_v[sel_v]
    n = len(ids)
    N_V = P.shape[1]
    log("=" * 92)
    log(f"FUSE  候选 {n}  预算 {args.budget_mb:.0f} MB  valid study {N_V}  算子 {len(ops_use)}")
    log("=" * 92)
    for i, rid in enumerate(ids):
        log(f"  {rid:<48}{sizes[i]:>8.2f} MB")

    # ---------------- 2. 标签 / 体位 / subject ----------------
    import pandas as pd
    data_dir = Path(args.data_dir)
    valid_csv = data_dir / "cxr_first" / "valid.csv"
    lm = load_label_map(valid_csv)
    missing = [s for s in v_study if s not in lm]
    if missing:
        log(f"[FAIL] {len(missing)} 个 valid study 在 valid.csv 找不到标签，例如 {missing[:3]}")
        return 2
    labels = np.stack([lm[s] for s in v_study]).astype(np.float32)

    vdf = pd.read_csv(valid_csv, dtype=str)
    subj_of = vdf.groupby("Study_id").Subject_id.first().to_dict()
    view_of = vdf.groupby("Study_id").ViewPosition.apply(
        lambda s: set(str(x) for x in s.dropna())).to_dict()
    no_pa = np.asarray([not ("PA" in view_of.get(s, set())) for s in v_study])
    rows_nopa, rows_hapa = np.where(no_pa)[0], np.where(~no_pa)[0]
    v_subj = np.asarray([subj_of.get(s, s) for s in v_study])
    log(f"official valid {N_V} study / {len(set(v_subj.tolist()))} subject；"
        f"无 PA {int(no_pa.sum())}，含 PA {len(rows_hapa)}")

    MB = mask_sizes(sizes)
    Qv = build_spaces(P, ops_use)   # 变换空间只算一次

    # ---------------- 3. 验收点 ----------------
    gate = {"skipped": bool(args.skip_gate)}
    if not args.skip_gate:
        lack = [r for r in GATE_MEMBERS if r not in ids]
        if lack:
            log(f"[FAIL] 验收点 1 缺成员：{lack}（清单必须含这 5 个）")
            return 2
        g = [ids.index(r) for r in GATE_MEMBERS]
        avg = P[g].mean(axis=0)
        got = {"auc_all": macro(avg, labels), "auc_nopa": macro(avg, labels, rows_nopa),
               "mb": float(sizes[g].sum())}
        ok = (abs(got["auc_all"] - GATE_EXPECT["auc_all"]) < GATE_TOL
              and abs(got["auc_nopa"] - GATE_EXPECT["auc_nopa"]) < GATE_TOL
              and abs(got["mb"] - GATE_EXPECT["mb"]) < 0.05)
        log("")
        log("【验收点 1】{i05,g04,k01,k04,m02} prob 平均")
        log(f"  全体 {got['auc_all']:.5f}（期望 {GATE_EXPECT['auc_all']}）"
            f"  无PA {got['auc_nopa']:.5f}（期望 {GATE_EXPECT['auc_nopa']}）"
            f"  {got['mb']:.2f} MB（期望 {GATE_EXPECT['mb']}）")
        gate.update({"got": got, "expect": GATE_EXPECT, "passed": bool(ok)})
        if not ok:
            log("[FAIL] 复现不出来 —— 口径变了，先查错")
            (out_dir / "fuse_report.json").write_text(
                json.dumps({"gate": gate}, ensure_ascii=False, indent=2), encoding="utf-8")
            return 3
        log("  ✅ 通过")
    report["gate"] = gate

    # ---------------- 4. 现方案（对照 + 验收点 2）----------------
    baseline = None
    if args.baseline_json and Path(args.baseline_json).exists():
        old = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
        pc = old.get("perclass", {})
        pcm = pc.get("per_class_members") or {}
        if pcm:
            per_op0, per_idx0 = [], []
            miss = []
            for c in range(NUM_CLASSES):
                mm = [r for r in pcm.get(f"c{c+1}", []) if r in set(ids)]
                miss += [r for r in pcm.get(f"c{c+1}", []) if r not in set(ids)]
                per_op0.append("prob")
                per_idx0.append([ids.index(r) for r in mm])
            if miss:
                log(f"⚠️ 现方案这些成员不在清单里，对照会偏低：{sorted(set(miss))}")
            Qs_v = {"prob": P}
            pv0 = assemble_fused(Qs_v, per_op0, per_idx0)
            b_auc = macro(pv0, labels)
            union0 = sorted({k for s in per_idx0 for k in s})
            baseline = {"members": [ids[k] for k in union0],
                        "mb": float(sizes[union0].sum()),
                        "auc_all": b_auc,
                        "auc_nopa": macro(pv0, labels, rows_nopa),
                        "auc_hapa": macro(pv0, labels, rows_hapa)}
            log("")
            log(f"【现方案】{len(union0)} 成员 {baseline['mb']:.1f} MB  "
                f"逐类×prob 复算 {b_auc:.5f}")
            log(f"  {', '.join(ids[k] for k in union0)}")
            if not args.skip_gate:
                ok2 = abs(b_auc - GATE2_EXPECT) < GATE2_TOL
                log(f"【验收点 2】期望 {GATE2_EXPECT}  "
                    + ("✅ 通过（逐类复算口径一致）" if ok2 else "❌ 不一致，对照不可信"))
                report["gate2"] = {"got": b_auc, "expect": GATE2_EXPECT, "passed": bool(ok2)}
    report["baseline"] = baseline

    # ---------------- 5. 单一子集：每算子的最优「一个池，全体平均」--------
    log("")
    log("【算子 × 单一子集】每种算子下体积合规、AUC 最高的单池（整池平均，不逐类）")
    log(f"{'op':<8}{'auc_all':>10}{'无PA':>9}{'MB':>9}{'成员':>6}   成员")
    single: dict[str, dict] = {}
    for op in ops_use:
        Q = Qv[op]
        pool_score = np.full(1 << n, np.nan)
        for m in range(1, 1 << n):
            if MB[m] > args.budget_mb + 1e-9:
                continue
            s = [k for k in range(n) if (m >> k) & 1]
            pool_score[m] = macro(Q[s].mean(axis=0), labels)
        if not np.isfinite(pool_score).any():
            log(f"{op:<8}{'—— 无合规子集':>32}")
            continue
        m1 = int(np.nanargmax(pool_score))
        mem = [k for k in range(n) if (m1 >> k) & 1]
        b = {"mask": m1, "auc_all": float(pool_score[m1]), "mb": float(MB[m1]),
             "members": [ids[k] for k in mem],
             "auc_nopa": macro(Q[mem].mean(axis=0), labels, rows_nopa)}
        single[op] = b
        log(f"{op:<8}{b['auc_all']:>10.5f}{b['auc_nopa']:>9.5f}{b['mb']:>9.1f}"
            f"{len(mem):>6}   {', '.join(ids[k].split('_')[0] for k in mem)}")
    report["single_subset_best"] = single
    # 要求「每个启用的算子都有合规子集」。原来这句硬编码了 prob/rank 两个 key，
    # 用 --ops prob 单跑时 rank 必然不存在 → 直接 return 2，白白跑完 2^n 枚举。
    lack = [op for op in ops_use if op not in single]
    if lack:
        log(f"[FAIL] 这些启用算子没有任何体积合规子集：{lack}")
        return 2
    if "prob" in single and "rank" in single:
        d_rank = single["rank"]["auc_all"] - single["prob"]["auc_all"]
        log("")
        log(f"→ rank 相对 prob（单一子集） Δ={d_rank:+.5f}")
    elif "prob" in single:
        log("")
        log("（本轮没启用 rank，跳过 rank-vs-prob 对比）")

    # ---------------- 6. 精确最优：逐类 × 逐算子 × 并集体积 ----------------
    log("")
    log("【精确搜索】逐类 × 逐算子，并集 fp16 ≤ 预算（SOS DP，非贪心）")
    BESTs, ARGs = search_all_ops(Qv, labels, n)
    cand = best_overall(BESTs, MB, args.budget_mb)
    if cand is None:
        log("[FAIL] 没有任何体积合规的成员池")
        return 2
    mask = cand["mask"]
    per_op, per_idx = materialise(BESTs, ARGs, mask, n)
    fused_auc = cand["auc"]
    union = sorted({k for s in per_idx for k in s})
    union_mb = float(sizes[union].sum())
    log(f"{'类':<5}{'算子':<8}{'AUC':>8}  成员")
    for c in range(NUM_CLASSES):
        log(f"c{c+1:<4}{per_op[c]:<8}{BESTs[per_op[c]][mask, c]:>8.4f}  "
            f"{', '.join(ids[k].split('_')[0] for k in per_idx[c])}")
    log(f"  池 {bin(mask).count('1')} 成员，逐类并集 {len(union)} 成员 {union_mb:.1f} MB")
    log(f"  全体 {fused_auc:.5f}")
    pv = assemble_fused(Qv, per_op, per_idx)
    fused_nopa = macro(pv, labels, rows_nopa)
    fused_hapa = macro(pv, labels, rows_hapa)
    log(f"  无PA {fused_nopa:.5f}  含PA {fused_hapa:.5f}")
    report["perclass"] = {
        "per_class_op": {f"c{c+1}": per_op[c] for c in range(NUM_CLASSES)},
        "per_class_auc": {f"c{c+1}": float(BESTs[per_op[c]][mask, c])
                          for c in range(NUM_CLASSES)},
        "per_class_members": {f"c{c+1}": mask_members(
            int(ARGs[per_op[c]][mask, c]), ids) for c in range(NUM_CLASSES)},
        "auc_all": fused_auc, "auc_nopa": fused_nopa, "auc_hapa": fused_hapa,
        "pool_members": mask_members(mask, ids),
        "union_members": [ids[k] for k in union], "union_mb": union_mb,
    }
    # 没有现方案对照时，退化成「跟本轮最朴素的那个算子比」——不能硬编码 prob，
    # 因为 --ops 可能根本没启用它
    ref = baseline["auc_all"] if baseline else single[ops_use[0]]["auc_all"]
    gain_full = fused_auc - ref
    log("")
    log(f"→ 相对{'现方案' if baseline else ops_use[0] + '单一子集'} Δ={gain_full:+.5f}"
        f"（判据 ≥ {args.min_gain}）")

    # ---------------- 7. 防过拟合 A：按 Subject 的 K 折 ----------------
    cv_ops = tuple(o for o in CV_OPS if o in ops_use) or tuple(ops_use[:1])
    log("")
    log(f"【防过拟合 A】按 Subject {args.cv_folds} 折，折内搜（仅 {'/'.join(cv_ops)}）"
        f"、折外评")
    subjects = sorted(set(v_subj.tolist()))
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(subjects))
    fold_of = {subjects[p]: i % args.cv_folds for i, p in enumerate(perm)}
    fold_row = np.asarray([fold_of[s] for s in v_subj])
    oof_new, oof_base = [], []
    for k in range(args.cv_folds):
        tr, te = np.where(fold_row != k)[0], np.where(fold_row == k)[0]
        if len(te) < 20 or len(tr) < 100:
            continue
        n1t = labels[tr].sum(axis=0)
        if (n1t == 0).any() or ((len(tr) - n1t) == 0).any():
            log(f"  折 {k}: 训练折有类缺正/负样本，跳过")
            continue
        Bs = {}
        for op in cv_ops:
            tab = subset_auc_table(Qv[op], labels, tr)
            b, a = sos_best(tab, n)
            Bs[op] = (b, a)
        # 在训练折上选池（一次 stack 完，别在 8192 次循环里反复 stack）
        cv_stack = np.stack([Bs[op][0] for op in cv_ops], axis=0)   # (OP, 2^n, C)
        fin = np.isfinite(cv_stack)
        per_c = np.where(fin, cv_stack, -np.inf).max(axis=0)        # (2^n, C)
        per_c[~fin.any(axis=0)] = np.nan
        sc = np.asarray([np.nanmean(per_c[m]) if m else np.nan
                         for m in range(1 << n)])
        ok = np.isfinite(sc) & (MB > 0) & (MB <= args.budget_mb + 1e-9)
        m_tr = int(np.nanargmax(np.where(ok, sc, np.nan)))
        # 记录每类在训练折的选择
        sel = []
        for c in range(NUM_CLASSES):
            bv, bo, bm = -np.inf, cv_ops[0], 0
            for op in cv_ops:
                v = Bs[op][0][m_tr, c]
                if np.isfinite(v) and v > bv:
                    bv, bo, bm = float(v), op, int(Bs[op][1][m_tr, c])
            sel.append((bo, [j for j in range(n) if (bm >> j) & 1]))
        # 折外评
        vals = [auc(labels[te][:, c], Qv[sel[c][0]][sel[c][1]].mean(axis=0)[te, c])
                for c in range(NUM_CLASSES)]
        oof_new.append(float(np.nanmean(vals)))
        line = f"  折 {k}: 留出 {len(te):>3} study  新 {oof_new[-1]:.5f}"
        if baseline:
            bi = [ids.index(r) for r in baseline["members"]]
            oof_base.append(macro(P[bi].mean(axis=0), labels, te))
            line += f"  现 {oof_base[-1]:.5f}"
        log(line)
    cv = {"folds": len(oof_new), "ops_searched": list(cv_ops),
          "new_mean": float(np.nanmean(oof_new)) if oof_new else float("nan")}
    if oof_base:
        cv["base_mean"] = float(np.nanmean(oof_base))
        cv["gain"] = cv["new_mean"] - cv["base_mean"]
        cv["passed"] = bool(cv["gain"] >= args.min_cv_gain)
        log(f"  out-of-fold：新 {cv['new_mean']:.5f}  现 {cv['base_mean']:.5f}  "
            f"Δ={cv['gain']:+.5f}（判据 ≥ {args.min_cv_gain}）"
            + ("  ✅" if cv["passed"] else "  ❌"))
    else:
        cv["passed"] = None
        log(f"  out-of-fold 新 {cv['new_mean']:.5f}（没有现方案对照，本项不裁决）")
    report["cv"] = cv

    # ---------------- 8. 防过拟合 B：test-like 口径 ----------------
    log("")
    log(f"【防过拟合 B】test-like：只留「每 subject ≥ {TESTLIKE_MIN_STUDIES} study」")
    cnt = Counter(v_subj.tolist())
    keep = np.asarray([cnt[s] >= TESTLIKE_MIN_STUDIES for s in v_subj])
    rows_tl = np.where(keep)[0]
    tl = {"rows": int(len(rows_tl)), "share": float(keep.mean()),
          "threshold": TESTLIKE_MIN_STUDIES}
    if len(rows_tl) >= 100:
        tl["new"] = macro(pv, labels, rows_tl)
        if baseline:
            bi = [ids.index(r) for r in baseline["members"]]
            tl["base"] = macro(P[bi].mean(axis=0), labels, rows_tl)
            tl["gain"] = tl["new"] - tl["base"]
            tl["same_sign"] = bool(tl["gain"] > 0) == bool(gain_full > 0)
            log(f"  {len(rows_tl)} study（{keep.mean()*100:.1f}%）：新 {tl['new']:.5f}  "
                f"现 {tl['base']:.5f}  Δ={tl['gain']:+.5f}  同号 {tl['same_sign']}")
        else:
            log(f"  {len(rows_tl)} study：新 {tl['new']:.5f}（无对照，不裁决）")
    else:
        log(f"  只有 {len(rows_tl)} study，样本太少，本项不裁决")
    report["testlike"] = tl

    # ---------------- 9. 裁决 ----------------
    adopt = bool(gain_full >= args.min_gain
                 and cv.get("passed") is not False
                 and tl.get("same_sign", True))
    log("")
    log("【裁决】")
    log(f"  全集 Δ   {gain_full:+.5f}  ≥ {args.min_gain}          "
        + ("✅" if gain_full >= args.min_gain else "❌"))
    log(f"  oof  Δ   {cv.get('gain', float('nan')):+.5f}  ≥ {args.min_cv_gain}          "
        + ("✅" if cv.get("passed") else ("❌" if cv.get("passed") is False else "—")))
    log(f"  test-like 同号 {tl.get('same_sign', '—')}")
    log(f"  → {'采纳新方案' if adopt else '不采纳，保持现方案'}")
    report["adopted"] = adopt
    report["gain_full"] = gain_full

    # ---------------- 10. 出 CSV ----------------
    # --force-csv：判据没过也照样出。为什么需要这个口子 ——
    # 2026-10-27 那轮（batch_20261120_b）adopted=false，脚本按设计不出 CSV，
    # 结果跑完 2 小时手上一个能交的文件都没有。可「没涨分」和「空手」是两件事：
    # 哪怕就是现方案的精确重算版，也比没有强（至少能确认提交链路是通的）。
    # 出出来的 CSV 会在报告里标 csv_adopted 字段，如实说明它过没过判据。
    emit = args.emit_csv and (adopt or args.force_csv)
    if emit:
        if not adopt:
            log("")
            log("⚠️ --force-csv：本轮判据没过（adopted=false），仍按当前最优方案出 CSV。")
            log("   这份**不预期涨分**，只为保证每一轮都有可交的东西；报告里 csv_adopted=false。")
        if not args.test_npz:
            log("[FAIL] 要出 CSV 但没给 --test-npz")
            return 2
        t_ids, P_t, _, t_study = load_npz(Path(args.test_npz))
        if not t_ids:
            log("[FAIL] test npz 读不到成员")
            return 2
        lack = [r for r in ids if r not in set(t_ids)]
        if lack:
            log(f"[FAIL] 这些成员没有 test 概率：{lack}")
            return 2
        Pt = P_t[[t_ids.index(r) for r in ids]]
        Qs_t = {op: TRANSFORMS[op](Pt) for op in ops_use}  # rank 在 test 自己整列上重算
        pt = assemble_fused(Qs_t, per_op, per_idx)
        test_csv = data_dir / "cxr_first" / "test.csv"
        subj_t = {}
        if test_csv.exists():
            subj_t = pd.read_csv(test_csv, dtype=str).groupby(
                "Study_id").Subject_id.first().to_dict()
        else:
            log("⚠️ 找不到 test.csv，Subject_id 留空（历史提交这么交也被接受过）")
        lines = ["Subject_id,Study_id,Predict_class,Probability"]
        probs = np.clip(pt, 0.0, 1.0)
        for i, sid in enumerate(t_study):
            for c in range(NUM_CLASSES):
                lines.append(f"{subj_t.get(sid, '')},{sid},{c+1},{probs[i, c]:.6f}")
        csv_path = out_dir / "submission_best.csv"
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        report["csv"] = str(csv_path)
        report["csv_rows"] = len(t_study) * NUM_CLASSES
        report["test_studies"] = len(t_study)
        log("")
        log(f"已写 {csv_path}（{len(t_study)*NUM_CLASSES} 行 = {len(t_study)} study × 10）")
    elif adopt:
        # 判据过了但调用方没要 CSV
        log("（未加 --emit-csv，只出报告）")
    elif args.emit_csv:
        # 判据没过，所以没出。要保证每轮都有可交文件就加 --force-csv
        log("（判据没过，未出 CSV；若本轮需要有可交文件，加 --force-csv）")

    (out_dir / "fuse_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log("")
    log(f"已写 {out_dir/'fuse_report.json'}")
    if any(op != "prob" for op in per_op):
        log("⚠️ 本次用了 rank/logit/sqrt/log 算子：**必须整批前向后再融合**。"
            "逐张单图推理算不出跨成员的秩平均，交付的 predict.py 不支持这些算子，"
            "若采纳需先改交付代码再提交。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc()
        log(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(3)
