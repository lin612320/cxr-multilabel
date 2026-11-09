"""用验证集概率判断：把 G1..G4 加进候选池，逐类选成员能涨多少（macro9）。

原料（都在本地，不需要集群）：
  tmp/fb_118a/server/npz/valid_tta.npz   现役成员的 valid study 级概率（859 study）
                                         含 g04/i05/k04/m02/t02/w02（+ 若干历史成员）
  tmp/_fb_g4/g4_npz_20261109/results/G{1,2,3,4}/val_pred.npz
                                         新训练的 22k+512 成员（img 级 → 按 img_sidx 求 study 均值）
  tmp/_fb_g4/.../G1/val_pred.npz 里的 labels (859,10) 作为标签

⚠️ 两个必须说清的口径问题：
1. **s04 不在 valid_tta.npz 里**（它是 22k 之后才有的），所以这里算的是「w02 表的 6 员底座」，
   不是线上 78.06 那件（那件 c1/c3/c5/c10 用了 s04）。因此结论只用来读**相对增益**，
   不要当成绝对分数。
2. **在 859 study 上逐类挑子集一定有乐观偏差**。所以下面同时给两个数：
   - 一步贪心（每类独立判断「加哪个成员能提升」）——偏差小，可作决策依据；
   - 全子集最优（上界）——只作天花板看，不能当预期。
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

OLD = Path("tmp/fb_118a/server/npz/valid_tta.npz")
NEW = Path("tmp/_fb_g4/g4_npz_20261109/results")
LIVE = ["g04_densenet201_320_e10_s42_full",
        "i05_efficientnetv2s_full_e6_grouped_hflip_s7",
        "k04_convnext_s_320_e25_s42_full",
        "m02_convnext_t_ssl_320_e10_s42_full",
        "t02_efficientnetv2s_full_e8_grouped_hflip_s7",
        "w02_convnextbase_full_e10_grouped_hflip_s7"]
# w02 逐类表里 s04 的位置仍由 k01 占着（本脚本没有 s04），用来近似"改之前"的成员构成
TABLE = {
    "c1": ["k01_convnext_t_320_e25_s7_full", "t02_efficientnetv2s_full_e8_grouped_hflip_s7",
           "w02_convnextbase_full_e10_grouped_hflip_s7"],
    "c2": ["g04_densenet201_320_e10_s42_full", "i05_efficientnetv2s_full_e6_grouped_hflip_s7"],
    "c3": ["g04_densenet201_320_e10_s42_full", "k01_convnext_t_320_e25_s7_full",
           "k04_convnext_s_320_e25_s42_full"],
    "c4": ["k04_convnext_s_320_e25_s42_full", "t02_efficientnetv2s_full_e8_grouped_hflip_s7",
           "w02_convnextbase_full_e10_grouped_hflip_s7"],
    "c5": ["g04_densenet201_320_e10_s42_full", "k01_convnext_t_320_e25_s7_full",
           "m02_convnext_t_ssl_320_e10_s42_full",
           "w02_convnextbase_full_e10_grouped_hflip_s7"],
    "c6": ["k04_convnext_s_320_e25_s42_full", "m02_convnext_t_ssl_320_e10_s42_full",
           "t02_efficientnetv2s_full_e8_grouped_hflip_s7",
           "w02_convnextbase_full_e10_grouped_hflip_s7"],
    "c7": ["g04_densenet201_320_e10_s42_full", "m02_convnext_t_ssl_320_e10_s42_full",
           "w02_convnextbase_full_e10_grouped_hflip_s7"],
    "c8": ["i05_efficientnetv2s_full_e6_grouped_hflip_s7", "k04_convnext_s_320_e25_s42_full",
           "m02_convnext_t_ssl_320_e10_s42_full",
           "t02_efficientnetv2s_full_e8_grouped_hflip_s7"],
    "c9": ["g04_densenet201_320_e10_s42_full", "w02_convnextbase_full_e10_grouped_hflip_s7"],
}


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mann-Whitney AUC（含 tie 修正），与 sklearn.roc_auc_score 同口径。"""
    pos, neg = y == 1, y == 0
    npos, nneg = int(pos.sum()), int(neg.sum())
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
        avg = (r + (r + (j - i))) / 2.0
        ranks[order[i:j + 1]] = avg
        r += (j - i + 1)
        i = j + 1
    return float((ranks[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def load_old() -> tuple[dict, np.ndarray]:
    z = np.load(OLD, allow_pickle=True)
    probs = {k.split("__")[0]: z[k].astype(np.float64)
             for k in z.files if k.endswith("__probs")}
    return probs, z["study_ids"]


def load_new(study_ids_old: np.ndarray) -> tuple[dict, np.ndarray]:
    probs, labels, ids_new = {}, None, None
    for run in ("G1", "G2", "G3", "G4"):
        z = np.load(NEW / run / "val_pred.npz", allow_pickle=True)
        img, sidx = z["img_probs"].astype(np.float64), z["img_sidx"]
        n = len(z["study_ids"])
        agg = np.zeros((n, 10), dtype=np.float64)
        cnt = np.zeros(n, dtype=np.float64)
        for i, s in enumerate(sidx):
            agg[s] += img[i]
            cnt[s] += 1
        agg /= np.maximum(cnt, 1.0)[:, None]
        probs[f"G{run[1]}"] = agg
        labels = z["labels"].astype(np.float64)
        ids_new = z["study_ids"]
    assert list(ids_new) == list(study_ids_old), "study 顺序与现役 npz 不一致，不能直接混用"
    return probs, labels


def fused_auc(probs: dict, names: list[str], c: int, y: np.ndarray) -> float:
    if not names:
        return float("nan")
    return auc(y, np.mean([probs[n][:, c - 1] for n in names], axis=0))


def main() -> int:
    old, ids = load_old()
    new, Y = load_new(ids)
    probs = {**old, **new}
    print(f"成员池 {len(probs)} 个：现役 {len(old)} + 新增 {sorted(new)}")

    # ---- 基线：w02 逐类表（s04 用 k01 代替）----
    base9, greedy9, best9 = [], [], []
    print(f"\n{'类':<4}{'基线':>9}{'一步贪心':>10}{'Δ':>9}{'全子集上界':>12}{'候选':<40}")
    for c in range(1, 10):
        key = f"c{c}"
        y = Y[:, c - 1]
        cur = TABLE[key]
        b = fused_auc(probs, cur, c, y)
        base9.append(b)

        # 一步贪心：看逐个「用新成员替换掉一个现有成员」能否提升（保持成员数与体积不变）
        best_g, best_g_set = b, list(cur)
        for i, out_name in enumerate(cur):
            for cand in new:
                trial = list(cur)
                trial[i] = cand
                v = fused_auc(probs, trial, c, y)
                if v > best_g:
                    best_g, best_g_set = v, trial
        greedy9.append(best_g)

        # 全子集上界（成员数 ≤ 现有表大小）
        pool = list(dict.fromkeys(cur + LIVE + list(new)))
        ub, ub_set = b, list(cur)
        for k in range(1, len(cur) + 1):
            for combo in itertools.combinations(pool, k):
                v = fused_auc(probs, list(combo), c, y)
                if v > ub:
                    ub, ub_set = v, list(combo)
        best9.append(ub)
        print(f"{key:<4}{b:>9.4f}{best_g:>10.4f}{best_g - b:>+9.4f}{ub:>12.4f}  "
              f"贪心后={[n[:18] for n in best_g_set]}")

    m_base, m_greedy, m_best = (float(np.mean(x)) for x in (base9, greedy9, best9))
    print("\n=== macro9（w02 底座 6 员，s04 缺席）===")
    print(f"基线          {m_base:.6f}")
    print(f"一步贪心      {m_greedy:.6f}   Δ = {m_greedy - m_base:+.6f}")
    print(f"全子集上界    {m_best:.6f}   Δ = {m_best - m_base:+.6f}（含选择偏差，只当天花板）")
    print("\n换算（线上 ≈ 100×valid_macro9 − 3.9 的**增量**口径）："
          f"贪心 +{ (m_greedy - m_base) * 100:.2f} 线上分；"
          f"上界 +{ (m_best - m_base) * 100:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
