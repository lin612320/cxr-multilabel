"""体积约束下的 1:1 成员替换搜索：把 G1..G4 换进现役逐类表，能涨多少 macro9。

为什么必须带体积约束：现有并集 484.04 MiB，只余 15.96 MiB —— 连最小的成员（34.55）都塞不进去。
所以只有「换成体积不超过原成员的候选」这一条路，而 **convnext_small 与 k04 同体积 94.34**，
这正是 G1/G2/G4 能进来的唯一缝隙（w02→G3 是 167.04→169，也基本持平）。

已知限制（必须写进结论）：
- **s04 没有 valid 概率**（它是 22k 之后才进的队），这里用 k01 的概率替它做近似，
  体积仍按 s04 的 58.01 记。⇒ c1/c3/c5/c10 的绝对数不可信，只看**相对变化**。
- 859 study 上做逐类选择本身有乐观偏差 ⇒ 下面另给 5 折交叉验证的「每折增益是否都为正」。
"""
from __future__ import annotations

import numpy as np
from pathlib import Path

OLD = Path("tmp/fb_118a/server/npz/valid_tta.npz")
NEW = Path("tmp/_fb_g4/g4_npz_20261109/results")

# fp16 体积（MiB）—— 与 ops/run_emit_night3.sh 打印的成员清单一致
VOL = {
    "g04_densenet201_320_e10_s42_full": 34.55,
    "i05_efficientnetv2s_full_e6_grouped_hflip_s7": 38.51,
    "k01_convnext_t_320_e25_s7_full": 53.08,
    "k04_convnext_s_320_e25_s42_full": 94.34,
    "m02_convnext_t_ssl_320_e10_s42_full": 53.08,
    "s04_maxvit224_e12_s999": 58.01,
    "t02_efficientnetv2s_full_e8_grouped_hflip_s7": 38.51,
    "w02_convnextbase_full_e10_grouped_hflip_s7": 167.04,
    "G1": 94.34, "G2": 94.34, "G4": 94.34,   # convnext_small @512
    "G3": 169.00,                              # convnext_base @512
}
BUDGET = 500.0

# 现役逐类表（= ops/perclass_s04.json，78.06 那件的配置）
BASE_TABLE = {
    "c1": ["s04_maxvit224_e12_s999", "t02_efficientnetv2s_full_e8_grouped_hflip_s7",
           "w02_convnextbase_full_e10_grouped_hflip_s7"],
    "c2": ["g04_densenet201_320_e10_s42_full", "i05_efficientnetv2s_full_e6_grouped_hflip_s7"],
    "c3": ["g04_densenet201_320_e10_s42_full", "s04_maxvit224_e12_s999",
           "k04_convnext_s_320_e25_s42_full"],
    "c4": ["k04_convnext_s_320_e25_s42_full", "t02_efficientnetv2s_full_e8_grouped_hflip_s7",
           "w02_convnextbase_full_e10_grouped_hflip_s7"],
    "c5": ["g04_densenet201_320_e10_s42_full", "s04_maxvit224_e12_s999",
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
S04_AS = "k01_convnext_t_320_e25_s7_full"      # s04 的概率代理


def auc(y, p) -> float:
    pos, neg = y == 1, y == 0
    npos, nneg = int(pos.sum()), int(neg.sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p)); sp = p[order]
    i, r = 0, 1.0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (r + (r + (j - i))) / 2.0
        r += (j - i + 1); i = j + 1
    return float((ranks[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def load_all() -> tuple[dict, np.ndarray]:
    z = np.load(OLD, allow_pickle=True)
    probs = {k.split("__")[0]: z[k].astype(np.float64)
             for k in z.files if k.endswith("__probs")}
    labels, ids = None, z["study_ids"]
    for run in ("G1", "G2", "G3", "G4"):
        d = np.load(NEW / run / "val_pred.npz", allow_pickle=True)
        img, sidx = d["img_probs"].astype(np.float64), d["img_sidx"]
        n = len(d["study_ids"])
        agg, cnt = np.zeros((n, 10)), np.zeros(n)
        for i, s in enumerate(sidx):
            agg[s] += img[i]; cnt[s] += 1
        probs[run] = agg / np.maximum(cnt, 1.0)[:, None]
        labels = d["labels"].astype(np.float64)
        assert list(d["study_ids"]) == list(ids)
    probs["s04_maxvit224_e12_s999"] = probs[S04_AS]      # 代理
    return probs, labels


def fused(probs, names, c, y) -> float:
    return auc(y, np.mean([probs[n][:, c - 1] for n in names], axis=0))


def macro9(probs, table, Y, rows=None) -> float:
    vals = []
    for c in range(1, 10):
        key = f"c{c}"
        y = Y[:, c - 1]
        if rows is not None:
            y = y[rows]
            p = np.mean([probs[n][rows, c - 1] for n in table[key]], axis=0)
            vals.append(auc(y, p))
        else:
            vals.append(fused(probs, table[key], c, y))
    return float(np.mean(vals))


def union_vol(table) -> tuple[float, list]:
    members = sorted({m for v in table.values() for m in v})
    return sum(VOL[m] for m in members), members


def main() -> int:
    probs, Y = load_all()
    base_m, base_members = union_vol(BASE_TABLE)
    print(f"基线并集 {len(base_members)} 个成员，{base_m:.2f} MiB / 预算 {BUDGET}")
    m_base = macro9(probs, BASE_TABLE, Y)
    print(f"基线 macro9（s04 用 k01 代理）= {m_base:.6f}\n")

    # ---- 逐类 1:1 替换候选，按 Δ 排序 ----
    cands = []
    for c in range(1, 10):
        key = f"c{c}"
        y = Y[:, c - 1]
        cur = BASE_TABLE[key]
        b = fused(probs, cur, c, y)
        for i, old in enumerate(cur):
            for new in ("G1", "G2", "G3", "G4"):
                trial = list(cur); trial[i] = new
                v = fused(probs, trial, c, y)
                if v > b:
                    cands.append((v - b, key, old, new, i))
    cands.sort(reverse=True)
    print(f"逐类有正收益的替换 {len(cands)} 条，前 10：")
    for d, key, old, new, _ in cands[:10]:
        print(f"   {key}  {old[:34]:<34} → {new:<3}  Δ={d:+.4f}")

    # ---- 贪心接受：每次挑 Δ 最大且体积不超的替换（同一类同一位置只换一次）----
    table = {k: list(v) for k, v in BASE_TABLE.items()}
    used = set()
    for d, key, old, new, i in cands:
        if (key, i) in used:
            continue
        trial = {k: list(v) for k, v in table.items()}
        if trial[key][i] != old:
            continue
        trial[key][i] = new
        vol, _ = union_vol(trial)
        if vol > BUDGET:
            print(f"   [跳过] {key} {old[:24]}→{new} 会把体积推到 {vol:.2f} MiB")
            continue
        if macro9(probs, trial, Y) <= macro9(probs, table, Y):
            continue
        table = trial
        used.add((key, i))
    vol, members = union_vol(table)
    m_new = macro9(probs, table, Y)
    print(f"\n=== 结果 ===")
    print(f"体积 {vol:.2f} MiB（上限 {BUDGET}）  成员 {len(members)} 个：{members}")
    print(f"macro9 {m_base:.6f} → {m_new:.6f}   Δ = {m_new - m_base:+.6f}"
          f"（≈ {(m_new - m_base) * 100:+.2f} 线上分，同口径增量）")
    for k in BASE_TABLE:
        if table[k] != BASE_TABLE[k]:
            print(f"   {k}: {[m[:20] for m in BASE_TABLE[k]]}")
            print(f"      → {[m[:20] for m in table[k]]}")

    # ---- 5 折交叉验证：这个 Δ 是不是稳的 ----
    rng = np.random.default_rng(0)
    folds = np.array_split(rng.permutation(len(Y)), 5)
    gains = []
    for f, rows in enumerate(folds):
        a = macro9(probs, BASE_TABLE, Y, rows)
        b = macro9(probs, table, Y, rows)
        gains.append(b - a)
        print(f"   fold{f}: 基线 {a:.6f} → 新表 {b:.6f}  Δ={b - a:+.6f}")
    gains = np.array(gains)
    print(f"\n5 折：Δ 均值 {gains.mean():+.6f}，为正 {int((gains > 0).sum())}/5，"
          f"min {gains.min():+.6f}  max {gains.max():+.6f}")
    print("（若为正 <5/5，说明有一部分是 859 study 上的选择偏差，不能全信）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
