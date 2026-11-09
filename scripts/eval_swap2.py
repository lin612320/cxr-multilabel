"""体积约束下的**成员级**替换搜索（上一版按"槽位"换是错的）。

上一版为什么一无所获：逐类表共享并集，把某一类的 w02 换成 G2 只会在并集里**新增** G2，
体积 484.04 → 578.38，直接超线。真正能平衡体积的做法是**整员替换**：
把 k04 从所有类里一次换掉（并集 −94.34 +94.34 = 不变），把 w02 整员换成 G3（−167.04 +169 = +2）。

可换成员（体积够大，换完不涨）只有 k04(94.34) 与 w02(167.04)；
先把 w02 换成更小的 G1/G2/G4（94.34）可腾出 72.7 MiB，这时才能再换 m02/s04 这类小成员。
搜索就是对「换哪些成员、各换成谁」做小规模全枚举 + 5 折交叉验证。
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

OLD = Path("tmp/fb_118a/server/npz/valid_tta.npz")
NEW = Path("tmp/_fb_g4/g4_npz_20261109/results")
BUDGET = 500.0

VOL = {
    "g04_densenet201_320_e10_s42_full": 34.55,
    "i05_efficientnetv2s_full_e6_grouped_hflip_s7": 38.51,
    "k01_convnext_t_320_e25_s7_full": 53.08,
    "k04_convnext_s_320_e25_s42_full": 94.34,
    "m02_convnext_t_ssl_320_e10_s42_full": 53.08,
    "s04_maxvit224_e12_s999": 58.01,
    "t02_efficientnetv2s_full_e8_grouped_hflip_s7": 38.51,
    "w02_convnextbase_full_e10_grouped_hflip_s7": 167.04,
    "G1": 94.34, "G2": 94.34, "G4": 94.34, "G3": 169.00,
}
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
S04_AS = "k01_convnext_t_320_e25_s7_full"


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


def load_all():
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
    probs["s04_maxvit224_e12_s999"] = probs[S04_AS]
    return probs, labels


def apply_map(table: dict, mapping: dict) -> dict:
    return {k: [mapping.get(m, m) for m in v] for k, v in table.items()}


def vol_of(table: dict) -> float:
    return sum(VOL[m] for m in {m for v in table.values() for m in v})


def macro9(probs, table, Y, rows=None) -> float:
    vals = []
    for c in range(1, 10):
        y = Y[:, c - 1]
        names = table[f"c{c}"]
        if rows is None:
            p = np.mean([probs[n][:, c - 1] for n in names], axis=0)
            vals.append(auc(y, p))
        else:
            p = np.mean([probs[n][rows, c - 1] for n in names], axis=0)
            vals.append(auc(y[rows], p))
    return float(np.mean(vals))


def main() -> int:
    probs, Y = load_all()
    m_base = macro9(probs, BASE_TABLE, Y)
    print(f"基线：成员 {sorted({m for v in BASE_TABLE.values() for m in v})}")
    print(f"      {vol_of(BASE_TABLE):.2f} MiB  macro9={m_base:.6f}（s04 用 k01 代理）\n")

    swappable = ["k04_convnext_s_320_e25_s42_full",
                 "w02_convnextbase_full_e10_grouped_hflip_s7",
                 "m02_convnext_t_ssl_320_e10_s42_full",
                 "s04_maxvit224_e12_s999"]
    gs = ["G1", "G2", "G3", "G4"]

    results = []
    for depth in (1, 2, 3):
        for olds in itertools.combinations(swappable, depth):
            for news in itertools.product(gs, repeat=depth):
                mapping = dict(zip(olds, news))
                if len(set(news)) != len(news):
                    continue
                tab = apply_map(BASE_TABLE, mapping)
                vol = vol_of(tab)
                if vol > BUDGET:
                    continue
                m = macro9(probs, tab, Y)
                results.append((m - m_base, m, vol, mapping, tab))
    results.sort(reverse=True, key=lambda t: t[0])
    print(f"通过体积约束的组合 {len(results)} 个；前 8：")
    for d, m, vol, mp, _ in results[:8]:
        short = {k.split("_")[0]: v for k, v in mp.items()}
        print(f"   Δ={d:+.6f}  macro9={m:.6f}  {vol:6.2f} MiB  {short}")

    if not results:
        print("\n没有任何组合通过体积约束。")
        return 0

    # ---- 对前 3 名做 5 折 CV，看增益是否稳定 ----
    rng = np.random.default_rng(0)
    folds = np.array_split(rng.permutation(len(Y)), 5)
    print("\n=== 5 折交叉验证（先看增量稳不稳，再谈出件）===")
    for d, m, vol, mp, tab in results[:3]:
        gains = []
        for rows in folds:
            a = macro9(probs, BASE_TABLE, Y, rows)
            b = macro9(probs, tab, Y, rows)
            gains.append(b - a)
        g = np.array(gains)
        short = {k.split("_")[0]: v for k, v in mp.items()}
        print(f"   {short}  全量Δ={d:+.6f}  CV均值={g.mean():+.6f}  "
              f"为正 {int((g > 0).sum())}/5  min={g.min():+.6f}")

    # ---- 落盘最好的那份逐类表（供出件）----
    best = results[0]
    out = {"_comment": "由 scripts/eval_swap2.py 生成：体积约束下的成员级替换搜索结果",
           "_baseline_macro9": m_base, "_new_macro9": best[1],
           "_delta_valid_macro9": best[0], "_volume_mib": best[2],
           "_mapping": best[3],
           "per_class_members": best[4]}
    p = Path("ops/perclass_g_search.json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写 {p}（候选，尚未 emit）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
