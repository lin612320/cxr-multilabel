"""算出三份配方的 valid macro9，并给出 X3 / X4 相对 78.06 那件的线上预估。

三份配方（同一口径，差分才有意义）：
  P0 = 现役 78.06 那件：ops/perclass_s04.json 的逐类成员表（7 员，c1/c3/c5/c10 里是 s04）
  P3 = X3：全类等权 [t02, g04, w02]
  P4 = X4：全类等权 [t02, g04, w02, s04]

口径与限制（必须跟着结论一起说）：
- study 级概率：6 个现役成员直接取 valid_tta.npz 的 study 级 probs；
  s04 用 img_probs 按 img_sidx 求均值（它的 npz 有 img 级）。
- **没有 blend(0.65)、没有 α(0.85) 平滑**：这两步在 study 级概率上无法重建
  （valid_tta.npz 只有聚合后的 study 级，没有 img 级；α 还需要 subject 映射）。
  所以 P0 的绝对 valid **不等于** 78.06 那件的真实 valid，但三份都用同一缺失口径，
  差分（P3−P0、P4−P0）是可用的估计；线上预估 = 78.06 + 100×Δ。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OLD = Path("tmp/fb_118a/server/npz/valid_tta.npz")
S04 = Path("tmp/_fb_x34/s04npz/results/batch_20261124_s/train/s04_maxvit224_e12_s999/val_pred.npz")
T02 = "t02_efficientnetv2s_full_e8_grouped_hflip_s7"
G04 = "g04_densenet201_320_e10_s42_full"
W02 = "w02_convnextbase_full_e10_grouped_hflip_s7"
S04N = "s04_maxvit224_e12_s999"
ANCHOR = 78.06          # 36361 实测线上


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


def load() -> tuple[dict, np.ndarray]:
    z = np.load(OLD, allow_pickle=True)
    probs = {k.split("__")[0]: z[k].astype(np.float64) for k in z.files if k.endswith("__probs")}
    ids = z["study_ids"]

    d = np.load(S04, allow_pickle=True)
    img, sidx = d["img_probs"].astype(np.float64), d["img_sidx"]
    n = len(d["study_ids"])
    agg, cnt = np.zeros((n, 10)), np.zeros(n)
    for i, s in enumerate(sidx):
        agg[s] += img[i]; cnt[s] += 1
    assert list(d["study_ids"]) == list(ids), "s04 与现役 npz 的 study 顺序不一致"
    probs[S04N] = agg / np.maximum(cnt, 1.0)[:, None]
    return probs, d["labels"].astype(np.float64)


def m9(probs, table, Y) -> tuple[float, list[float]]:
    vals = []
    for c in range(1, 10):
        names = table[f"c{c}"]
        p = np.mean([probs[n][:, c - 1] for n in names], axis=0)
        vals.append(auc(Y[:, c - 1], p))
    return float(np.mean(vals)), vals


def main() -> int:
    probs, Y = load()
    p0 = json.loads(Path("ops/perclass_s04.json").read_text(encoding="utf-8"))
    p0 = p0.get("per_class_members") or p0
    x3 = {f"c{c}": [T02, G04, W02] for c in range(1, 11)}
    x4 = {f"c{c}": [T02, G04, W02, S04N] for c in range(1, 11)}

    res = {}
    for tag, tb in (("P0_现役78.06", p0), ("P3_X3", x3), ("P4_X4", x4)):
        v, per = m9(probs, tb, Y)
        res[tag] = (v, per)
        print(f"{tag:<14} valid macro9 = {v:.6f}   "
              f"per_class(c1..c9) = {[round(x, 4) for x in per]}")
        print(f"{'':14} 成员 = {sorted({m for v in tb.values() for m in v})}")

    a = res["P0_现役78.06"][0]
    print("\n=== 相对 78.06 那件（同口径差分）===")
    for tag, anchor_name in (("P3_X3", "X3"), ("P4_X4", "X4")):
        v = res[tag][0]
        print(f"{anchor_name}: Δvalid = {v - a:+.6f}  ⇒ 线上预估 ≈ {ANCHOR + (v - a) * 100:+.2f} "
              f"= {ANCHOR + (v - a) * 100:.2f}")

    # 逐类差，看是哪几类在动
    print("\n=== 逐类差（相对 P0）===")
    for tag in ("P3_X3", "P4_X4"):
        print(f"{tag}: " + "  ".join(
            f"c{i+1}{res[tag][1][i] - res['P0_现役78.06'][1][i]:+.4f}" for i in range(9)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
