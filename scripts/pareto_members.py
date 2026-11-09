"""帕累托前沿：成员子集 → (valid macro9, A100 端到端耗时)，找「过 100 ms 线」的最高分。

上下两个约束都要命：
- 7 员 78.06 那件端到端 164 ms（A100），不认定；
- 但只交 1 员只有 ≈76 分。中间这一段（几员、多少分）以前从没人算过。

原料：
  tmp/fb_118a/server/npz/valid_tta.npz   7 个现役成员的 valid study 级概率（859 study）
  逐成员 A100 前向耗时来自 REPORTS/REPORT_latency_A100_measured.md（batch=1, fp16）
  解码耗时：现役写法 30.6 ms/张；draft('L',(320,320)) 16.4 ms/张（已实测）
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

NPZ = Path("tmp/fb_118a/server/npz/valid_tta.npz")
# A100 实测前向（ms, batch=1, fp16）；s04 无 valid 概率，不纳入本表
FWD = {
    "k01_convnext_t_320_e25_s7_full": 10.78,
    "m02_convnext_t_ssl_320_e10_s42_full": 9.19,
    "k04_convnext_s_320_e25_s42_full": 13.98,
    "t02_efficientnetv2s_full_e8_grouped_hflip_s7": 20.80,
    "i05_efficientnetv2s_full_e6_grouped_hflip_s7": 21.15,
    "g04_densenet201_320_e10_s42_full": 28.20,
    "w02_convnextbase_full_e10_grouped_hflip_s7": 14.37,
}
DECODE_NOW, DECODE_DRAFT = 30.6, 16.4
BUDGET = 100.0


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


def main() -> int:
    z = np.load(NPZ, allow_pickle=True)
    probs = {k.split("__")[0]: z[k].astype(np.float64) for k in z.files if k.endswith("__probs")}
    names = [n for n in FWD if n in probs]
    print(f"可用成员 {len(names)} 个（都有 valid 概率 + 实测耗时）")
    # 标签：用 G1 npz 的 labels（同 859 study、同顺序，已核对过）
    g = np.load("tmp/_fb_g4/g4_npz_20261109/results/G1/val_pred.npz", allow_pickle=True)
    Y = g["labels"].astype(np.float64)
    assert list(g["study_ids"]) == list(z["study_ids"])

    rows = []
    for k in range(1, len(names) + 1):
        for combo in itertools.combinations(names, k):
            fwd = sum(FWD[n] for n in combo)
            vals = []
            for c in range(1, 10):
                p = np.mean([probs[n][:, c - 1] for n in combo], axis=0)
                vals.append(auc(Y[:, c - 1], p))
            m9 = float(np.mean(vals))
            rows.append({"members": list(combo), "macro9": m9, "fwd_ms": fwd,
                         "e2e_now": fwd + DECODE_NOW, "e2e_draft": fwd + DECODE_DRAFT})

    rows.sort(key=lambda r: r["macro9"], reverse=True)
    ok_now = [r for r in rows if r["e2e_now"] <= BUDGET]
    ok_draft = [r for r in rows if r["e2e_draft"] <= BUDGET]

    def short(r):
        return "+".join(n.split("_")[0] for n in r["members"])

    print(f"\n=== 全部 {len(rows)} 个子集 ===")
    print(f"端到端 ≤100 ms（现役解码 30.6）：{len(ok_now)} 个；"
          f"（draft 解码 16.4）：{len(ok_draft)} 个")
    for tag, pool in (("现役解码 30.6", ok_now), ("draft 解码 16.4", ok_draft)):
        if not pool:
            print(f"\n-- {tag}：无可行组合")
            continue
        print(f"\n-- {tag}：可行组合按分数降序（前 6）--")
        for r in pool[:6]:
            print(f"   {short(r):<26} macro9={r['macro9']:.6f}  前向 {r['fwd_ms']:5.2f}ms  "
                  f"端到端 {r['e2e_now'] if tag.startswith('现役') else r['e2e_draft']:5.1f}ms")

    print("\n=== 对照 ===")
    full = max(rows, key=lambda r: len(r["members"]))
    print(f"   全 7 员             macro9={full['macro9']:.6f}  端到端 {full['e2e_now']:.1f}ms  ❌ 不认定")
    for k in (1, 2, 3, 4):
        sub = [r for r in rows if len(r["members"]) == k]
        best = max(sub, key=lambda r: r["macro9"])
        print(f"   最好的 {k} 员       macro9={best['macro9']:.6f}  端到端 {best['e2e_now']:.1f}ms  "
              f"（{short(best)}）")

    out = Path("ops/pareto_members.json")
    out.write_text(json.dumps({"budget_ms": BUDGET, "decode_now": DECODE_NOW,
                               "decode_draft": DECODE_DRAFT,
                               "top_ok_now": ok_now[:10], "top_ok_draft": ok_draft[:10],
                               "all": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
