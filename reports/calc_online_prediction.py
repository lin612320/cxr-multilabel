#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""线上分数预测器：用已实测的「本地口径 → 线上」配对，给下午批候选打分。

只用项目内已核实的数字，每个数字都标注出处文件。
所有输出都是**估算**，不是官方分数。

用法：python reports/calc_online_prediction.py
"""
from __future__ import annotations

import math
import statistics as st

# ---------------------------------------------------------------- 校准数据
# (标签, 本地口径, 本地值, 线上, 出处)
CAL = [
    # 早期（10 类口径、fold-0 口径），只用来说明折扣的历史范围
    ("#2_单模型_SwinT384", "fold0", 0.796671, 73.80, "CURRENT_STATE.md §四"),
    ("#3_8模型集成",       "fold0", 0.805845, 75.37, "CURRENT_STATE.md §四"),
    ("#4_4模型集成",       "fold0", 0.817000, 76.48, "CURRENT_STATE.md §四"),
    # 近期（官方 valid 859 study 口径）
    ("77.72_逐类表底座",   "valid10", 0.8212526, 77.72, "ops/perclass_w02.json + BASE_78.08.md"),
    ("77.88_+smooth_a080", "valid10", 0.8212526 + 0.000822, 77.88, "BASE_78.08.md 行 7"),
    ("77.90_+blend065",    "valid10", 0.8212526 + 0.00114, 77.90, "BASE_78.08.md 行 8"),
    ("78.08_k01toS04",     "valid10", None, 78.08, "BASE_78.08.md 行 9（本地造不出来）"),
    ("逐类融合_per_class", "valid10", 0.822080, 77.51, "submit/code/predict.py:27"),
    ("七员统一mean",       "valid10", 0.816020, 77.55, "submit/code/predict.py:28"),
    # 2026-11-07 台账按上传字节更正：77.55 那件是 submission_P1.csv，local9=0.816844。
    # 旧文档写的「P0 / 0.814207」是另一个文件，别再混用。
    ("77.55_真件P1",       "valid9",  0.816844, 77.55, "tmp/_superagent_fb/ledger_online.md（按字节核）"),
]

# 融合轴：同一批 7 成员、只改融合规则 → 本地↑ 线上↓（反相关证据）
FUSION_AXIS = [
    ("候选17_逐类搜表+类内半权重", 0.0034, 77.37, "in-sample"),
    ("候选18_七成员全类等权",     0.0043, 77.47, "三折OOF"),
    ("候选20_50%原表+50%等权",    0.0032, 77.69, "三折OOF"),
]
# 成员轴：单模分差 → 线上（每个都用它**自己的前一件**为基准，不共用一个底座）
#   k01→s04 的底座是 77.90（台账按 CSV 字节更正），所以是 +0.18，不是 78.08−77.72=+0.36
MEMBER_AXIS = [
    ("1113a_同架构换seed",       0.0029, -0.09),
    ("altA_同架构换seed",       -0.0012,  0.00),
    ("m02->m01_同架构换seed",   -0.0084, -0.04),
    ("k01->i04_跨架构替最弱",    0.0060, -0.05),
    ("k01->s04e12_单模+0.0116",  0.0116,  0.18),
]
# 后处理轴：固定常数的转导/聚合
POST_AXIS = [
    ("subject平滑_a080", 0.000822, 77.88, 0.16),
    ("blend0.65+α0.85",  0.001140, 77.90, 0.02),
]


def discount(local: float, online: float, scale: float = 100.0) -> float:
    return local * scale - online


def main() -> None:
    print("=" * 78)
    print("A. 折扣（本地×100 − 线上）—— 同一口径内部是否稳定？")
    print("=" * 78)
    print(f"{'件':28s} {'口径':9s} {'本地':>9s} {'线上':>7s} {'折扣':>7s}")
    for tag, kind, loc, on, _src in CAL:
        if loc is None:
            print(f"{tag:28s} {kind:9s} {'造不出':>9s} {on:7.2f} {'—':>7s}")
            continue
        print(f"{tag:28s} {kind:9s} {loc:9.6f} {on:7.2f} {discount(loc, on):7.2f}")

    v10 = [(loc, on) for _t, k, loc, on, _s in CAL if k == "valid10" and loc is not None]
    ds = [discount(l, o) for l, o in v10]
    print(f"\nvalid10 口径内折扣：min={min(ds):.2f} max={max(ds):.2f} "
          f"跨度={max(ds) - min(ds):.2f} sd={st.pstdev(ds):.2f}")
    print("→ 折扣不稳定的部分，全部来自「融合规则」这一轴。\n")

    print("=" * 78)
    print("B. 本地到底有没有预测力？（三条轴分开看）")
    print("=" * 78)
    for name, rows in (("融合轴", FUSION_AXIS), ("成员轴", MEMBER_AXIS), ("后处理轴", POST_AXIS)):
        d_loc = [r[1] for r in rows]
        if name == "后处理轴":
            d_on = [r[3] for r in rows]
        elif name == "成员轴":
            d_on = [r[2] for r in rows]
        else:
            d_on = [r[2] - 77.71 for r in rows]
        if len(rows) >= 3:
            num = sum(a * b for a, b in zip(d_loc, d_on))
            den = math.sqrt(sum(a * a for a in d_loc) * sum(b * b for b in d_on))
            r = num / den if den else float("nan")
            tag = "（n=5，几乎全由最后一点撑起，不足以定论）" if name == "成员轴" else ""
            print(f"{name}: 本地Δ {['%+.4f' % x for x in d_loc]}")
            print(f"{'':6s} 线上Δ {['%+.2f' % x for x in d_on]}   r={r:+.2f} {tag}")
        else:
            print(f"{name}: 本地Δ {['%+.4f' % x for x in d_loc]} → 线上Δ {['%+.2f' % x for x in d_on]}")
    print("\n→ 融合轴 r<0：本地越「优化」，线上越差。成员轴看单模分差，不看本地融合Δ。\n")

    print("=" * 78)
    print("C. 2026-11-07 下午批候选的线上预测")
    print("=" * 78)
    # 三条证据线，只承认有正证据的机制：
    #   1) 固定常数平滑：一次实测 77.72→77.88，+0.16（1.95×）
    #   2) blend：在同底座上 +0.02（噪声级）
    #   3) 真成员替换：唯一锚点 k01(0.7916)→s04(0.8031)，单模 Δ=+0.0116 → 线上 +0.18
    #      折算：线上增益 ≈ 15.5 × 单模Δ（单点拟合，外推，误差极大）
    SMOOTH = (0.16, 0.10)
    BLEND = (0.02, 0.05)
    K_SWAP = 15.5   # 线上增益 / 单模Δ

    P0 = 77.55          # 纯 mean(7员)，已实测（记录 35190）
    C3_BASE = 77.90     # w02逐类表 + blend0.65 + α0.85，已实测（记录 31323）

    cands = [
        ("C1 纯mean（=P0，重交同一件）", P0, 0.03),
        ("C2 纯mean + 平滑α0.85",      P0 + SMOOTH[0], math.hypot(SMOOTH[1], 0.05)),
        ("C3 w02表+blend+α（复现77.90）", C3_BASE, 0.06),
        ("C4 C3 + 22k三员全过门",       C3_BASE + K_SWAP * 3 * 0.004,
         math.hypot(0.10, 0.10)),
        ("C5 C3 + 22k只过1个",          C3_BASE + K_SWAP * 0.004, math.hypot(0.10, 0.06)),
        ("C6 C3 + c8 新模",             C3_BASE + K_SWAP * 0.002, math.hypot(0.10, 0.05)),
        ("C7-35 C3+β0.35",             C3_BASE + 0.05, 0.18),
        ("C7-50 C3+β0.50",             C3_BASE + 0.03, 0.22),
        ("C7-65 C3+β0.65",             C3_BASE - 0.02, 0.28),
        ("BN重估 / 伪标签自训练", None, None),
    ]
    print(f"{'候选':26s} {'点估计':>7s} {'sd':>5s} {'约80%区间':>16s} {'P(≥78.08)':>10s}")
    for tag, mu, sd in cands:
        if mu is None:
            print(f"{tag:26s} {'—':>7s} {'—':>5s} {'规则 §5.4/§5.5 明令禁止':>16s} {'—':>10s}")
            continue
        lo, hi = mu - 1.28 * sd, mu + 1.28 * sd
        p = 0.5 * (1 - math.erf((78.08 - mu) / (sd * math.sqrt(2))))
        print(f"{tag:26s} {mu:7.2f} {sd:5.2f} [{lo:6.2f}, {hi:6.2f}] {p*100:9.1f}%")

    print("\nD. 批次最高分的期望（误差高度相关，不能当独立事件相乘）")
    cand_mus = [(mu, sd) for tag, mu, sd in cands if mu is not None]
    best_mu, best_sd = max(cand_mus, key=lambda x: x[0])

    def p_ge(target: float) -> float:
        return 0.5 * (1 - math.erf((target - best_mu) / (best_sd * math.sqrt(2))))

    # 极端情形一：完全相关 → 等于「最好的那一件自己过线」
    lo = p_ge(78.08)
    # 极端情形二：完全独立 → 二项/正态近似（乐观上界）
    hi = 1.0 - math.prod(1 - 0.5 * (1 - math.erf((78.08 - mu) / (sd * math.sqrt(2))))
                         for mu, sd in cand_mus)
    print(f"   最好的一件 = {best_mu:.2f} ± {best_sd:.2f}")
    print(f"   P(至少一件 ≥78.08)：完全相关 {100*lo:.0f}%  …  完全独立 {100*hi:.0f}%"
          f"  ⇒ 取 {100*(lo+hi)/2:.0f}% 上下")
    print(f"   同法 ≥77.90：{100*p_ge(77.90):.0f}% … "
          f"{100*(1 - math.prod(1 - 0.5*(1 - math.erf((77.90-mu)/(sd*math.sqrt(2)))) for mu, sd in cand_mus)):.0f}%")

    print("\nD2. 最脆弱的假设：换血增益系数 K_SWAP（只有一个锚点，纯外推）")
    print(f"   {'单模Δ':>8s} {'K=8':>8s} {'K=15.5':>9s} {'K=25':>8s}   （三员合计线上增量）")
    for d in (0.002, 0.004, 0.008):
        print(f"   {d:+8.3f} {8*3*d:+8.2f} {15.5*3*d:+9.2f} {25*3*d:+8.2f}")
    print("\nE. 要冲 78.5 / 79.0 需要什么（按线上 = 本地macro9×100 − 3.9 反推）")
    for target in (78.08, 78.5, 79.0):
        need9 = (target + 3.90) / 100
        print(f"   线上 {target:.2f} → 本地 valid macro9 ≥ {need9:.4f}"
              f"（比 P0 的 0.814207 高 {need9-0.814207:+.4f}）")
    print("\n注：以上全部是估算。线上分差 ≤0.05 在历史上出现过多次，属噪声级；"
          "推断量级 <0.1 的结论都不该当判据。")

    print("\n" + "=" * 78)
    print("G. 3.87 分落差的实际拆解（审计实测，tmp/_superagent_fb/AUDIT_gap.md）")
    print("=" * 78)
    UNW, REW = 0.814394, 0.794654      # 同一模型：未配平 vs 按 test 体位×图数配平
    GAP_COMP = (UNW - REW) * 100
    SE859, SE1414 = 0.95, 0.69
    SE_COMB = math.sqrt(SE859 ** 2 + SE1414 ** 2)
    print(f"   组成偏移：未配平 {UNW:.6f} → 配平后 {REW:.6f} = −{GAP_COMP:.2f} 分")
    print(f"   抽样噪声：SE(859)={SE859} SE(1414)={SE1414} 合并={SE_COMB:.2f} 分"
          f" → {GAP_COMP:.2f}/{SE_COMB:.2f} = {GAP_COMP/SE_COMB:.1f}σ")
    print(f"   流水线错配：≤0.15 分（预处理逐位相同、join 到 5e-7、fp16/int8 只值 0.01 分）")
    print(f"   合计 {GAP_COMP:.2f} + 1.6σ ≈ 3.9 分  ⇒ 落差解释完，不是 bug")
    print(f"\n   可用的换算（配平口径）：线上 = 100 × 配平macro9 − 2.0 ± 1.2")
    for t in (78.08, 78.50, 79.00):
        print(f"     目标 {t:.2f} → 配平后 macro9 ≥ {(t + 2.0) / 100:.4f}"
              f" → 未配平 ≈ {(t + 2.0) / 100 + (UNW - REW):.4f}")
    print(f"\n   尺子分辨力：绝对 ±0.0187 / 配对 0.005 / c1 单类 ±0.095")
    print(f"   线上分辨力：单成员改动 ±0.03(1σ) / ±0.05(2σ) ⇒ |Δonline|≤0.05 不算证据")
    print("\n" + "=" * 78)
    print("F. 饱和性检验：过去一个月的线上分布 vs 本地分布")
    print("=" * 78)
    ONLINE_HIST = [77.37, 77.47, 77.51, 77.55, 77.63, 77.67, 77.68, 77.69, 77.71, 77.88, 77.90, 78.08]
    print(f"   线上 n={len(ONLINE_HIST)}  min={min(ONLINE_HIST):.2f} max={max(ONLINE_HIST):.2f} "
          f"跨度={max(ONLINE_HIST)-min(ONLINE_HIST):.2f} sd={st.pstdev(ONLINE_HIST):.3f}")
    LOCAL_HIST = [0.796671, 0.805845, 0.816020, 0.816840, 0.817000, 0.821253, 0.822080, 0.822393]
    print(f"   本地 n={len(LOCAL_HIST)}  min={min(LOCAL_HIST):.4f} max={max(LOCAL_HIST):.4f} "
          f"跨度={(max(LOCAL_HIST)-min(LOCAL_HIST))*100:.2f} 分")
    print("   ⇒ 本地动态范围 2.6 分，只换来线上 0.7 分的差异；且融合轴上符号是反的。")
    print("   ⇒ 『换融合规则』这一整类动作的线上效应全部落在 ±0.2 噪声内；"
          "唯一突破过噪声的是『换一个明显更强的成员』（k01→s04，+0.18，相对 77.90 底座）。")


if __name__ == "__main__":
    main()
