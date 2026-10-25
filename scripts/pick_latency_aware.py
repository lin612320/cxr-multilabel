#!/usr/bin/env python3
"""scripts/pick_latency_aware.py — 在**延迟预算**下选最终集成的成员子集。

为什么需要它
------------
官方第 7 条：单图端到端延迟 ≤ 100 ms（主办方硬件，batch=1 串行）。
我们的 7 成员集成在 A100 上实测 102.6 ms，按 ×3.5 折算到 T4 约 359 ms —— 超 3.6 倍。
分数再高，过不了这条线就是白搭。所以「挑成员」的目标函数必须从
「体积 ≤ 500MB 下最大 AUC」改成「**延迟 ≤ 100ms** 下最大 AUC」。

和 pick_final_ensemble.py 的关系
--------------------------------
* AUC 定义、逐类子集搜索、CSV 拼装**全部 import 它**，不另写一份 —— 两套 AUC
  实现是这类离线脚本最容易腐烂的地方。
* 唯一的差别是约束从「MB」换成「ms」，以及多了 `pre_once`（预处理只做一次）。

延迟怎么算
----------
`ops/measure_latency.py` 给的 `per_member[].fwd.mean` 是纯前向；`pre.mean` 是取图+
预处理。真实部署里**一张图只预处理一次**，喂给所有成员，所以：

    est_ms(N 个成员) = pre_once + Σ fwd_i        （A100 上）
    est_t4_ms        = est_ms × T4_FACTOR

`pre_once` 取所有成员 `pre.mean` 的中位数（它们做的是同一件事，取中位数抗离群）。
⚠️ 不要用 measure_latency 的 `sum_member_mean_ms` 当估算 —— 那是把预处理算了 N 遍，
会系统性高估。该脚本自己的 `ensemble.mean_ms` 是实测的，以它为准做验收。

用法
----
    python scripts/pick_latency_aware.py \\
        --valid-npz results/batch_x/_final/valid_probs.npz \\
        --test-npz  results/batch_x/_final/test_probs.npz \\
        --latency-json ops/latency_20261025.json \\
        --data-dir /path/to  \\.(含 cxr_first/) \\
        --out-dir results/batch_x/_latency \\
        --budget-ms 100

验收
----
脚本会把「当前 7 成员（不可行）」作为参照一行打出来，并检查它算出来的
`auc_all` 是否接近 0.82208 —— 差太多说明 npz 与线上提交不是同一批，先查错。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from pick_final_ensemble import (NUM_CLASSES, assemble, load_npz,  # noqa: E402
                                 macro, mask_members, perclass_on_set)

# 当前线上 77.51 那一版用的 7 个成员（作为参照与验收点）
CURRENT_MEMBERS = (
    "g04_densenet201_320_e10_s42_full",
    "i04_efficientnetv2s_full_e6_grouped_hflip_s42",
    "k01_convnext_t_320_e25_s7_full",
    "k04_convnext_s_320_e25_s42_full",
    "m02_convnext_t_ssl_320_e10_s42_full",
    "t02_efficientnetv2s_full_e8_grouped_hflip_s7",
    "v02_efficientnetv2m_full_e6_grouped_hflip_s42",
)
CURRENT_AUC = 0.82208      # 这 7 个成员逐类融合的官方 valid macro-AUC
GATE_TOL = 2e-3


def log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(msg.encode(enc, "replace").decode(enc, "replace"), flush=True)


# --------------------------------------------------------------------------
def load_latency(path: Path) -> tuple[dict[str, float], float, dict]:
    """读 measure_latency 的 json → ({run_id: 纯前向 ms}, pre_once ms, 原始报告)。"""
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = d.get("per_member") or []
    if not rows:
        raise ValueError(f"{path} 里没有 per_member —— 那个脚本跑失败了吗？")
    fwd: dict[str, float] = {}
    pres: list[float] = []
    sizes: set[int] = set()
    for r in rows:
        f = float(r["fwd"]["mean"])
        p = float(r["pre"]["mean"])
        fwd[str(r["run_id"])] = f
        pres.append(p)
        sizes.add(int(r.get("size", 0)))
    if len(sizes) > 1:
        # 不同输入尺寸混在一张表里，pre_once 就不止一个值了。当前全是 320，
        # 真出现混尺寸时必须显式告警，而不是静默取中位数。
        log(f"  ⚠️ 延迟表里混了多个输入尺寸 {sorted(sizes)}；"
            f"pre_once 取中位数，估算会偏乐观，建议按尺寸分组重测")
    pre_once = float(np.median(pres)) if pres else 0.0
    return fwd, pre_once, d


def subset_costs(n: int, fwd_ms: np.ndarray, pre_once: float,
                 factor: float) -> tuple[np.ndarray, np.ndarray]:
    """所有非空子集的 (估算 A100 ms, 估算 T4 ms)。"""
    masks = np.arange(1, 1 << n, dtype=np.int64)
    acc = np.zeros(len(masks), dtype=np.float64)
    for k in range(n):
        acc += ((masks >> k) & 1) * float(fwd_ms[k])
    a100 = pre_once + acc
    return masks, a100 * factor


def main() -> int:
    ap = argparse.ArgumentParser(description="延迟预算下选集成成员子集")
    ap.add_argument("--valid-npz", required=True, help="collect_member_probs 的 valid 产物")
    ap.add_argument("--test-npz", required=True, help="同一批的 test 产物")
    ap.add_argument("--latency-json", required=True, help="ops/measure_latency.py --out 的文件")
    ap.add_argument("--data-dir", required=True, help="含 cxr_first/ 的目录（拿 test.csv 的 Subject_id）")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--budget-ms", type=float, default=100.0, help="官方硬线")
    ap.add_argument("--safety", type=float, default=0.90,
                    help="预算安全系数：只用 budget×safety 以内的组合（默认 0.90 ⇒ 90ms）。"
                         "理由：T4_FACTOR 是 A100→T4 的经验折算，不是实测，必须留余量。")
    ap.add_argument("--t4-factor", type=float, default=3.5)
    ap.add_argument("--max-members", type=int, default=5,
                    help="候选并集最多几个成员（延迟约束下通常 2~4）")
    ap.add_argument("--top-sets", type=int, default=40,
                    help="进入逐类精搜的并集个数（按统一平均 AUC 预筛）")
    ap.add_argument("--exclude", nargs="+", default=None,
                    help="强制排除这些成员。当前唯一用途是踢掉 pad-aspect 成员"
                         "（p01/p02）：它们必须走 _fit_pad 预处理，而交付的 "
                         "code/utils.py 只有 direct-stretch 一条路，选进去会静默掉分。")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- 1. 延迟 ----------------
    log("=" * 92)
    log("PICK-LATENCY  延迟预算下选成员子集")
    log("=" * 92)
    fwd, pre_once, lat_report = load_latency(Path(args.latency_json))
    gpu = lat_report.get("gpu")
    budget_eff = args.budget_ms * args.safety
    log(f"  GPU(实测那台) {gpu}")
    log(f"  预处理一次 {pre_once:.2f} ms（取全表中位数）")
    log(f"  折算系数 A100→T4 ×{args.t4_factor}")
    log(f"  预算 {args.budget_ms:.0f} ms × 安全系数 {args.safety} = {budget_eff:.1f} ms")
    if args.exclude:
        log(f"  强制排除 {len(args.exclude)} 个成员：{sorted(args.exclude)}")

    # ---------------- 2. 概率 ----------------
    v_ids, P_v, _ = load_npz(Path(args.valid_npz))
    t_ids, P_t, _ = load_npz(Path(args.test_npz))
    if not v_ids or not t_ids:
        log("[FAIL] npz 读不到成员")
        return 2
    ids = [r for r in v_ids if r in set(t_ids) and r in fwd]
    miss_lat = [r for r in v_ids if r in set(t_ids) and r not in fwd]
    if miss_lat:
        log(f"  ⚠️ 这些成员没有延迟数据，无法参与：{miss_lat}")
    # 强制排除：目前唯一的用途是把 pad-aspect 成员踢出去。
    # 为什么必须能踢：`p01`/`p02` 是在「保长宽比 + 补黑边」的缓存上训练的，
    # 推理时也必须走 `_fit_pad` 那条预处理；而交付的 `submit/code/utils.py`
    # 只有 direct-stretch 一条路（训练期靠"不同缓存根"区分，推理期没有这个机制）。
    # 把一个 pad 成员选进部署集，等于给它喂错分辨率的输入 —— 不报错、只掉分。
    if args.exclude:
        ex = set(args.exclude)
        dropped = [r for r in ids if r in ex]
        ids = [r for r in ids if r not in ex]
        not_found = sorted(ex - set(dropped))
        if not_found:
            log(f"  ⚠️ --exclude 里这些成员本来就不在池子里：{not_found}")
        log(f"  已排除 {len(dropped)} 个：{sorted(dropped)}")
    if len(ids) < 2:
        log("[FAIL] 排除后可用成员不足 2 个")
        return 2
    # 反方向也要报：延迟表里有、概率表里没有的成员。2026-10-25 那一批就是
    # 踩了这个坑 —— 15 个成员都有延迟，但 npz 只来自 1107a 的 8 个，
    # 于是 c02(7.77ms)/w02(14.37ms) 这些又快又能打的成员**从来没进过候选池**，
    # 而日志只报了"缺延迟"的那 5 个，看起来像是池子已经满了。必须显式打出来。
    no_prob = [r for r in fwd if r not in set(v_ids)]
    if no_prob:
        log(f"  ⚠️ 延迟表里这 {len(no_prob)} 个成员**没有概率**，无法入池："
            f"{sorted(no_prob)}")
        log(f"     → 想拿到「15 成员口径」的最优解，要先给它们 collect 概率再重跑本脚本")
    if len(ids) < 2:
        log("[FAIL] 同时有概率和延迟的成员不足 2 个")
        return 2
    log(f"  可用成员 {len(ids)} 个")

    iv = {r: v_ids.index(r) for r in ids}
    it = {r: t_ids.index(r) for r in ids}
    Pv = np.stack([P_v[iv[r]] for r in ids])          # (M, N_valid, 10)
    Pt = np.stack([P_t[it[r]] for r in ids])
    fwd_ms = np.asarray([fwd[r] for r in ids], dtype=np.float64)

    for r, f in sorted(zip(ids, fwd_ms), key=lambda x: x[1]):
        log(f"    {r:<48} {f:7.2f} ms")

    # ---------------- 3. 真值 ----------------
    from src.dataset import load_label_map
    labels_map = load_label_map(data_dir / "cxr_first" / "valid.csv")
    d = np.load(args.valid_npz, allow_pickle=True)
    v_study = [str(s) for s in d["study_ids"]]
    zero = np.zeros(NUM_CLASSES, dtype=np.float32)
    labels = np.stack([labels_map.get(s, zero) for s in v_study])
    log(f"  官方 valid {len(v_study)} study")

    # ---------------- 4. 参照：当前 7 成员 ----------------
    log("")
    cur = [r for r in CURRENT_MEMBERS if r in iv]
    if len(cur) == len(CURRENT_MEMBERS):
        ci = [ids.index(r) for r in cur]
        cur_idx, cur_auc = perclass_on_set(Pv, labels, ci)
        cur_macro = float(np.mean([x for x in cur_auc if not math.isnan(x)]))
        cur_ms = pre_once + float(sum(fwd_ms[k] for k in ci))
        log(f"  参照（当前提交 7 成员）逐类融合 auc={cur_macro:.5f}  "
            f"A100 {cur_ms:.1f} ms  T4 估 {cur_ms * args.t4_factor:.0f} ms")
        if abs(cur_macro - CURRENT_AUC) > GATE_TOL:
            log(f"  [FAIL] 与记录的 {CURRENT_AUC} 差 {cur_macro - CURRENT_AUC:+.5f}，"
                f"超过容差 {GATE_TOL} —— npz 和线上提交不是同一批，先查错")
            return 3
        log(f"  [OK] 复现验收通过（Δ={cur_macro - CURRENT_AUC:+.5f}）")
    else:
        log(f"  ⚠️ npz 里缺当前成员 {sorted(set(CURRENT_MEMBERS) - set(iv))}，跳过验收")

    # ---------------- 5. 枚举可行子集 ----------------
    n = len(ids)
    masks, t4 = subset_costs(n, fwd_ms, pre_once, args.t4_factor)
    nbit = np.zeros(len(masks), dtype=np.int8)
    for k in range(n):
        nbit += ((masks >> k) & 1).astype(np.int8)
    ok = (t4 <= budget_eff + 1e-9) & (nbit <= args.max_members)
    log("")
    log(f"  子集总数 {len(masks)}  同时满足「T4 ≤ {budget_eff:.0f}ms 且 ≤{args.max_members} 成员」"
        f" 的 {int(ok.sum())} 个")
    if not ok.any():
        log("[FAIL] 没有可行子集 —— 单个最轻的成员就已经超预算了，只能缩小输入分辨率")
        return 4

    # ---------------- 6. 预筛：统一平均 AUC ----------------
    cand = [(int(mk), float(t)) for mk, t in zip(masks[ok], t4[ok])]
    scored = []
    for mk, t in cand:
        sel = [k for k in range(n) if (mk >> k) & 1]
        scored.append((macro(Pv[sel].mean(axis=0), labels), mk, t, sel))
    scored.sort(key=lambda x: -x[0])
    log(f"  预筛前 5（统一平均）：")
    for a, mk, t, sel in scored[:5]:
        log(f"    auc={a:.5f}  T4估 {t:6.1f} ms  {[ids[k] for k in sel]}")

    # ---------------- 7. 精搜：逐类子集 ----------------
    log("")
    log(f"  对前 {min(args.top_sets, len(scored))} 个可行并集做逐类精搜…")
    best = None
    for rank, (a0, mk, t, sel) in enumerate(scored[:args.top_sets], 1):
        # perclass_on_set 返回的 per_class_idx 是**全局成员下标**（看它的实现：
        # best_sub 取自 member_idx 映射后的值）。所以下面一律用 ids[k] 还原名字，
        # 不要用 best["members"][k] —— 那是 sel 内的位置，会错位。
        per_idx, per_auc = perclass_on_set(Pv, labels, sel)
        vals = [x for x in per_auc if not math.isnan(x)]
        m = float(np.mean(vals)) if vals else float("nan")
        if best is None or m > best["auc"]:
            best = {"auc": m, "mask": mk, "t4": t, "sel": sel,
                    "per_class_idx": per_idx, "per_class_auc": per_auc,
                    "members": [ids[k] for k in sel]}
        if rank <= 5:
            log(f"    #{rank:<3} 统一 {a0:.5f} → 逐类 {m:.5f}  "
                f"T4估 {t:6.1f} ms  n={len(sel)}")

    if best is None:
        log("[FAIL] 精搜没产生结果")
        return 5

    log("")
    log("=" * 92)
    log("最优可行方案")
    log("=" * 92)
    log(f"  成员 {len(best['members'])} 个：{best['members']}")
    log(f"  valid 逐类 macro-AUC {best['auc']:.5f}"
        + ((f"（比当前 7 成员的 {CURRENT_AUC} 低 {CURRENT_AUC - best['auc']:.5f}）")
           if abs(best['auc'] - CURRENT_AUC) > 1e-9 else ""))
    log(f"  估算 A100 {pre_once + float(sum(fwd_ms[k] for k in best['sel'])):.1f} ms  "
        f"T4 {best['t4']:.1f} ms（预算 {budget_eff:.0f}）")
    for c in range(NUM_CLASSES):
        got = [ids[k] for k in best["per_class_idx"][c]]
        log(f"    c{c + 1:<2} auc={best['per_class_auc'][c]:.4f}  {got}")

    # ---------------- 8. 出 CSV ----------------
    subj_of = {}
    tv = data_dir / "cxr_first" / "test.csv"
    if tv.exists():
        import csv as _csv
        with open(tv, "r", encoding="utf-8-sig", newline="") as fh:
            for row in _csv.DictReader(fh):
                subj_of.setdefault(str(row["Study_id"]), str(row["Subject_id"]))
    t_study = [str(s) for s in np.load(args.test_npz, allow_pickle=True)["study_ids"]]
    # per_class_idx 是全局成员下标，直接对着完整 Pt 用，无需再切子集
    fused = assemble(Pt, best["per_class_idx"])

    from src.submission import validate_submission, write_submission
    csv_path = out_dir / "submission_latency.csv"
    write_submission(csv_path, t_study, [subj_of.get(s, "") for s in t_study], fused)
    problems = validate_submission(csv_path, tv if tv.exists() else None)
    if problems:
        for p in problems:
            log("  [FAIL] " + p)
        return 6
    log(f"  -> {csv_path}  (格式校验通过)")

    (out_dir / "pick_latency_report.json").write_text(json.dumps({
        "budget_ms": args.budget_ms, "safety": args.safety,
        "excluded_members": sorted(args.exclude) if args.exclude else [],
        "deployable_note": ("pad-aspect 成员(p01/p02)被排除：交付的 code/utils.py "
                            "只实现了 direct-stretch 预处理，选进去等于喂错输入"),
        "budget_effective_ms": budget_eff, "t4_factor": args.t4_factor,
        "pre_once_ms": pre_once,
        "per_member_fwd_ms": {r: float(f) for r, f in zip(ids, fwd_ms)},
        "current_7": {"auc": CURRENT_AUC, "recorded": CURRENT_AUC},
        "chosen": {"members": best["members"], "auc": best["auc"],
                   "est_t4_ms": best["t4"],
                   "per_class_members": {
                       f"c{c + 1}": [ids[k] for k in best["per_class_idx"][c]]
                       for c in range(NUM_CLASSES)},
                   "per_class_auc": {f"c{c + 1}": float(best["per_class_auc"][c])
                                     for c in range(NUM_CLASSES)}},
        "top_feasible": [{"members": [ids[k] for k in sel], "auc_uniform": a,
                          "est_t4_ms": t} for a, mk, t, sel in scored[:20]],
        "csv": str(csv_path),
        "predict_cmd": ("python code/predict.py --data-root <数据根> --model-dir model "
                        "--out submission.csv --members " + " ".join(best["members"])),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"  -> {out_dir / 'pick_latency_report.json'}")
    log("")
    log("下一步：把 chosen.per_class_members 同步进 code/utils.py:PER_CLASS_MEMBERS，")
    log("        否则 predict.py 会按旧的 7 成员表去融合（成员不全就直接报错）。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc()
        log(f"[INTERNAL] pick_latency_aware.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(7)
