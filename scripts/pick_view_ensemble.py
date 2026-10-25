"""scripts/pick_view_ensemble.py — 体位条件化的逐类选成员（口径类改动，零训练）

为什么加这一层：我们上一版已经在做「每个类各自挑成员」（+0.006）。但一份成员选择
要同时服务两个差异极大的子群：

    无PA（AP / 侧位）  AUC ~0.77     valid 62.5%，**test 74.8%**
    含PA（PA + 其他）  AUC ~0.877    valid 37.5%

差 0.11 个 AUC。用一把尺子同时挑，等于两边都不最优。

这一版把选择维度变成 **(类, 体位组) → 各自的成员子集**：
推理时按**每个 study 自己的 ViewPosition** 路由到对应子集 —— 逐 study 独立，
不跨 study 聚合，符合「每个 study 独立预测」的规则。

合规说明（写进 report，便于审计）：
  · ViewPosition 是官方给定的输入元数据，不是标签，也不是测试集统计量；
  · 这份元数据只在**推理期**用于路由，**完全不参与训练**（没有 resample、没有加权）；
  · 成员子集的挑选只用 official valid 的标签，test 标签从未接触。

输入（都是 collect_member_probs.py 的产物，TTA 版不用 —— 已实测 −0.00371）：
  --valid-npz  --test-npz

输出：
  <out-dir>/submission_best.csv    可直接提交
  <out-dir>/pick_report.json       逐 (类, 体位组) 的选择、三口径、并集体积、验收点

跑法见 experiments/batch_20261109_a/run_decide.sh
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NUM_CLASSES = 10
BUDGET_MB = 500.0
# 逐类提升门槛：低于这个不动提交（避免为噪声改组成）
MIN_PERCLASS_GAIN = 0.0005
# 体位条件化再往上加的门槛：同样不许为噪声改
MIN_VIEW_GAIN = 0.0005
# 上一批的最优子集与三口径（唯一一个「已知答案」的检查）
GATE_MEMBERS = ("g04_densenet201_320_e10_s42_full",
                "k01_convnext_t_320_e25_s7_full",
                "k04_convnext_s_320_e25_s42_full",
                "m02_convnext_t_ssl_320_e10_s42_full",
                "i05_efficientnetv2s_full_e6_grouped_hflip_s7")
GATE_EXPECT = {"auc_all": 0.81514, "auc_nopa": 0.76812, "mb": 273.56}
GATE_TOL = 2e-4
ONLINE_OFFSET = 4.70      # online = local*100 - 4.70（0.82208 -> 77.51 这一个干净点）


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------
# AUC —— 与 scripts/search_ensemble_clean.py 同口径（平均秩 + n1/n0 公式）。
# 不 import 它是因为 scripts/ 不是包；等价性由下面的 0.81514 复现验收点证明。
# --------------------------------------------------------------------------
def _rankdata(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    xs = x[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def auc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(np.asarray(y).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rankdata(s)
    return float((r[np.asarray(y) == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def macro(probs: np.ndarray, labels: np.ndarray, rows: np.ndarray | None = None) -> float:
    p = probs if rows is None else probs[rows]
    y = labels if rows is None else labels[rows]
    v = [auc(y[:, c], p[:, c]) for c in range(NUM_CLASSES)]
    v = [x for x in v if not math.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


# --------------------------------------------------------------------------
def load_npz(path: Path):
    """读 collect 产物 → (run_ids, P(M,N,10), sizes(M,))"""
    if path is None or not Path(path).exists():
        return [], None, np.zeros(0)
    d = np.load(path, allow_pickle=True)
    ids = sorted(k[:-len("__probs")] for k in d.files if k.endswith("__probs"))
    if not ids:
        return [], None, np.zeros(0)
    sizes = [float(json.loads(str(d[f"{rid}__meta"]))["fp16_mb"]) for rid in ids]
    P = np.stack([np.asarray(d[f"{rid}__probs"], dtype=np.float64) for rid in ids])
    return ids, P, np.asarray(sizes)


def view_groups(csv_path: Path) -> dict:
    """study → 是否「含 PA」。与 search_ensemble_clean.py 同口径：'PA' in ViewPosition 集合。"""
    import pandas as pd
    df = pd.read_csv(csv_path, dtype=str)
    g = df.groupby("Study_id").ViewPosition.apply(
        lambda s: set(str(v) for v in s.dropna())).to_dict()
    return {k: ("PA" in v) for k, v in g.items()}


def size_of(members, sizes):
    return float(sum(sizes[j] for j in members))


def best_subset_on_rows(P, labels, member_idx, rows, c):
    """在这个成员集合的所有非空子集里，为类 c 在 rows 这些 study 上找 AUC 最高的子集。"""
    n = len(member_idx)
    best, best_sel = -1.0, None
    for sm in range(1, 1 << n):
        sel = [member_idx[k] for k in range(n) if (sm >> k) & 1]
        a = auc(labels[rows, c], P[sel][:, rows, c].mean(axis=0))
        if a > best:
            best, best_sel = a, sel
    return best_sel, best


def perclass_on_rows(P, labels, member_idx, rows):
    """逐类（单一体位组内）挑子集。返回 (每类子集, 每类 AUC)。"""
    idx, a = [], []
    for c in range(NUM_CLASSES):
        sel, val = best_subset_on_rows(P, labels, member_idx, rows, c)
        idx.append(sel)
        a.append(val)
    return idx, a


def routed_probs(P, per_group_idx, groups, n):
    """把 (类, 组) 的子集拼成一份 (N,10) 概率：每个 study 用它所属组的子集。"""
    out = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    for g in (0, 1):
        rows = np.where(groups == g)[0]
        if len(rows) == 0:
            continue
        for c in range(NUM_CLASSES):
            sel = per_group_idx[g][c]
            out[rows, c] = P[sel][:, rows, c].mean(axis=0)
    return out


def routed_macro(P, labels, per_group_idx, groups, n):
    return macro(routed_probs(P, per_group_idx, groups, n), labels)


def main() -> int:
    ap = argparse.ArgumentParser(description="体位条件化的逐类选成员")
    ap.add_argument("--run-ids-file", required=True)
    ap.add_argument("--valid-npz", required=True)
    ap.add_argument("--test-npz", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--budget-mb", type=float, default=BUDGET_MB)
    ap.add_argument("--skip-gate", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    want = [ln.strip() for ln in Path(args.run_ids_file).read_text(
        encoding="utf-8").splitlines()]
    want = [x for x in want if x and not x.startswith("#")]

    log("=" * 88)
    log(f"PICK-VIEW  候选 {len(want)}  预算 {args.budget_mb} MB（fp16，按并集算）")
    log("=" * 88)

    v_ids, Pv, sizes_v = load_npz(Path(args.valid_npz))
    t_ids, Pt, _ = load_npz(Path(args.test_npz))
    if not v_ids or not t_ids:
        log("[FAIL] valid 或 test 的概率 npz 是空的 —— 先跑 collect_member_probs.py")
        return 2

    ids = [r for r in v_ids if r in set(t_ids)]
    drop = [r for r in v_ids if r not in t_ids]
    if drop:
        log(f"⚠️ 没有 test 概率，不参与决策：{drop}")
    if want:
        wanted = set(want)
        not_listed = [r for r in ids if r not in wanted]
        if not_listed:
            log(f"⚠️ npz 里有但清单没列，已排除：{not_listed}")
        absent = [r for r in want if r not in v_ids]
        if absent:
            log(f"⚠️ 清单里有但没有概率：{absent}")
        ids = [r for r in ids if r in wanted]
    if len(ids) < 2:
        log("[FAIL] 可用成员不足 2 个")
        return 2

    Pv = np.stack([Pv[v_ids.index(r)] for r in ids])
    Pt = np.stack([Pt[t_ids.index(r)] for r in ids])
    sizes = np.asarray([sizes_v[v_ids.index(r)] for r in ids], dtype=np.float64)

    # ---------------- 标签与体位 ----------------
    from src.dataset import load_label_map
    valid_csv = data_dir / "cxr_first" / "valid.csv"
    test_csv = data_dir / "cxr_first" / "test.csv"
    lm = load_label_map(valid_csv)
    v_study = [str(s) for s in np.load(args.valid_npz, allow_pickle=True)["study_ids"]]
    miss = [s for s in v_study if s not in lm]
    if miss:
        log(f"[FAIL] {len(miss)} 个 valid study 没有标签，例如 {miss[:3]}")
        return 2
    labels = np.stack([lm[s] for s in v_study]).astype(np.float32)

    vg = view_groups(valid_csv)
    groups = np.array([1 if vg.get(s, False) else 0 for s in v_study])   # 1=含PA
    rows_nopa, rows_hapa = np.where(groups == 0)[0], np.where(groups == 1)[0]
    log(f"valid {len(v_study)} study：无PA {len(rows_nopa)} "
        f"({len(rows_nopa)/len(v_study)*100:.1f}%)，含PA {len(rows_hapa)}")

    tg = view_groups(test_csv)
    t_study = [str(s) for s in np.load(args.test_npz, allow_pickle=True)["study_ids"]]
    t_groups = np.array([1 if tg.get(s, False) else 0 for s in t_study])
    log(f"test  {len(t_study)} study：无PA {int((t_groups==0).sum())} "
        f"({(t_groups==0).mean()*100:.1f}%)，含PA {int((t_groups==1).sum())} "
        f"← 路由按这个来")

    # ---------------- 复现验收点 ----------------
    gate = {"skipped": bool(args.skip_gate)}
    if not args.skip_gate:
        lack = [r for r in GATE_MEMBERS if r not in ids]
        if lack:
            log(f"[FAIL] 复现验收点缺成员：{lack}")
            return 2
        sel = [ids.index(r) for r in GATE_MEMBERS]
        avg = Pv[sel].mean(axis=0)
        got = {"auc_all": macro(avg, labels),
               "auc_nopa": macro(avg, labels, rows_nopa),
               "mb": size_of(sel, sizes)}
        ok = (abs(got["auc_all"] - GATE_EXPECT["auc_all"]) < GATE_TOL
              and abs(got["auc_nopa"] - GATE_EXPECT["auc_nopa"]) < GATE_TOL
              and abs(got["mb"] - GATE_EXPECT["mb"]) < 0.05)
        log("")
        log("【复现验收点】{i05,g04,k01,k04,m02}")
        log(f"  全体 {got['auc_all']:.5f}（期望 {GATE_EXPECT['auc_all']}）  "
            f"无PA {got['auc_nopa']:.5f}（期望 {GATE_EXPECT['auc_nopa']}）  "
            f"{got['mb']:.2f} MB（期望 {GATE_EXPECT['mb']}）")
        gate.update({"got": got, "expect": GATE_EXPECT, "passed": bool(ok)})
        if not ok:
            log("[FAIL] 复现不出来 —— 口径和上一批不一致，先查错，别往下走")
            (out_dir / "pick_report.json").write_text(
                json.dumps({"gate": gate}, ensure_ascii=False, indent=2), encoding="utf-8")
            return 3
        log("  ✅ 复现通过（AUC 口径可信）")

    # ---------------- 单模三口径 ----------------
    log("")
    log(f"{'run_id':<46}{'全体':>8}{'无PA':>8}{'含PA':>8}{'fp16MB':>8}")
    for i, rid in enumerate(ids):
        log(f"{rid:<46}{macro(Pv[i], labels):>8.4f}"
            f"{macro(Pv[i], labels, rows_nopa):>8.4f}"
            f"{macro(Pv[i], labels, rows_hapa):>8.4f}{sizes[i]:>8.1f}")

    # ---------------- 阶段 1：不做体位条件（复现上一版） ----------------
    all_rows = np.arange(len(v_study))
    pc_idx, pc_auc = perclass_on_rows(Pv, labels, list(range(len(ids))), all_rows)
    # 注意：这里允许从全部成员里挑 —— 但并集可能超预算，下面统一用贪心收紧
    cand = sorted({j for sel in pc_idx for j in sel})
    base_noroute = float(np.mean([x for x in pc_auc if not math.isnan(x)]))
    log("")
    log(f"【不做体位条件】逐类选成员（全部成员作候选）→ macro {base_noroute:.5f}，"
        f"并集 {len(cand)} 个 / {size_of(cand, sizes):.1f} MB")
    if size_of(cand, sizes) > args.budget_mb:
        log(f"  ⚠️ 超预算，按「每 MB 边际提升」贪心收紧")
        cur = []
        for _ in range(len(cand)):
            best_add, best_val = None, -1.0
            for j in cand:
                if j in cur:
                    continue
                if size_of(cur + [j], sizes) > args.budget_mb:
                    continue
                _, a = perclass_on_rows(Pv, labels, cur + [j], all_rows)
                v = float(np.mean([x for x in a if not math.isnan(x)]))
                if v > best_val:
                    best_add, best_val = j, v
            if best_add is None:
                break
            cur = cur + [best_add]
        cand = cur
        pc_idx, pc_auc = perclass_on_rows(Pv, labels, cand, all_rows)
        base_noroute = float(np.mean([x for x in pc_auc if not math.isnan(x)]))
        log(f"  → 收紧后 {len(cand)} 个 / {size_of(cand, sizes):.1f} MB，macro {base_noroute:.5f}")

    base = {
        "auc_all": base_noroute,
        "auc_nopa": macro(routed_probs(Pv, [pc_idx, pc_idx], groups, len(v_study)),
                          labels, rows_nopa),
        "auc_hapa": macro(routed_probs(Pv, [pc_idx, pc_idx], groups, len(v_study)),
                          labels, rows_hapa),
        "members": [ids[j] for j in cand],
        "mb": size_of(cand, sizes),
    }

    # ---------------- 阶段 2：体位条件化 ----------------
    log("")
    log("【体位条件化】每 (类, 体位组) 各自选成员")
    member_set = list(cand)
    per_group_idx = [perclass_on_rows(Pv, labels, member_set, rows_nopa)[0],
                     perclass_on_rows(Pv, labels, member_set, rows_hapa)[0]]
    cur_macro = routed_macro(Pv, labels, per_group_idx, groups, len(v_study))
    log(f"  起点（沿用上面并集，逐 (类,组) 重挑）→ {cur_macro:.5f}")

    rounds = 0
    while rounds < len(ids):
        rounds += 1
        best_add, best_val, best_mb = None, cur_macro + MIN_VIEW_GAIN, None
        for j in range(len(ids)):
            if j in member_set:
                continue
            mb = size_of(member_set + [j], sizes)
            if mb > args.budget_mb:
                continue
            trial = member_set + [j]
            gi = [perclass_on_rows(Pv, labels, trial, rows_nopa)[0],
                  perclass_on_rows(Pv, labels, trial, rows_hapa)[0]]
            v = routed_macro(Pv, labels, gi, groups, len(v_study))
            if v > best_val:
                best_add, best_val, best_mb = j, v, mb
        if best_add is None:
            break
        member_set = member_set + [best_add]
        per_group_idx = [perclass_on_rows(Pv, labels, member_set, rows_nopa)[0],
                         perclass_on_rows(Pv, labels, member_set, rows_hapa)[0]]
        cur_macro = best_val
        log(f"  第 {rounds} 轮：加入 {ids[best_add]} → {cur_macro:.5f}"
            f"（并集 {best_mb:.1f} MB）")

    view_uc = routed_probs(Pv, per_group_idx, groups, len(v_study))
    view_res = {"auc_all": cur_macro,
                "auc_nopa": macro(view_uc, labels, rows_nopa),
                "auc_hapa": macro(view_uc, labels, rows_hapa),
                "mb": size_of(member_set, sizes),
                "members": [ids[j] for j in member_set]}

    log("")
    log("【对比】")
    log(f"  不做体位条件（上一版做法）  {base['auc_all']:.5f}  "
        f"无PA {base['auc_nopa']:.5f}  含PA {base['auc_hapa']:.5f}  {base['mb']:.1f} MB")
    log(f"  **体位条件化（本版）**      {view_res['auc_all']:.5f}  "
        f"无PA {view_res['auc_nopa']:.5f}  含PA {view_res['auc_hapa']:.5f}  "
        f"{view_res['mb']:.1f} MB")
    gain = view_res["auc_all"] - base["auc_all"]
    log(f"  Δ = {gain:+.5f}（门槛 {MIN_VIEW_GAIN}）")

    adopt_view = gain >= MIN_VIEW_GAIN
    if adopt_view:
        log(f"  ✅ 体位条件化赚到 {gain:+.5f}，采用")
    else:
        log(f"  ❌ 只赚 {gain:+.5f} < {MIN_VIEW_GAIN}，不采用（不为噪声改提交）")

    # ---------------- 逐格明细 ----------------
    log("")
    log("【逐 (类, 体位组) 明细】（采用体位条件化时生效）")
    grid = {}
    for gi, gname in ((0, "无PA"), (1, "含PA")):
        rows = rows_nopa if gi == 0 else rows_hapa
        for c in range(NUM_CLASSES):
            sel = per_group_idx[gi][c]
            a = auc(labels[rows, c], Pv[sel][:, rows, c].mean(axis=0))
            grid[f"c{c+1}|{gname}"] = {"members": [ids[j] for j in sel],
                                       "auc": round(float(a), 4)}
            log(f"    c{c+1:<2} {gname:<4} AUC {a:.4f}  "
                f"{', '.join(ids[j].split('_')[0] for j in sel)}")

    # ---------------- 出提交文件 ----------------
    if adopt_view:
        used = sorted({j for g in per_group_idx for sel in g for j in sel})
        test_probs = np.zeros((len(t_study), NUM_CLASSES), dtype=np.float64)
        for gi in (0, 1):
            rows = np.where(t_groups == gi)[0]
            if len(rows) == 0:
                continue
            for c in range(NUM_CLASSES):
                sel = per_group_idx[gi][c]
                test_probs[rows, c] = Pt[sel][:, rows, c].mean(axis=0)
        adopted = "view_conditioned"
    else:
        used = cand
        test_probs = np.zeros((len(t_study), NUM_CLASSES), dtype=np.float64)
        for c in range(NUM_CLASSES):
            test_probs[:, c] = Pt[pc_idx[c]][:, :, c].mean(axis=0)
        adopted = "perclass"

    mb_used = size_of(used, sizes)
    final_macro = view_res["auc_all"] if adopt_view else base["auc_all"]

    import pandas as pd
    subj_of = {}
    if test_csv.exists():
        subj_of = pd.read_csv(test_csv, dtype=str).groupby(
            "Study_id").Subject_id.first().to_dict()
    else:
        log("⚠️ 找不到 test.csv，Subject_id 留空")

    probs = np.clip(test_probs, 0.0, 1.0)
    lines = ["Subject_id,Study_id,Predict_class,Probability"]
    for i, sid in enumerate(t_study):
        for c in range(NUM_CLASSES):
            lines.append(f"{subj_of.get(sid, '')},{sid},{c+1},{probs[i, c]:.6f}")
    csv_path = out_dir / "submission_best.csv"
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = {
        "gate": gate,
        "n_members": len(ids),
        "valid_no_pa_share": round(float(len(rows_nopa) / len(v_study)), 4),
        "test_no_pa_share": round(float((t_groups == 0).mean()), 4),
        "baseline_noroute": base,
        "view_conditioned": view_res,
        "delta": round(float(gain), 6),
        "adopted": adopted,
        "threshold": MIN_VIEW_GAIN,
        "grid": grid,
        "members_for_submission": [ids[j] for j in used],
        "mb_for_submission": round(mb_used, 2),
        "expect_online": round(final_macro * 100 - ONLINE_OFFSET, 2),
        "csv": str(csv_path),
        "csv_rows": len(t_study) * NUM_CLASSES,
        "test_studies": len(t_study),
        "compliance_note": ("ViewPosition 是官方给定的输入元数据，只在推理期用于逐 study 路由；"
                            "成员子集只用 official valid 的标签挑选；test 标签从未接触；"
                            "每个 study 独立预测，无跨 study 聚合。"),
    }
    (out_dir / "pick_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    log("")
    log("=" * 88)
    log(f"采用方案 = {adopted}")
    log(f"部署并集 {len(used)} 个成员，fp16 {mb_used:.1f} MB（上限 {args.budget_mb}）")
    log(f"valid 全体 {final_macro:.5f}  预估线上 {report['expect_online']}")
    log(f"已写 {csv_path}（{report['csv_rows']} 行 = {len(t_study)} study × {NUM_CLASSES}）")
    log(f"已写 {out_dir / 'pick_report.json'}")
    log("⚠️ 延迟必须在 T4 上实测（单图 batch=1 均值 < 100ms）")
    log("=" * 88)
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
