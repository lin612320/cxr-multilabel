"""scripts/pick_final_ensemble.py — 离线决定「最终提交用哪几个成员、每个类用哪几个」

为什么要有这一步：宏观 AUC 是**逐类算完再平均**。我们之前只在找「一个子集，
让 10 类的平均最高」；但没有任何规定禁止**每个类各自挑自己的最优子集** ——
只要部署的权重集合（并集）不超 500MB、延迟不超 100ms 就行。
这一步顺手还能验两件事：
  1. 上一批的最优子集能不能复现 0.81514（唯一一个「已知答案」的检查）
  2. hflip TTA 值不值那 2 倍前向时间

输入（全部由 scripts/collect_member_probs.py 产出）：
  --valid-npz / --valid-tta-npz / --test-npz / --test-tta-npz
输出：
  <out-dir>/pick_report.json      逐类选了哪些成员、各口径 AUC、并集与体积
  <out-dir>/submission_best.csv   可直接提交

纯 numpy，不加载任何模型。跑法示例见 experiments/batch_20261107_a/run_decide.sh
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

# 必须加这一行：脚本是用**绝对路径**被调用的，此时 sys.path[0] 是 <repo>/scripts，
# 而 cwd 不会自动进 sys.path —— 所以 `from src.dataset import ...` 会
# ModuleNotFoundError: No module named 'src'（2026-10-24 任务 3 就是这么炸的）。
# 兄弟脚本 collect_member_probs.py / search_ensemble_clean.py 都有这一行，这里漏了。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 刻意放在**模块顶层**而不是 main() 里：
# 这样 `--help` 也会真的执行这条 import，路径不对时冒烟立刻失败，
# 而不是等 35 分钟训练跑完、到决策那一步才炸。
from src.dataset import load_label_map  # noqa: E402

NUM_CLASSES = 10
BUDGET_MB = 500.0
# TTA 值不值 2 倍前向时间：至少要多赚 0.002，否则不换（延迟预算比这点 AUC 金贵）
MIN_TTA_GAIN = 0.002
# 允许「逐类选成员」带来的漂移：低于这个提升不换，避免为了噪声改提交
MIN_PERCLASS_GAIN = 0.0005
# 上一批（batch_20261106_a）的最优子集与它的官方 valid 三口径，用来做复现验收
GATE_MEMBERS = ("g04_densenet201_320_e10_s42_full",
                "k01_convnext_t_320_e25_s7_full",
                "k04_convnext_s_320_e25_s42_full",
                "m02_convnext_t_ssl_320_e10_s42_full",
                "i05_efficientnetv2s_full_e6_grouped_hflip_s7")
GATE_EXPECT = {"auc_all": 0.81514, "auc_nopa": 0.76812, "mb": 273.56}
GATE_TOL = 2e-4


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------
# AUC —— 与 scripts/search_ensemble_clean.py 的库逐行等价（同样的 rankdata、
# 同样的 n1/n0 公式）。这里不 import 它，因为 scripts/ 不是包；
# 等价性由下面的复现验收点（0.81514）来证明。
# --------------------------------------------------------------------------
def _rankdata(x: np.ndarray) -> np.ndarray:
    """平均秩（与 scipy.stats.rankdata 默认 method='average' 一致）。"""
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
    """读一份 collect 产物，返回 (run_ids, P(M,N,10) 或 None, sizes(M,))。"""
    if path is None or not Path(path).exists():
        return [], None, np.zeros(0)
    d = np.load(path, allow_pickle=True)
    ids = sorted(k[:-len("__probs")] for k in d.files if k.endswith("__probs"))
    if not ids:
        return [], None, np.zeros(0)
    sizes = [float(json.loads(str(d[f"{rid}__meta"]))["fp16_mb"]) for rid in ids]
    P = np.stack([np.asarray(d[f"{rid}__probs"], dtype=np.float64) for rid in ids])
    return ids, P, np.asarray(sizes)


def subset_table(n: int, sizes: np.ndarray, budget: float):
    """枚举所有非空子集，返回 (masks, mbs)，满足体积 ≤ budget。"""
    masks = np.arange(1, 1 << n, dtype=np.int64)
    mb = np.zeros(len(masks), dtype=np.float64)
    for k in range(n):
        bit = (masks >> k) & 1
        mb += bit * sizes[k]
    keep = mb <= budget + 1e-9
    return masks[keep], mb[keep]


def mask_members(mask: int, ids: list[str]) -> list[str]:
    return [rid for k, rid in enumerate(ids) if (mask >> k) & 1]


def best_single_subset(P: np.ndarray, labels: np.ndarray, ids: list[str],
                       sizes: np.ndarray, budget: float) -> dict:
    """找「一个子集，宏观 AUC 最高」—— 与 search_ensemble_clean 的主目标同义。"""
    n = len(ids)
    masks, mbs = subset_table(n, sizes, budget)
    best, best_mask = -1.0, 0
    for mk, mb in zip(masks, mbs):
        sel = [k for k in range(n) if (mk >> k) & 1]
        a = macro(P[sel].mean(axis=0), labels)
        if a > best:
            best, best_mask = a, int(mk)
    return {"auc_all": best, "mask": best_mask,
            "members": mask_members(best_mask, ids),
            "mb": float(sum(sizes[k] for k in range(n) if (best_mask >> k) & 1))}


def perclass_on_set(P: np.ndarray, labels: np.ndarray, member_idx: list[int]):
    """给定部署成员集合，逐类在它的所有子集里挑最优。
    返回 (每类最优子集的成员下标列表, 每类 AUC)。子集 ⊆ 集合 ⇒ 体积必然合规。"""
    sub_masks = np.arange(1, 1 << len(member_idx), dtype=np.int64)
    per_class_idx: list[list[int]] = []
    per_class_auc: list[float] = []
    for c in range(NUM_CLASSES):
        best, best_sub = -1.0, [member_idx[0]]
        for sm in sub_masks:
            sel = [member_idx[k] for k in range(len(member_idx)) if (sm >> k) & 1]
            a = auc(labels[:, c], P[sel, :, c].mean(axis=0))
            if a > best:
                best, best_sub = a, sel
        per_class_idx.append(best_sub)
        per_class_auc.append(best)
    return per_class_idx, per_class_auc


def perclass_macro(P: np.ndarray, labels: np.ndarray, member_idx: list[int]) -> float:
    _, v = perclass_on_set(P, labels, member_idx)
    v = [x for x in v if not math.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def assemble(P: np.ndarray, per_class_idx: list[list[int]]) -> np.ndarray:
    """按「每类用自己那几个成员」拼出一份 (N,10) 概率。"""
    out = np.zeros((P.shape[1], NUM_CLASSES), dtype=np.float64)
    for c in range(NUM_CLASSES):
        out[:, c] = P[per_class_idx[c], :, c].mean(axis=0)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="离线决定最终提交的成员集合与逐类子集")
    ap.add_argument("--run-ids-file", required=True)
    ap.add_argument("--valid-npz", required=True)
    ap.add_argument("--valid-tta-npz", default=None)
    ap.add_argument("--test-npz", required=True)
    ap.add_argument("--test-tta-npz", default=None)
    ap.add_argument("--data-dir", required=True, help="cxr_first 的父目录")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--budget-mb", type=float, default=BUDGET_MB)
    ap.add_argument("--skip-gate", action="store_true",
                    help="跳过复现验收点（只有在本机做小样本冒烟时才该用）")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    want = [ln.strip() for ln in Path(args.run_ids_file).read_text(encoding="utf-8").splitlines()]
    want = [x for x in want if x and not x.startswith("#")]

    log("=" * 88)
    log(f"PICK  候选 {len(want)}  预算 {args.budget_mb} MB（fp16，按并集算）")
    log("=" * 88)

    # ---------------- 1. 读四份概率 ----------------
    v_ids, P_v, sizes_v = load_npz(Path(args.valid_npz))
    vt_ids, P_vt, _ = load_npz(Path(args.valid_tta_npz) if args.valid_tta_npz else None)
    t_ids, P_t, _ = load_npz(Path(args.test_npz))
    tt_ids, P_tt, _ = load_npz(Path(args.test_tta_npz) if args.test_tta_npz else None)
    if not v_ids:
        log("[FAIL] valid npz 里一个成员都没有")
        return 2
    if not t_ids:
        log("[FAIL] test npz 里一个成员都没有 —— 出不了提交文件")
        return 2

    # 只保留「清单里有 + valid 和 test 都有」的成员（缺 test 就交不了）
    ids = [r for r in v_ids if r in set(t_ids)]
    drop = [r for r in v_ids if r not in t_ids]
    if drop:
        log(f"⚠️ 这些成员没有 test 概率，不参与决策：{drop}")
    if want:
        # 清单必须真的起作用：npz 里可能有清单没列的成员（历史遗留），不能偷偷用上
        wanted = set(want)
        not_listed = [r for r in ids if r not in wanted]
        if not_listed:
            log(f"⚠️ npz 里这些成员不在清单中，已排除：{not_listed}")
        absent = [r for r in want if r not in v_ids]
        if absent:
            log(f"⚠️ 清单里这些成员没有概率（collect 时可能失败）：{absent}")
        ids = [r for r in ids if r in wanted]
    if len(ids) < 2:
        log("[FAIL] 可用成员不足 2 个")
        return 2
    idx_v = {r: v_ids.index(r) for r in ids}
    idx_t = {r: t_ids.index(r) for r in ids}
    Pv = np.stack([P_v[idx_v[r]] for r in ids])
    Pt = np.stack([P_t[idx_t[r]] for r in ids])
    sizes = np.asarray([sizes_v[idx_v[r]] for r in ids], dtype=np.float64)
    have_tta = (bool(vt_ids) and bool(tt_ids)
                and all(r in set(vt_ids) for r in ids)
                and all(r in set(tt_ids) for r in ids))
    if have_tta:
        Pv_t = np.stack([P_vt[vt_ids.index(r)] for r in ids])
        Pt_t = np.stack([P_tt[tt_ids.index(r)] for r in ids])
    else:
        Pv_t = Pt_t = None
        log("ℹ️ 没有完整的 TTA 概率，本次不比较 TTA")

    # ---------------- 2. 标签与体位分组 ----------------
    # load_label_map 已在模块顶层导入（见文件头注释），这里不再重复 import
    valid_csv = data_dir / "cxr_first" / "valid.csv"
    lm = load_label_map(valid_csv)
    study_ids = [str(s) for s in np.load(args.valid_npz, allow_pickle=True)["study_ids"]]
    missing = [s for s in study_ids if s not in lm]
    if missing:
        log(f"[FAIL] {len(missing)} 个 valid study 在 valid.csv 里找不到标签，例如 {missing[:3]}")
        return 2
    labels = np.stack([lm[s] for s in study_ids]).astype(np.float32)

    import pandas as pd
    vdf = pd.read_csv(valid_csv, dtype=str)
    vg = vdf.groupby("Study_id").ViewPosition.apply(
        lambda s: set(str(v) for v in s.dropna())).to_dict()
    no_pa = np.array([not ("PA" in vg.get(s, set())) for s in study_ids])
    rows_nopa = np.where(no_pa)[0]
    rows_hapa = np.where(~no_pa)[0]
    log(f"official valid {len(study_ids)} study；无 PA {int(no_pa.sum())} "
        f"({no_pa.mean()*100:.1f}%)，含 PA {len(rows_hapa)}")

    # ---------------- 3. 复现验收点 ----------------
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
               "mb": float(sum(sizes[k] for k in sel))}
        ok = (abs(got["auc_all"] - GATE_EXPECT["auc_all"]) < GATE_TOL
              and abs(got["auc_nopa"] - GATE_EXPECT["auc_nopa"]) < GATE_TOL
              and abs(got["mb"] - GATE_EXPECT["mb"]) < 0.05)
        log("")
        log("【复现验收点】{i05,g04,k01,k04,m02}")
        log(f"  全体 {got['auc_all']:.5f}（期望 {GATE_EXPECT['auc_all']}）"
            f"  无PA {got['auc_nopa']:.5f}（期望 {GATE_EXPECT['auc_nopa']}）"
            f"  {got['mb']:.2f} MB（期望 {GATE_EXPECT['mb']}）")
        gate.update({"got": got, "expect": GATE_EXPECT, "passed": bool(ok)})
        if not ok:
            log("[FAIL] 复现不出来 —— 口径和上一批不一致，先查错，别往下走")
            (out_dir / "pick_report.json").write_text(
                json.dumps({"gate": gate}, ensure_ascii=False, indent=2), encoding="utf-8")
            return 3
        log("  ✅ 复现通过（AUC 口径可信）")

    # ---------------- 4. 单模三口径 ----------------
    log("")
    log(f"{'run_id':<46}{'全体':>8}{'无PA':>8}{'含PA':>8}{'fp16MB':>8}")
    for i, rid in enumerate(ids):
        log(f"{rid:<46}{macro(Pv[i], labels):>8.4f}"
            f"{macro(Pv[i], labels, rows_nopa):>8.4f}"
            f"{macro(Pv[i], labels, rows_hapa):>8.4f}{sizes[i]:>8.1f}")

    # ---------------- 5. plain vs TTA ----------------
    log("")
    log("【变体对比】各变体下「单一子集」的最优")
    best_plain = best_single_subset(Pv, labels, ids, sizes, args.budget_mb)
    log(f"  plain  全体 {best_plain['auc_all']:.5f}  {best_plain['mb']:.1f} MB  "
        f"{len(best_plain['members'])} 个")
    variant = "plain"
    Pv_use, Pt_use = Pv, Pt
    if Pv_t is not None:
        best_tta = best_single_subset(Pv_t, labels, ids, sizes, args.budget_mb)
        gain = best_tta["auc_all"] - best_plain["auc_all"]
        log(f"  hflip  全体 {best_tta['auc_all']:.5f}  {best_tta['mb']:.1f} MB  "
            f"{len(best_tta['members'])} 个   Δ={gain:+.5f}")
        if gain >= MIN_TTA_GAIN:
            variant = "hflip"
            Pv_use, Pt_use = Pv_t, Pt_t
            log(f"  ✅ TTA 赚到 {gain:+.5f} ≥ {MIN_TTA_GAIN}，采用 TTA（**延迟会变 2 倍，必须复测**）")
        else:
            log(f"  ❌ TTA 只赚 {gain:+.5f} < {MIN_TTA_GAIN}，不采用（不值 2 倍前向时间）")
    log(f"  → 采用变体：{variant}")

    best = best_plain if variant == "plain" else best_tta
    base_idx = [ids.index(r) for r in best["members"]]
    base = {"members": best["members"], "mb": best["mb"], "auc_all": best["auc_all"],
            "auc_nopa": macro(Pv_use[base_idx].mean(0), labels, rows_nopa),
            "auc_hapa": macro(Pv_use[base_idx].mean(0), labels, rows_hapa)}
    log("")
    log(f"【基线】单一子集最优：{base['auc_all']:.5f} / 无PA {base['auc_nopa']:.5f} "
        f"/ 含PA {base['auc_hapa']:.5f}  {base['mb']:.1f} MB")
    log(f"        {', '.join(r.split('_')[0] for r in base['members'])}")

    # ---------------- 6. 逐类选成员 + 并集预算 ----------------
    member_set = list(base_idx)
    cur = perclass_macro(Pv_use, labels, member_set)
    log("")
    log(f"【逐类选成员】从上面这 {len(member_set)} 个成员出发：同集合内逐类挑最优 → {cur:.5f}")

    improved = True
    rounds = 0
    while improved and rounds < len(ids):
        improved = False
        rounds += 1
        best_add, best_val, best_mb = None, cur + MIN_PERCLASS_GAIN, None
        for k in range(len(ids)):
            if k in member_set:
                continue
            mb = float(sum(sizes[j] for j in member_set)) + sizes[k]
            if mb > args.budget_mb:
                continue
            v = perclass_macro(Pv_use, labels, member_set + [k])
            if v > best_val:
                best_add, best_val, best_mb = k, v, mb
        if best_add is not None:
            member_set = member_set + [best_add]
            cur = best_val
            improved = True
            log(f"  第 {rounds} 轮：加入 {ids[best_add]} → {cur:.5f}（并集 {best_mb:.1f} MB）")
    if not improved:
        log(f"  没有更多能加（并集已到 {sum(sizes[j] for j in member_set):.1f} MB 或加不动）")

    per_class_idx, per_class_auc = perclass_on_set(Pv_use, labels, member_set)
    final_macro = float(np.mean([x for x in per_class_auc if not math.isnan(x)]))
    # 逐类拼出来的概率，再算子组口径
    pv_final = assemble(Pv_use, per_class_idx)
    final_nopa = macro(pv_final, labels, rows_nopa)
    final_hapa = macro(pv_final, labels, rows_hapa)
    union = sorted({j for sel in per_class_idx for j in sel})
    union_mb = float(sum(sizes[j] for j in union))

    log("")
    log("【最终方案】")
    log(f"  逐类子集（10 类，各自独立）：")
    for c in range(NUM_CLASSES):
        log(f"    c{c+1:<2} AUC {per_class_auc[c]:.4f}  "
            f"{', '.join(ids[j].split('_')[0] for j in per_class_idx[c])}")
    log(f"  全体 {final_macro:.5f}（基线 {base['auc_all']:.5f}，Δ={final_macro-base['auc_all']:+.5f}）")
    log(f"  无PA {final_nopa:.5f}（基线 {base['auc_nopa']:.5f}，Δ={final_nopa-base['auc_nopa']:+.5f}）")
    log(f"  含PA {final_hapa:.5f}（基线 {base['auc_hapa']:.5f}，Δ={final_hapa-base['auc_hapa']:+.5f}）")
    log(f"  部署并集 {len(union)} 个成员，fp16 合计 {union_mb:.1f} MB（上限 {args.budget_mb}）")
    log(f"    {', '.join(ids[j] for j in union)}")

    use_perclass = final_macro >= base["auc_all"] + MIN_PERCLASS_GAIN
    if not use_perclass:
        log(f"  ⚠️ 逐类提升 {final_macro-base['auc_all']:+.5f} < {MIN_PERCLASS_GAIN}，"
            f"为不改提交，回退成单一子集方案")
    report = {
        "variant": variant,
        "gate": gate,
        "baseline": base,
        "perclass": {"per_class_auc": {f"c{c+1}": float(per_class_auc[c]) for c in range(NUM_CLASSES)},
                     "per_class_members": {f"c{c+1}": [ids[j] for j in per_class_idx[c]]
                                           for c in range(NUM_CLASSES)},
                     "auc_all": final_macro, "auc_nopa": final_nopa, "auc_hapa": final_hapa,
                     "union_members": [ids[j] for j in union], "union_mb": union_mb},
        "adopted": "perclass" if use_perclass else "single_subset",
        "members_for_submission": ([ids[j] for j in union] if use_perclass
                                   else base["members"]),
        "mb_for_submission": union_mb if use_perclass else base["mb"],
        "expect_online": round((final_macro if use_perclass else base["auc_all"]) * 100 - 4.15, 2),
    }

    # ---------------- 7. 出提交文件 ----------------
    if use_perclass:
        pt_final = assemble(Pt_use, per_class_idx)
        used = union
    else:
        idx = [ids.index(r) for r in base["members"]]
        pt_final = Pt_use[idx].mean(axis=0)
        used = idx

    t_study = [str(s) for s in np.load(args.test_npz, allow_pickle=True)["study_ids"]]
    test_csv = data_dir / "cxr_first" / "test.csv"
    subj_of: dict[str, str] = {}
    if test_csv.exists():
        subj_of = pd.read_csv(test_csv, dtype=str).groupby("Study_id").Subject_id.first().to_dict()
    else:
        log("⚠️ 找不到 test.csv，Subject_id 留空（历史提交这么交也被接受过）")

    rows = len(t_study) * NUM_CLASSES
    lines = ["Subject_id,Study_id,Predict_class,Probability"]
    probs = np.clip(pt_final, 0.0, 1.0)
    for i, sid in enumerate(t_study):
        for c in range(NUM_CLASSES):
            lines.append(f"{subj_of.get(sid, '')},{sid},{c+1},{probs[i, c]:.6f}")
    csv_path = out_dir / "submission_best.csv"
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report["csv"] = str(csv_path)
    report["csv_rows"] = rows
    report["test_studies"] = len(t_study)
    report["test_members_used"] = [ids[j] for j in used]
    (out_dir / "pick_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    log("")
    log("=" * 88)
    log(f"已写 {csv_path}（{rows} 行 = {len(t_study)} study × {NUM_CLASSES}）")
    log(f"已写 {out_dir/'pick_report.json'}")
    log(f"提交用成员 {len(used)} 个，fp16 {report['mb_for_submission']:.1f} MB，"
        f"预估线上 {report['expect_online']}")
    log("⚠️ 延迟必须在 T4 上实测（单图 batch=1 均值 < 100ms）"
        + ("；本次用了 TTA，前向次数翻倍，务必复测" if variant == "hflip" else ""))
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
