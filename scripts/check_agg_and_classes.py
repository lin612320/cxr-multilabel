"""scripts/check_agg_and_classes.py — 两件事的离线对照（零训练、零 GPU 训练）

① 多图聚合规则：现在是「平铺取均值」。另一个参赛项目（77.10）用的是
   `frontal_75_percent_else_available`：正位组（AP/PA）占 75%、其余视角组占 25%，
   缺组时退回可用组的均值。对胸片来说这有机制：侧位片对多数征象的信息量低于正位片，
   平铺平均等于给了侧位 50% 的话语权。
② 计分类别集合：有说法「第 10 类不计分」。本脚本同时报 10 类和 9 类宏观 AUC，
   看结论会不会变（成员排序、子集优劣）。

为什么只能离线在 valid 上做聚合实验：
  collect_member_probs.py 在保存**之前**就把图级概率按 study 平均了，
  所以 test 的 npz 里只有「已均值化」的 study 概率 —— 换聚合规则必须重采集。
  这一步先回答「值不值得为它重采集」。

输入：每个成员的 results/*/<run_id>/val_pred.npz（图级概率 + img_sidx + study_ids + labels）
      + v1_320 缓存（拿图序 → Dicom_id）+ valid.csv（Dicom_id → ViewPosition、标签）
输出：<out-dir>/agg_report.json + 屏幕表格

跑法：
  python scripts/check_agg_and_classes.py \
      --run-ids-file experiments/batch_20261109_a/ensemble_members.txt \
      --results-root results --cache-root <CACHE_ROOT> <PAD_ROOT> \
      --data-dir <CXR_DATA> --out-dir results/_aggcheck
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
SCORE9 = list(range(9))          # 第 1~9 类（0-based 下标 0..8）
FRONTAL = {"AP", "PA"}           # 正位
LATERAL = {"LATERAL", "LL"}      # 侧位
FL_ALL = sorted(FRONTAL | LATERAL)          # 正位∪侧位（用于统计「其他」）


def log(msg: str) -> None:
    print(msg, flush=True)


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


def auc(y, s) -> float:
    n1 = int(np.asarray(y).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rankdata(s)
    return float((r[np.asarray(y) == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def macro(probs, labels, cols=None) -> float:
    cols = range(NUM_CLASSES) if cols is None else cols
    v = [auc(labels[:, c], probs[:, c]) for c in cols]
    v = [x for x in v if not math.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


# --------------------------------------------------------------------------
# 聚合规则：输入 (img_probs[n,10], study_sidx[n], views[n], n_study) → (n_study,10)
# --------------------------------------------------------------------------
def _fallback_mean(ip):
    return ip.mean(axis=0)


def agg_mean(ip, sidx, views, n_study):
    out = np.zeros((n_study, NUM_CLASSES))
    for s in range(n_study):
        out[s] = _fallback_mean(ip[sidx == s])
    return out


def _group_aware(ip, sidx, views, n_study, group_a, w_a):
    """group_a 这组占 w_a，其余占 1-w_a；某组不存在时退回可用组均值。"""
    out = np.zeros((n_study, NUM_CLASSES))
    for s in range(n_study):
        m = sidx == s
        p, v = ip[m], views[m]
        in_a = np.isin(v, list(group_a))
        if in_a.all() or (~in_a).all():
            out[s] = p.mean(axis=0)          # 只有一组（含单图）→ 直接均值
        else:
            out[s] = w_a * p[in_a].mean(axis=0) + (1 - w_a) * p[~in_a].mean(axis=0)
    return out


def agg_frontal75(ip, sidx, views, n_study):
    return _group_aware(ip, sidx, views, n_study, FRONTAL, 0.75)


def agg_frontal90(ip, sidx, views, n_study):
    return _group_aware(ip, sidx, views, n_study, FRONTAL, 0.90)


def agg_pa75(ip, sidx, views, n_study):
    return _group_aware(ip, sidx, views, n_study, {"PA"}, 0.75)


def agg_max(ip, sidx, views, n_study):
    out = np.zeros((n_study, NUM_CLASSES))
    for s in range(n_study):
        out[s] = ip[sidx == s].max(axis=0)
    return out


def agg_top2(ip, sidx, views, n_study):
    out = np.zeros((n_study, NUM_CLASSES))
    for s in range(n_study):
        p = ip[sidx == s]
        if len(p) == 1:
            out[s] = p[0]
        else:
            score = p.mean(axis=1)
            keep = np.argsort(-score)[:2]
            out[s] = p[keep].mean(axis=0)
    return out


RULES = [
    ("mean（我们现在的）", agg_mean),
    ("frontal75（对方规则）", agg_frontal75),
    ("frontal90", agg_frontal90),
    ("pa75", agg_pa75),
    ("max", agg_max),
    ("top2", agg_top2),
]


# --------------------------------------------------------------------------
def view_of_valid_split(cache_root: Path, data_dir: Path, study_ids_npz, sidx_npz):
    """按 valid 数据集的**图序**还原每张图的 ViewPosition，并核对 study 映射。

    图序必须与 train.py 写 val_pred.npz 时一致：evaluate 用 shuffle=False 的 loader，
    所以第 k 行 = CXRDataset.indices[k] 对应的缓存图。
    这里顺便断言 img_sidx 与数据集算出来的 study_idx 完全一致 —— 对不上就说明
    这份 val_pred.npz 不是这套缓存/切分产出的，后面的数字全不能用。
    """
    import pandas as pd
    from src.dataset import CXRCache, CXRDataset, compute_stats

    cache = CXRCache(cache_root)
    mean, std = compute_stats(cache, "train")
    ds = CXRDataset(cache, "valid", None, None, train=False, mean=mean, std=std)

    vdf = pd.read_csv(Path(data_dir) / "cxr_first" / "valid.csv", dtype=str)
    view_by_dicom = dict(zip(vdf.Dicom_id.astype(str),
                             vdf.ViewPosition.astype(str).str.upper()))

    views = []
    for i in ds.indices:
        d = cache.dicom_of.get(i, "")
        views.append(view_by_dicom.get(str(d), "OTHER"))
    views = np.array(views, dtype=object)

    if len(views) != len(sidx_npz):
        raise ValueError(f"图数不一致：缓存数据集 {len(views)} vs npz {len(sidx_npz)}")
    sidx_ds = np.asarray(ds.study_idx, dtype=np.int64)
    if not np.array_equal(sidx_ds, np.asarray(sidx_npz, dtype=np.int64)):
        raise ValueError("img_sidx 与按缓存重建的 study_idx 不一致 —— 这份 val_pred.npz "
                         "不是这套缓存/切分产出的，后面的数字都不能用")
    studies = [cache.study_of[i] for i in ds.indices]
    return views, studies, ds.study_list


def find_val_pred(run_id: str, roots: list[Path]) -> Path | None:
    for r in roots:
        hits = sorted(r.glob(f"*/{run_id}/val_pred.npz"))
        if hits:
            return hits[0]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="多图聚合规则 × 计分类别集合 的离线对照")
    ap.add_argument("--run-ids-file", required=True)
    ap.add_argument("--results-root", nargs="+", default=["results"])
    ap.add_argument("--cache-root", required=True, nargs="+")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--deploy-json", default=None,
                    help="pick_report.json；给了就只跑部署并集，不给就跑全部成员")
    args = ap.parse_args()

    roots = [Path(p) for p in args.results_root]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    want = [x.strip() for x in Path(args.run_ids_file).read_text(
        encoding="utf-8").splitlines() if x.strip() and not x.strip().startswith("#")]

    # 缓存根：与其它脚本同口径，找第一个含 v1_320 的
    cache_dir = None
    for r in args.cache_root:
        cand = Path(r) / "v1_320"
        if cand.exists():
            cache_dir = cand
            break
    if cache_dir is None:
        log("[FAIL] 这些根下都没有 v1_320：" + ", ".join(args.cache_root))
        return 2

    log("=" * 92)
    log(f"AGG/CLASS 对照  候选 {len(want)}  缓存 {cache_dir}")
    log("=" * 92)

    if args.deploy_json and Path(args.deploy_json).exists():
        rep = json.loads(Path(args.deploy_json).read_text(encoding="utf-8"))
        deploy = rep.get("members_for_submission") or []
        if deploy:
            want = [r for r in want if r in set(deploy)] or deploy
            log(f"只跑部署并集（来自 {Path(args.deploy_json).name}）：{len(want)} 个")

    views_ref = None
    rows = {}
    used, missing = [], []
    from src.dataset import load_label_map
    lm = load_label_map(data_dir / "cxr_first" / "valid.csv")

    for rid in want:
        p = find_val_pred(rid, roots)
        if p is None:
            missing.append(rid)
            continue
        d = np.load(p, allow_pickle=True)
        ip = np.asarray(d["img_probs"], dtype=np.float64)
        sidx = np.asarray(d["img_sidx"], dtype=np.int64)
        sids = [str(s) for s in d["study_ids"]]
        if views_ref is None:
            try:
                views, studies, study_list = view_of_valid_split(
                    cache_dir, data_dir, sids, sidx)
            except Exception as exc:
                log(f"[FAIL] 还原体位失败：{type(exc).__name__}: {exc}")
                return 2
            if [str(s) for s in study_list] != sids:
                log("[FAIL] val_pred.npz 的 study_ids 顺序与缓存重建的不一致")
                return 2
            views_ref = views
            labels = np.stack([lm[s] for s in sids]).astype(np.float32)
            n_study = len(sids)
            log(f"valid {n_study} study / {len(views)} 图；"
                f"正位 {int(np.isin(views, list(FRONTAL)).sum())}、"
                f"侧位 {int(np.isin(views, list(LATERAL)).sum())}、"
                f"其他 {int((~np.isin(views, FL_ALL)).sum())}")
        views = views_ref
        per_rule = {}
        for name, fn in RULES:
            sp = fn(ip, sidx, views, n_study)
            per_rule[name] = {"macro10": macro(sp, labels),
                              "macro9": macro(sp, labels, SCORE9),
                              "study_probs": sp}
        rows[rid] = per_rule
        used.append(rid)
        log(f"  {rid:<46} " + "  ".join(
            f"{n.split('（')[0]}={per_rule[n]['macro10']:.4f}"
            for n, _ in RULES[:3]))

    if not rows:
        log("[FAIL] 一个成员的 val_pred.npz 都没找到 —— 这个脚本要的是训练产物，不是 collect 的 npz")
        return 2
    if missing:
        log(f"⚠️ 缺 val_pred.npz（跳过）：{missing}")

    # ---------------- 汇总：两条口径下各聚合规则的均值 ----------------
    log("")
    log("=" * 92)
    log(f"{'聚合规则':<24}{'10类 均值':>12}{'9类 均值':>12}"
        f"{'10类 Δ':>10}{'9类 Δ':>10}")
    base10 = np.mean([rows[r][RULES[0][0]]["macro10"] for r in used])
    base9 = np.mean([rows[r][RULES[0][0]]["macro9"] for r in used])
    summary = {}
    for name, _ in RULES:
        m10 = float(np.mean([rows[r][name]["macro10"] for r in used]))
        m9 = float(np.mean([rows[r][name]["macro9"] for r in used]))
        summary[name] = {"macro10": round(m10, 6), "macro9": round(m9, 6),
                         "d10": round(m10 - base10, 6), "d9": round(m9 - base9, 6)}
        log(f"{name:<24}{m10:>12.5f}{m9:>12.5f}{m10-base10:>+10.5f}{m9-base9:>+10.5f}")

    # ---------------- 结论 ----------------
    names = [n for n, _ in RULES]
    best10 = max(names, key=lambda n: summary[n]["macro10"])
    best9 = max(names, key=lambda n: summary[n]["macro9"])
    log("")
    log(f"10 类口径下最好的聚合 = {best10}（Δ {summary[best10]['d10']:+.5f}）")
    log(f"9  类口径下最好的聚合 = {best9}（Δ {summary[best9]['d9']:+.5f}）")

    # 10 类 → 9 类，成员排序会不会变？
    order10 = sorted(used, key=lambda r: -rows[r][RULES[0][0]]["macro10"])
    order9 = sorted(used, key=lambda r: -rows[r][RULES[0][0]]["macro9"])
    same = order10 == order9
    log("")
    log(f"成员排序（9 类 vs 10 类）{'完全一致' if same else '**不一致**'}")
    if not same:
        for i, (a, b) in enumerate(zip(order10, order9), 1):
            if a != b:
                log(f"  第 {i} 名：10类={a}  9类={b}")
    log(f"10 类均值 {base10:.5f} → 9 类均值 {base9:.5f}"
        f"（差 {base9-base10:+.5f}）—— 第 10 类本身"
        f"{'高于' if base9 < base10 else '低于'}平均，去掉它会"
        f"{'拉低' if base9 < base10 else '抬高'}宏观值")

    report = {
        "n_members_used": len(used),
        "missing": missing,
        "cache_dir": str(cache_dir),
        "views_counts": {
            "frontal": int(np.isin(views_ref, list(FRONTAL)).sum()),
            "lateral": int(np.isin(views_ref, list(LATERAL)).sum()),
            "other": int((~np.isin(views_ref, FL_ALL)).sum()),
        },
        "per_member": {r: {n: {"macro10": round(rows[r][n]["macro10"], 6),
                               "macro9": round(rows[r][n]["macro9"], 6)}
                           for n, _ in RULES} for r in used},
        "summary": summary,
        "best_by_macro10": best10,
        "member_order_same_9_vs_10": bool(same),
        "best_by_macro9": best9,
        "note": ("聚合规则只能在 valid 上评估：collect_member_probs.py 保存前就把图级概率"
                 "平均成 study 级了，换规则要重新采集 test 概率。"),
    }
    (out_dir / "agg_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log("")
    log(f"已写 {out_dir / 'agg_report.json'}")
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
