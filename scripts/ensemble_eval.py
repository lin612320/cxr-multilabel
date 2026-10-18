#!/usr/bin/env python3
"""scripts/ensemble_eval.py — 用 val_pred.npz 在本地复算指标、比较集成、做配对 bootstrap。

为什么需要这个脚本
------------------
单次 run 的宏平均 AUC 底噪约 0.005（批次B 实测 0.00505）。所以：

  · 「A 比 B 高 0.002」这句话本身没有意义，必须先知道底噪；
  · 「按验证集挑最好的模型」是在带噪的 max 上做选择，必然乐观；
  · 唯一可靠的做法是 **不做选择**：把模型全部平均，再用配对 bootstrap
    看这个平均相对单模型的提升是否显著。

本脚本只做三件事，全部用 fold 0 的 3,703 个 study：
  1. 逐模型复算 macro_auc / per_class_auc，与 metrics.json 对账；
  2. 复算各种集成（全体平均 / 去掉重复种子 / 指定名单）；
  3. 配对 bootstrap（同一批 study 重采样），给出差值置信区间与单侧 p。

不读 best.pth，不跑模型，纯 numpy。

用法
----
    # 最常用：一个目录里全是 val_pred.npz
    python scripts/ensemble_eval.py --val-pred-dir 10.17作业/<包>/03_batchB_evidence/val_pred \\
        --metrics-dir 10.17作业/<包>/03_batchB_evidence/metrics \\
        --boot 1000 --out reports/ensemble_batchB.md

    # 只比较指定的两个组合
    python scripts/ensemble_eval.py --val-pred-dir D --pair "01,02,03,04,05,06,07" --pair "08"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

NUM_CLASSES = 10


# --------------------------------------------------------------------------
# 载入
# --------------------------------------------------------------------------
def load_models(val_pred_dir: Path) -> dict[str, dict]:
    """读目录下所有 val_pred.npz，返回 {模型名: 数据}。

    模型名取文件名去掉 _val_pred.npz / val_pred_ 之类的装饰。
    会校验所有模型的 study_ids 完全一致 —— 不一致就没法配对比较。
    """
    files = sorted(val_pred_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"[FAIL] {val_pred_dir} 下没有 .npz")

    models: dict[str, dict] = {}
    ref_ids: np.ndarray | None = None

    for f in files:
        name = f.stem
        for junk in ("_val_pred", "val_pred_", "_valpred"):
            name = name.replace(junk, "")
        with np.load(f, allow_pickle=False) as z:
            d = {
                "img_probs": z["img_probs"].astype(np.float64),
                "img_sidx": z["img_sidx"].astype(np.int64),
                "study_ids": z["study_ids"],
                "labels": z["labels"].astype(np.float64),
                "best_epoch": int(z["best_epoch"]) if "best_epoch" in z else -1,
                "path": str(f),
            }
        if ref_ids is None:
            ref_ids = d["study_ids"]
        elif not np.array_equal(ref_ids, d["study_ids"]):
            raise SystemExit(f"[FAIL] {f.name} 的 study_ids 与首个文件不一致，无法配对比较")
        models[name] = d

    return models


def study_aggregate(d: dict, how: str = "max") -> np.ndarray:
    """图级概率 → study 级概率。how = max | mean | top2。

    一个 study 通常只有 1–3 张图（test 是 2,218 图 / 1,414 study）。
    聚合方式直接影响 AUC，而且是**免费**的 —— 不用重训，只要换一个函数。
    """
    n_study = len(d["study_ids"])
    probs, sidx = d["img_probs"], d["img_sidx"]

    if how == "mean":
        acc = np.zeros((n_study, NUM_CLASSES))
        cnt = np.zeros(n_study)
        np.add.at(acc, sidx, probs)
        np.add.at(cnt, sidx, 1.0)
        return acc / np.maximum(cnt, 1.0)[:, None]

    out = np.zeros((n_study, NUM_CLASSES))
    if how == "max":
        np.maximum.at(out, sidx, probs)
        return out

    if how == "top2":
        # 每个 study、每个类，取最大的两张图求平均；只有一图的 study 等于原值。
        # 比 max 稳（不被单张图带跑），比 mean 敏感（不被无关的第二张图稀释）。
        order = np.argsort(-probs, axis=0)              # 每类按概率降序
        best = np.full((n_study, NUM_CLASSES), -1.0)
        second = np.full((n_study, NUM_CLASSES), -1.0)
        for c in range(NUM_CLASSES):
            for rank, k in enumerate(order[:, c]):
                s = sidx[k]
                v = probs[k, c]
                if v > best[s, c]:
                    second[s, c] = best[s, c]
                    best[s, c] = v
                elif v > second[s, c]:
                    second[s, c] = v
            second[:, c] = np.where(second[:, c] < 0, best[:, c], second[:, c])
            out[:, c] = (best[:, c] + second[:, c]) / 2.0
        return out

    raise ValueError(f"未知聚合方式: {how}")


def rank_normalize(p: np.ndarray) -> np.ndarray:
    """把每个类的分数换成 [0,1] 分位排名。

    AUC 只看排序，所以「跨模型平均分位」比「平均概率」更稳 ——
    概率的标定不同、尺度不同，直接平均会让某个模型的口径主导结果。
    """
    out = np.empty_like(p)
    for c in range(p.shape[1]):
        col = p[:, c]
        order = np.argsort(col, kind="mergesort")
        r = np.empty(len(col), dtype=np.float64)
        r[order] = np.arange(len(col), dtype=np.float64)
        # 并列取平均排名
        uniq, inv, cnt = np.unique(col, return_inverse=True, return_counts=True)
        if len(uniq) != len(col):
            sums = np.zeros(len(uniq))
            np.add.at(sums, inv, r)
            r = (sums / cnt)[inv]
        out[:, c] = r / max(len(col) - 1, 1)
    return out


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------
def per_class_auc(labels: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """返回 10 个类的 AUC；某类在本次（重）采样里只有一个类别时给 nan。"""
    aucs = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        y = labels[:, c]
        n_pos = y.sum()
        if n_pos == 0 or n_pos == len(y):
            continue
        aucs[c] = roc_auc_score(y, probs[:, c])
    return aucs


def macro(aucs: np.ndarray) -> float:
    v = aucs[~np.isnan(aucs)]
    return float(v.mean()) if len(v) else float("nan")


# --------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------
def paired_bootstrap(labels: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray,
                     boot: int, seed: int = 42) -> dict:
    """同一个 study 重采样下算 (B − A) 的宏平均差值分布。

    配对的意思：每次重采样用**同一批 study** 分别算 A 和 B，
    差值因此抵消了「这批 study 本身偏难/偏易」的共同波动，
    剩下的才是方法差异 —— 这是它能分辨 0.005 级差异的原因。
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    diffs = np.empty(boot)
    obs_a, obs_b = None, None

    for i in range(boot):
        idx = rng.integers(0, n, size=n)
        ma = macro(per_class_auc(labels[idx], probs_a[idx]))
        mb = macro(per_class_auc(labels[idx], probs_b[idx]))
        if obs_a is None:
            obs_a, obs_b = ma, mb
        diffs[i] = mb - ma

    # 观测值用全量数据重算一次，不用第一轮重采样的结果
    obs_a = macro(per_class_auc(labels, probs_a))
    obs_b = macro(per_class_auc(labels, probs_b))
    obs = obs_b - obs_a

    # 以观测差值为中心做偏差校正，比直接用重采样分位数稳
    centered = diffs - diffs.mean() + obs
    lo, hi = np.percentile(centered, [2.5, 97.5])
    p_one_sided = float((diffs <= 0).mean())      # H0: B 不优于 A

    return {"obs_a": obs_a, "obs_b": obs_b, "obs_diff": obs,
            "ci_lo": float(lo), "ci_hi": float(hi),
            "p_b_better": 1.0 - p_one_sided,
            "boot_mean": float(diffs.mean()), "boot_sd": float(diffs.std())}


def bootstrap_systems(labels: np.ndarray, systems: dict[str, np.ndarray],
                      boot: int, seed: int = 42) -> dict[str, np.ndarray]:
    """在一次重采样里同时算全部系统的宏平均。

    比逐对 bootstrap 快一个数量级，而且天然配对：所有系统用同一批 study。
    返回 {系统名: 长度 boot 的宏平均数组}。
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    names = list(systems)
    res = {k: np.empty(boot, dtype=np.float64) for k in names}
    for i in range(boot):
        idx = rng.integers(0, n, size=n)
        y = labels[idx]
        for k in names:
            res[k][i] = macro(per_class_auc(y, systems[k][idx]))
    return res


def run_sweep(models: dict[str, dict], labels: np.ndarray, boot: int,
              seed: int, add) -> None:
    """扫「聚合方式 × 跨模型合并方式」，用共享 bootstrap 判显著。"""
    names = list(models)
    aggs = ["max", "mean", "top2"]
    combines = ["prob", "rank"]

    systems: dict[str, np.ndarray] = {}
    for how in aggs:
        per_model = [study_aggregate(models[n], how) for n in names]
        for cb in combines:
            if cb == "prob":
                ens = np.mean(per_model, axis=0)
            else:
                ens = np.mean([rank_normalize(p) for p in per_model], axis=0)
            systems[f"{len(names)}模型 · {how} · {cb}"] = ens

    ref = f"{len(names)}模型 · max · prob"      # 当前提交口径
    obs = {k: macro(per_class_auc(labels, v)) for k, v in systems.items()}
    boot_vals = bootstrap_systems(labels, systems, boot, seed)

    add(f"## 聚合方式扫描（{len(names)} 个模型全集，不做任何选择）")
    add("")
    add(f"基准口径 = `{ref}`（当前 make_submission.py 的硬编码行为）。"
        f"bootstrap {boot} 次，共用同一批重采样。")
    add("")
    add("| 系统 | macro_auc | Δ vs 基准 | 95% CI | 判定 |")
    add("|---|---:|---:|---|---|")
    for k in systems:
        d = boot_vals[k] - boot_vals[ref]
        center = obs[k] - obs[ref]
        lo, hi = np.percentile(d - d.mean() + center, [2.5, 97.5])
        verdict = "显著更好" if lo > 0 else ("显著更差" if hi < 0 else "不显著")
        add(f"| {k} | {obs[k]:.6f} | {center:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {verdict} |")
    add("")
    best = max(systems, key=lambda k: obs[k])
    add(f"**观测最优**：`{best}`（{obs[best]:.6f}）。"
        f"若它相对基准的置信区间跨 0，则说明「换聚合」也是噪声内，按基准走、不改代码。")
    add("")


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="val_pred.npz 复算 / 集成比较 / 配对 bootstrap")
    ap.add_argument("--val-pred-dir", required=True)
    ap.add_argument("--metrics-dir", default=None, help="可选：与 metrics.json 对账")
    ap.add_argument("--agg", default="max", choices=["max", "mean"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="把 markdown 报告写到这里")
    ap.add_argument("--pair", action="append", default=None,
                    help="要比较的组合，逗号分隔的模型名前缀（可多次给）；不给就自动组")
    ap.add_argument("--sweep", action="store_true",
                    help="扫「聚合方式 × 跨模型合并方式」，用共享 bootstrap 判显著")
    args = ap.parse_args()

    models = load_models(Path(args.val_pred_dir))
    names = list(models)
    labels = models[names[0]]["labels"]
    n_study = len(labels)

    lines: list[str] = []
    add = lines.append

    add(f"# 集成与显著性报告")
    add("")
    add(f"- study 数 **{n_study:,}**，模型数 **{len(names)}**，聚合方式 `{args.agg}`")
    add(f"- bootstrap 次数 **{args.boot}**，seed {args.seed}")
    add("")

    # ---- 1. 逐模型复算 ----
    add("## ① 逐模型复算（本脚本 vs metrics.json）")
    add("")
    add("| 模型 | 本脚本 macro_auc | metrics.json | 差值 | best_epoch |")
    add("|---|---:|---:|---:|---:|")
    probs_of: dict[str, np.ndarray] = {}
    metrics_dir = Path(args.metrics_dir) if args.metrics_dir else None
    for nm in names:
        p = study_aggregate(models[nm], args.agg)
        probs_of[nm] = p
        mine = macro(per_class_auc(labels, p))
        ref, d = "—", "—"
        if metrics_dir:
            mp = metrics_dir / f"{nm}_metrics.json"
            if not mp.exists():
                mp = metrics_dir / f"{nm}.json"
            if mp.exists():
                ref = json.loads(mp.read_text(encoding="utf-8")).get("macro_auc")
                if isinstance(ref, (int, float)):
                    d = f"{mine - ref:+.2e}"
                    ref = f"{ref:.6f}"
        add(f"| {nm} | {mine:.6f} | {ref} | {d} | {models[nm]['best_epoch']} |")
    add("")

    # ---- 2. 组合 ----
    def avg(list_of_names: list[str]) -> np.ndarray:
        return np.mean([probs_of[n] for n in list_of_names], axis=0)

    combos: dict[str, np.ndarray] = {}
    combo_n: dict[str, int] = {}

    def put(label: str, arr: np.ndarray, n_models: int) -> None:
        combos[label] = arr
        combo_n[label] = n_models

    if args.pair:
        for spec in args.pair:
            want = [s.strip() for s in spec.split(",") if s.strip()]
            sel = [n for n in names if any(n.startswith(w) for w in want)]
            if not sel:
                add(f"> ⚠️ 组合 `{spec}` 没有匹配到任何模型，已跳过")
                continue
            put(spec, avg(sel), len(sel))
    else:
        put("全部平均", avg(names), len(names))
        # 去掉重复种子：只在「同一配置文件、不同 seed」里保留第一个。
        # 判重必须剥掉 run 序号前缀，否则 01_xxx 和 08_xxx 会被当成两个配置。
        seen: dict[str, str] = {}
        uniq: list[str] = []
        for n in names:
            key = re.sub(r"^\d+_", "", n).split("_seed")[0]
            if key in seen:
                continue
            seen[key] = n
            uniq.append(n)
        if len(uniq) != len(names):
            put(f"去重复种子后平均（{len(uniq)} 个）", avg(uniq), len(uniq))
        best_one = max(names, key=lambda n: macro(per_class_auc(labels, probs_of[n])))
        put(f"单模型最好（{best_one}，带噪选择）", probs_of[best_one], 1)

    add("## ② 各组合的宏平均")
    add("")
    add("| 组合 | 模型数 | macro_auc |")
    add("|---|---:|---:|")
    for k, p in combos.items():
        add(f"| {k} | {combo_n[k]} | {macro(per_class_auc(labels, p)):.6f} |")
    add("")

    # ---- 3. 配对 bootstrap ----
    add("## ③ 配对 bootstrap：谁真的更好")
    add("")
    add("差值为正表示「后者优于前者」。置信区间跨 0 即不显著。")
    add("")
    add("| 对比 | 差值 | 95% CI | P(后者更好) | 判定 |")
    add("|---|---:|---|---:|---|")

    pairs: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    keys = list(combos)
    if len(keys) >= 2:
        base = keys[0]
        for k in keys[1:]:
            pairs.append((base, k, combos[base], combos[k]))
    # 另外补一组：集成 vs 最强单模型（这才是真正要回答的问题）
    single_keys = [k for k in combos if k.startswith("单模型最好")]
    ens_keys = [k for k in combos if "平均" in k]
    if single_keys and ens_keys:
        pairs.append((single_keys[0], ens_keys[-1], combos[single_keys[0]], combos[ens_keys[-1]]))

    for an, bn, pa, pb in pairs:
        r = paired_bootstrap(labels, pa, pb, args.boot, args.seed)
        verdict = "显著" if r["ci_lo"] > 0 else ("显著变差" if r["ci_hi"] < 0 else "不显著")
        add(f"| {an} → {bn} | {r['obs_diff']:+.6f} | "
            f"[{r['ci_lo']:+.6f}, {r['ci_hi']:+.6f}] | {r['p_b_better']:.3f} | {verdict} |")
    add("")

    # ---- 4. 逐类对照（最大的那个集成 vs 最好的单模型）----
    if ens_keys and single_keys:
        ens, single = combos[ens_keys[-1]], combos[single_keys[0]]
        a_ens = per_class_auc(labels, ens)
        a_sin = per_class_auc(labels, single)
        n_pos = labels.sum(axis=0).astype(int)
        add(f"## ④ 逐类：`{ens_keys[-1]}` vs `{single_keys[0]}`")
        add("")
        add("| 类别 | 集成 | 单模型 | 差 | 正例数 |")
        add("|---|---:|---:|---:|---:|")
        for c in range(NUM_CLASSES):
            add(f"| c{c + 1} | {a_ens[c]:.4f} | {a_sin[c]:.4f} | "
                f"{a_ens[c] - a_sin[c]:+.4f} | {n_pos[c]} |")
        add("")

    text = "\n".join(lines)
    if args.sweep:
        lines_sweep: list[str] = []
        run_sweep(models, labels, args.boot, args.seed, lines_sweep.append)
        text = text + "\n" + "\n".join(lines_sweep)

    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(text.encode("utf-8"))
        print(f"\n-> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"[INTERNAL] ensemble_eval.py 异常: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(3)
