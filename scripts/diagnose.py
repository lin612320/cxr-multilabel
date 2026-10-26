#!/usr/bin/env python3
"""scripts/diagnose.py — 一次性回答「下一步该往哪走」的四个战略问题。

背景：六条改动轴全部量完，全是死的（换成员 +0.0003 / 并入 valid +0.0002 /
多尺度 TTA −0.0013 / convnext_large −0.0018、−0.0048 / ImageNet-22k −0.0035 /
延迟砍成员 −0.0123），valid 卡在 0.8224、线上 77.63。这些轴改的都是**模型侧**，
而这个脚本查的是三个一直被跳过的地方：**标签语义、切分泄漏、本地评分分辨力**，
外加一个还没试过的**融合方式（stacking）**。

四个诊断，各自对应一个动作：

  [1] 标签语义 —— 如果 CheXpert 的 `-1`（uncertain）被当成阴性在用，
      那我们一直在拿错标签训练。`src/dataset.py:parse_labels` 只取 isdigit()，
      负数会被静默丢弃 ⇒ 变成阴性。这是**能推翻整条路的前提问题**，
      改起来却极便宜（把 uncertain 从 loss 里 mask 掉）。

  [2] 切分泄漏 —— train / valid / test 三边的 Subject_id 若有交集，
      说明「按病人隔离」没做到，本地分数系统性偏乐观，线上永远对不上。

  [3] 本地分辨力 —— 859 study 上每类 AUC 的 bootstrap 95% CI 有多宽。
      这个数决定「多小的提升我们根本看不见」，是解释「本地 +0.0003 却有线上
      +0.12」的唯一硬证据，也决定了后续实验值不值得跑。

  [4] stacking —— 现在的逐类融合是**等权平均**，完全没用上成员间相关性。
      用 5 折交叉验证的 logistic 回归学权重，看能不能超过等权。
      ⚠️ 必须用 CV，因为在 859 study 上直接学 15 个权重就是过拟合。

用法
----
    python scripts/diagnose.py --data-dir /path/to/extracted \
        --valid-npz results/batch_20261110_a/_probs15/valid_probs15.npz \
        --out-dir results/diagnose_20261027

    # 只跑某一项
    python scripts/diagnose.py --data-dir ... --only 1 3
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

NUM_CLASSES = 10


def log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(msg.encode(enc, "replace").decode(enc, "replace"), flush=True)


# ---------------------------------------------------------------------------
# [1] 标签语义
# ---------------------------------------------------------------------------
def diagnose_labels(data_dir: Path, out: dict) -> None:
    import pandas as pd

    log("=" * 84)
    log("[1] 标签语义：每类的 1 / 0 / 负数 / 空 各多少")
    log("=" * 84)
    res: dict = {}
    for split, fn in (("train", "train.csv"), ("valid", "valid.csv")):
        p = data_dir / "cxr_first" / fn
        if not p.exists():
            log(f"  ⚠️ 缺 {p}，跳过")
            continue
        df = pd.read_csv(p, dtype=str)
        col = "Predict_class" if "Predict_class" in df.columns else None
        if col is None:
            log(f"  ⚠️ {fn} 里没有 Predict_class 列，实际列={list(df.columns)}")
            continue
        per_cls = {c: Counter() for c in range(1, NUM_CLASSES + 1)}
        n_study = 0
        n_lab_per_study: list[int] = []
        combos: Counter = Counter()
        study_col = "Study_id" if "Study_id" in df.columns else None
        groups = df.groupby(study_col, sort=False) if study_col else [("ALL", df)]
        for sid, g in groups:
            n_study += 1
            got: list[str] = []
            for raw in g[col]:
                for tok in str(raw).split(";"):
                    tok = tok.strip()
                    if not tok or tok.lower() == "nan":
                        continue
                    got.append(tok)
            n_lab_per_study.append(len(got))
            combos[";".join(sorted(got)) if got else "<空>"] += 1
            for tok in got:
                try:
                    v = int(tok)
                except ValueError:
                    per_cls.setdefault(0, Counter())["非整数:" + tok] += 1
                    continue
                if 1 <= v <= NUM_CLASSES:
                    per_cls[v]["1(阳性)"] += 1
                elif v == 0:
                    per_cls[0]["0(阴性显式)"] += 1
                elif v < 0:
                    per_cls[0][f"{v}(uncertain)" if v == -1 else f"{v}(其它负)"] += 1
                else:
                    per_cls[0][f"{v}(越界)"] += 1

        log(f"\n  --- {split}: {n_study:,} study, {len(df):,} 行 ---")
        rows = []
        for c in range(1, NUM_CLASSES + 1):
            pos = per_cls[c].get("1(阳性)", 0)
            rows.append((c, pos, pos / max(n_study, 1)))
        log(f"  {'类':>3}  {'阳性 study':>10}  {'占比':>7}")
        for c, pos, frac in rows:
            log(f"  {c:>3}  {pos:>10,}  {frac:>6.2%}")
        extra = per_cls.get(0, Counter())
        if extra:
            log(f"  非阳性标签取值：{dict(extra)}")
        else:
            log("  非阳性标签取值：无（全是 1..10 的阳性子串）")
        neg = sum(1 for n in n_lab_per_study if n == 0)
        log(f"  没有任何标签（空）的 study：{neg:,} / {n_study:,} = {neg/max(n_study,1):.2%}")
        log(f"  每 study 标签数：mean {np.mean(n_lab_per_study):.2f}  "
            f"max {max(n_lab_per_study) if n_lab_per_study else 0}")
        log(f"  最常见的 8 种标签组合：")
        for combo, cnt in combos.most_common(8):
            log(f"    {combo:<24} {cnt:>7,}")
        res[split] = {
            "n_study": n_study, "n_rows": len(df),
            "n_empty_label_study": neg,
            "label_counts_per_study_mean": float(np.mean(n_lab_per_study)),
            "positive_per_class": {str(c): int(p) for c, p, _ in rows},
            "non_positive_tokens": {k: int(v) for k, v in extra.items()},
            "top_combos": {k: int(v) for k, v in combos.most_common(8)},
        }

    # 结论提示（不替人做决定，只把判据摆出来）
    log("")
    tr = res.get("train", {})
    npt = tr.get("non_positive_tokens", {})
    unc = sum(v for k, v in npt.items() if "uncertain" in k)
    log("  【判据】")
    if unc:
        log(f"    ⚠️ 发现 uncertain(-1) 共 {unc} 个 —— 它们现在被 parse_labels 静默丢弃、"
            f"当成阴性在用。若占阳性量级 >1%，必须改成从 loss 里 mask。")
    else:
        log("    ✅ 没有任何 -1 / 非正标签 —— 标签语义是干净的，「标签噪声」这条路可以排除。")
    out["labels"] = res


# ---------------------------------------------------------------------------
# [2] 切分泄漏
# ---------------------------------------------------------------------------
def diagnose_leak(data_dir: Path, out: dict) -> None:
    import pandas as pd

    log("")
    log("=" * 84)
    log("[2] 切分泄漏：三个 split 的 Subject_id 有没有交集")
    log("=" * 84)
    sets: dict[str, set] = {}
    stats: dict[str, dict] = {}
    for split, fn in (("train", "train.csv"), ("valid", "valid.csv"), ("test", "test.csv")):
        p = data_dir / "cxr_first" / fn
        if not p.exists():
            log(f"  ⚠️ 缺 {p}")
            continue
        df = pd.read_csv(p, dtype=str)
        if "Subject_id" not in df.columns:
            log(f"  ⚠️ {fn} 没有 Subject_id 列")
            continue
        s = set(df["Subject_id"].astype(str))
        sets[split] = s
        n_per = df.groupby("Subject_id")["Study_id"].nunique()
        stats[split] = {"n_subject": len(s),
                        "n_study": int(df["Study_id"].nunique()),
                        "study_per_subject_mean": float(n_per.mean()),
                        "study_per_subject_max": int(n_per.max())}
        log(f"  {split:<6} subject {len(s):>6,}  study {df['Study_id'].nunique():>6,}  "
            f"每 subject study 数 mean {n_per.mean():.2f} max {n_per.max()}")

    log("")
    pairs = [("train", "valid"), ("train", "test"), ("valid", "test")]
    verdict = "clean"
    for a, b in pairs:
        if a not in sets or b not in sets:
            continue
        inter = sets[a] & sets[b]
        flag = "✅" if not inter else "❌"
        log(f"  {flag} {a} ∩ {b} = {len(inter):,} 个 subject")
        if inter:
            verdict = "LEAK"
            log(f"      例如：{sorted(inter)[:5]}")
    log("")
    log("  【判据】")
    if verdict == "clean":
        log("    ✅ 三边病人完全不重叠，本地分数与线上同口径，可以继续相信 valid 的方向性。")
    else:
        log("    ❌ 存在病人级重叠 —— 本地分数系统性偏乐观，这也是为什么本地 +0.0003"
            "却线上 +0.12。要么重切，要么以后只信线上。")
    out["leak"] = {"sets": {k: len(v) for k, v in sets.items()},
                   "stats": stats, "verdict": verdict}


# ---------------------------------------------------------------------------
# [3] 本地分辨力
# ---------------------------------------------------------------------------
def _auc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    xs = s[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def diagnose_resolution(data_dir: Path, valid_npz: Path | None, out: dict,
                        n_boot: int = 400) -> None:
    log("")
    log("=" * 84)
    log("[3] 本地分辨力：859 study 上每类 AUC 的 bootstrap 95% CI 有多宽")
    log("=" * 84)
    if valid_npz is None or not valid_npz.exists():
        log("  ⚠️ 没给 --valid-npz，跳过")
        return

    from dataset import load_label_map  # 本脚本与 src/dataset.py 无关，用同目录实现
    d = np.load(valid_npz, allow_pickle=True)
    ids = [k[:-len("__probs")] for k in d.files if k.endswith("__probs")]
    study = [str(s) for s in d["study_ids"]]
    lm = load_label_map(data_dir / "cxr_first" / "valid.csv")
    zero = np.zeros(NUM_CLASSES, dtype=np.float32)
    Y = np.stack([lm.get(s, zero) for s in study])
    P = np.stack([np.asarray(d[f"{r}__probs"], dtype=np.float64) for r in ids])
    mix = P.mean(axis=0)

    log(f"  成员 {len(ids)} 个，study {len(study)} 个；用等权平均做分辨力基准")
    rng = np.random.default_rng(0)
    rows = []
    for c in range(NUM_CLASSES):
        y, s = Y[:, c], mix[:, c]
        a = _auc(y, s)
        n1 = int(y.sum())
        if math.isnan(a):
            log(f"    c{c+1:<2} 跳过（正样例 {n1}）")
            continue
        boot = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(y), len(y))
            if y[idx].sum() in (0, len(idx)):
                continue
            boot.append(_auc(y[idx], s[idx]))
        lo, hi = (np.percentile(boot, [2.5, 97.5]) if boot
                  else (float("nan"), float("nan")))
        rows.append((c + 1, n1, a, lo, hi, (hi - lo) / 2))
        log(f"    c{c+1:<2} 正样例 {n1:>3}  AUC {a:.4f}  95%CI [{lo:.4f}, {hi:.4f}]  "
            f"半宽 ±{(hi-lo)/2:.4f}")
    if not rows:
        return
    halfs = [r[5] for r in rows if not math.isnan(r[5])]
    macro_half = float(np.mean(halfs)) if halfs else float("nan")
    macro = float(np.mean([r[2] for r in rows]))
    log("")
    log(f"  macro-AUC = {macro:.5f}   各类 CI 半宽均值 = ±{macro_half:.4f}")
    # macro 自身的 bootstrap
    m_boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(study), len(study))
        if Y[idx].sum(axis=0).min() == 0:
            continue
        v = [_auc(Y[idx, c], mix[idx, c]) for c in range(NUM_CLASSES)]
        v = [x for x in v if not math.isnan(x)]
        if v:
            m_boot.append(float(np.mean(v)))
    if m_boot:
        lo, hi = np.percentile(m_boot, [2.5, 97.5])
        log(f"  macro 的 95% CI = [{lo:.5f}, {hi:.5f}]  半宽 ±{(hi-lo)/2:.5f}")
        log("")
        log("  【判据】")
        log(f"    本地要「看见」一个改动，Δ 至少要超过 ±{(hi-lo)/2:.4f}（约 "
            f"{(hi-lo)/2*100:.2f} pp）才算超出噪声。这解释了为什么 +0.0003 完全不可测、"
            f"而线上 +0.12 却有反应 —— 线上是 1414 study 且分布不同。")
        out["resolution"] = {"n_study": len(study), "n_members": len(ids),
                             "macro": macro, "macro_ci": [float(lo), float(hi)],
                             "macro_halfwidth": float((hi - lo) / 2),
                             "per_class": [{"class": r[0], "n_pos": r[1], "auc": r[2],
                                            "lo": r[3], "hi": r[4]} for r in rows]}
    else:
        out["resolution"] = {"macro": macro, "note": "bootstrap 全部退化"}


# ---------------------------------------------------------------------------
# [4] stacking
# ---------------------------------------------------------------------------
def diagnose_stacking(data_dir: Path, valid_npz: Path | None, out: dict,
                      n_splits: int = 5, seed: int = 42,
                      test_npz: Path | None = None, out_dir: Path | None = None,
                      submit: bool = False) -> None:
    log("")
    log("=" * 84)
    log("[4] stacking：等权平均 vs 逐类 logistic 回归（5 折 CV，按病人分折）")
    log("=" * 84)
    if valid_npz is None or not valid_npz.exists():
        log("  ⚠️ 没给 --valid-npz，跳过")
        return
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    d = np.load(valid_npz, allow_pickle=True)
    ids = [k[:-len("__probs")] for k in d.files if k.endswith("__probs")]
    study = [str(s) for s in d["study_ids"]]
    P = np.stack([np.asarray(d[f"{r}__probs"], dtype=np.float64) for r in ids])
    df = pd.read_csv(data_dir / "cxr_first" / "valid.csv", dtype=str)
    subj_of = df.drop_duplicates("Study_id").set_index("Study_id")["Subject_id"].to_dict()
    groups = np.array([str(subj_of.get(s, "?")) for s in study])

    from dataset import load_label_map
    lm = load_label_map(data_dir / "cxr_first" / "valid.csv")
    zero = np.zeros(NUM_CLASSES, dtype=np.float32)
    Y = np.stack([lm.get(s, zero) for s in study])

    log(f"  成员 {len(ids)}，study {len(study)}，病人 {len(set(groups))}")
    base = float(np.mean([roc_auc_score(Y[:, c], P[:, :, c].mean(0))
                          for c in range(NUM_CLASSES)
                          if 0 < Y[:, c].sum() < len(Y)]))
    log(f"  基准（等权平均）macro-AUC = {base:.5f}")

    gkf = GroupKFold(n_splits=n_splits)
    per_class_auc: list[float] = []
    for c in range(NUM_CLASSES):
        y = Y[:, c]
        if not (0 < y.sum() < len(y)):
            continue
        X = P[:, :, c].T                     # (N, M)
        oof = np.zeros(len(y))
        ok = True
        for tr, te in gkf.split(X, y, groups):
            if y[tr].sum() == 0 or y[tr].sum() == len(tr):
                ok = False
                break
            clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        if not ok:
            continue
        per_class_auc.append(float(roc_auc_score(y, oof)))
    if not per_class_auc:
        log("  ⚠️ 各类正样例太少，CV 无法进行")
        return
    st = float(np.mean(per_class_auc))
    log(f"  stacking（5 折 GroupKFold）macro-AUC = {st:.5f}")
    log(f"  Δ(stack − 等权) = {st - base:+.5f}")
    log("")
    log("  【判据】")
    log(f"    Δ ≥ +0.002 → 值得用 stacking 出提交（但必须用同一套 CV 折训练最终权重，"
        f"否则 859 study 上直接拟合 15 个权重就是过拟合）；")
    log(f"    Δ 在 ±0.002 内 → 等权平均已经够好，融合方式不是瓶颈；")
    log(f"    Δ < −0.002 → stacking 在这么小的验证集上只会更糟，放弃。")
    out["stacking"] = {"n_members": len(ids), "base_macro": base,
                       "stack_macro": st, "delta": st - base,
                       "n_splits": n_splits}

    # ---- 可选：Δ 达标就直接把 stacking 版 CSV 出出来 ----
    if not submit:
        return
    if st - base < 0.002:
        log("")
        log(f"  Δ={st-base:+.5f} < +0.002，按判据不出 stacking CSV（等权已经够好）")
        return
    if test_npz is None or not test_npz.exists():
        log(f"  ⚠️ 没给可用的 --test-npz，无法出 CSV")
        return
    log("")
    log("=" * 84)
    log("[4b] Δ 达标 → 用全 valid 训 logistic，应用到 test，出 CSV")
    log("=" * 84)
    dt = np.load(test_npz, allow_pickle=True)
    t_ids = [k[:-len("__probs")] for k in dt.files if k.endswith("__probs")]
    t_study = [str(s) for s in dt["study_ids"]]
    common = [r for r in ids if r in set(t_ids)]
    if len(common) != len(ids):
        log(f"  ⚠️ test 里缺这些成员的概率，只能不用它们：{sorted(set(ids)-set(common))}")
    Pt = np.stack([np.asarray(dt[f"{r}__probs"], dtype=np.float64) for r in common])
    Pv = np.stack([np.asarray(d[f"{r}__probs"], dtype=np.float64) for r in common])
    log(f"  最终权重用 {len(common)} 个成员在全部 {len(study)} 个 valid study 上训练")

    fused = np.zeros((len(t_study), NUM_CLASSES), dtype=np.float64)
    for c in range(NUM_CLASSES):
        y = Y[:, c]
        Xv = Pv[:, :, c].T
        Xt = Pt[:, :, c].T
        if not (0 < y.sum() < len(y)):
            fused[:, c] = Xt.mean(axis=1)          # 该类退化为等权
            log(f"    c{c+1} 正样例 {int(y.sum())}，退化等权")
            continue
        clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")
        clf.fit(Xv, y)
        fused[:, c] = clf.predict_proba(Xt)[:, 1]
    log(f"  stacking 融合完成，test study {len(t_study)}")

    import pandas as pd
    subj = pd.read_csv(data_dir / "cxr_first" / "test.csv", dtype=str) \
        .drop_duplicates("Study_id").set_index("Study_id")["Subject_id"].to_dict()
    od = out_dir or Path(".")
    od.mkdir(parents=True, exist_ok=True)
    cp = od / "submission_stacking.csv"
    import csv as _csv
    with open(cp, "w", encoding="utf-8", newline="") as fh:
        w = _csv.writer(fh, lineterminator="\n")
        w.writerow(["Subject_id", "Study_id", "Predict_class", "Probability"])
        for k, sid in enumerate(t_study):
            for c in range(NUM_CLASSES):
                w.writerow([subj.get(sid, ""), sid, c + 1, f"{fused[k, c]:.6f}"])
    log(f"  -> {cp}  ({cp.stat().st_size/1024:.0f} KB, "
        f"{len(t_study)*NUM_CLASSES:,} 行)")
    out["stacking"]["csv"] = str(cp)


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="数据与决策面诊断（标签/泄漏/分辨力/stacking）")
    ap.add_argument("--data-dir", required=True, help="含 cxr_first/ 的目录")
    ap.add_argument("--valid-npz", default=None, help="15 成员的 valid 概率 npz")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", nargs="+", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--test-npz", default=None,
                    help="15 成员的 test 概率 npz，出 stacking CSV 时要用")
    ap.add_argument("--stack-submit", action="store_true",
                    help="若 [4] 的 Δ≥+0.002，就用全 valid 训 logistic 并出 stacking 版 CSV")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = Path(args.valid_npz) if args.valid_npz else None

    # 让 `from dataset import load_label_map` 能找到：本脚本跑在仓库根，
    # src/ 不在 sys.path 时直接把 src 加进去
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

    res: dict = {"data_dir": str(data_dir),
                 "valid_npz": str(npz) if npz else None,
                 "only": args.only}
    todo = {
        1: lambda: diagnose_labels(data_dir, res),
        2: lambda: diagnose_leak(data_dir, res),
        3: lambda: diagnose_resolution(data_dir, npz, res, args.n_boot),
        4: lambda: diagnose_stacking(data_dir, npz, res, args.n_splits,
                                     test_npz=(Path(args.test_npz) if args.test_npz else None),
                                     out_dir=out_dir,
                                     submit=bool(args.stack_submit)),
    }
    failed = []
    for k in sorted(set(args.only)):
        if k not in todo:
            log(f"[skip] 没有第 {k} 项")
            continue
        try:
            todo[k]()
        except Exception as exc:
            log(f"[FAIL] 第 {k} 项异常: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            failed.append(k)

    (out_dir / "diagnose.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log("")
    log(f"已写 {out_dir / 'diagnose.json'}")
    if failed:
        log(f"[FAIL] {len(failed)} 项没跑成：{failed}")
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc()
        log(f"[INTERNAL] diagnose.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(3)
