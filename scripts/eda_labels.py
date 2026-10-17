#!/usr/bin/env python3
"""eda_labels.py — 标签分布 EDA。

回答三个决定技术路线的问题：
  1. 10 个类别的长尾有多严重（决定 loss 与采样策略）
  2. 多标签共现强不强（决定要不要建模标签相关性）
  3. study / subject 层的图数分布（决定多图聚合与切分策略）

关键事实：标签是 **study 级**的，同一 Study_id 的多张图共享同一组标签；
标签字段是 **分号分隔**的多标签串（如 `7;6;9`），不能用逗号切。

用法：
    python scripts/eda_labels.py --data D:\\cxr_data\\cxr_first
    python scripts/eda_labels.py --data ... --out reports/label_eda.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

CLASS_NAMES = {
    1: "纵隔心影增大", 2: "气胸", 3: "肺部实变", 4: "肺炎", 5: "肺水肿",
    6: "心影扩大", 7: "肺不张", 8: "肺部阴影", 9: "胸腔积液", 10: "无异常发现",
}


def log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "utf-8"
        print(msg.encode(enc, "replace").decode(enc, "replace"), flush=True)


def parse_labels(s: str) -> list[int]:
    s = str(s).strip()
    if not s or s.lower() == "nan":
        return []
    out: list[int] = []
    for part in s.split(";"):
        part = part.strip()
        if part.isdigit():
            out.append(int(part))
    return out


def bar(n: int, nmax: int, width: int = 28) -> str:
    if nmax <= 0:
        return ""
    k = int(round(n / nmax * width))
    return "#" * max(k, 0)


def analyse(csv_path: Path, split: str) -> dict:
    df = pd.read_csv(csv_path, dtype=str)
    log("")
    log("=" * 78)
    log(f"{split.upper()}   {csv_path.name}   行数 {len(df):,}")
    log("=" * 78)

    res: dict = {"split": split, "csv": csv_path.name, "rows": len(df)}

    # ---- 结构计数 ----
    n_img = len(df)
    n_study = df["Study_id"].nunique()
    n_subj = df["Subject_id"].nunique()
    res.update(images=n_img, studies=n_study, subjects=n_subj,
               images_per_study=round(n_img / max(n_study, 1), 3),
               studies_per_subject=round(n_study / max(n_subj, 1), 2))
    log(f"图 {n_img:,} ／ study {n_study:,} ／ 患者 {n_subj:,}"
        f"　（{n_img / max(n_study, 1):.2f} 图/study，{n_study / max(n_subj, 1):.2f} study/患者）")

    has_label = "Predict_class" in df.columns
    if not has_label:
        log("（无 Predict_class 列 —— 测试集，跳过标签分析）")
        res["has_label"] = False
        return res
    res["has_label"] = True

    # ---- study 级标签（同 study 多图应一致，顺便校验）----
    per_study = (df.groupby("Study_id")["Predict_class"]
                   .agg(lambda s: sorted(set(s.astype(str))))
                   .reset_index())
    inconsistent = int((per_study["Predict_class"].apply(len) > 1).sum())
    study_labels = {r.Study_id: parse_labels(r.Predict_class[0])
                    for r in per_study.itertuples(index=False)}
    res["studies_with_inconsistent_image_labels"] = inconsistent
    log(f"标签一致性：同 study 多图标签不一致的 study 数 = {inconsistent}"
        + ("（符合预期：标签是 study 级的）" if inconsistent == 0 else " ⚠️ 需核查"))

    # ---- 每类正样本数（study 级）----
    counts = Counter()
    for labs in study_labels.values():
        for c in labs:
            counts[c] += 1
    total = len(study_labels)
    ordered = sorted(counts.items(), key=lambda kv: -kv[1])
    nmax = ordered[0][1] if ordered else 0

    log("")
    log(f"{'id':<4}{'类别':<12}{'study 数':>9}{'占比':>9}  分布")
    log("-" * 78)
    for cid, n in ordered:
        log(f"{cid:<4}{CLASS_NAMES.get(cid, '?'):<12}{n:>9,}{n / total * 100:>8.2f}%  {bar(n, nmax)}")
    res["class_counts"] = {str(k): v for k, v in ordered}
    res["class_prevalence"] = {str(k): round(v / total, 4) for k, v in ordered}

    if ordered:
        hi, lo = ordered[0][1], ordered[-1][1]
        log("")
        log(f"长尾比（最多/最少）= {hi:,} / {lo:,} = {hi / max(lo, 1):.1f} : 1")

    # ---- 标签基数分布 ----
    card = Counter(len(v) for v in study_labels.values())
    log("")
    log("每个 study 的标签个数（study 级）")
    log("-" * 78)
    for k in sorted(card):
        log(f"  {k} 个标签：{card[k]:>7,} study  ({card[k] / total * 100:5.2f}%)")
    res["label_cardinality"] = {str(k): v for k, v in sorted(card.items())}

    # ---- 共现矩阵（Top 类别两两共现）----
    ids = [c for c, _ in ordered]
    co = Counter()
    for labs in study_labels.values():
        ls = [c for c in labs if c in ids]
        for i in range(len(ls)):
            for j in range(i + 1, len(ls)):
                co[(min(ls[i], ls[j]), max(ls[i], ls[j]))] += 1
    top_co = co.most_common(12)
    log("")
    log("最强的标签共现（Top 12）")
    log("-" * 78)
    for (a, b), n in top_co:
        pair_support = n / total * 100
        log(f"  {a:>2} + {b:<2} ({CLASS_NAMES.get(a,'?')} + {CLASS_NAMES.get(b,'?')})"
            f"  {n:>6,} study  {pair_support:5.2f}%")
    res["top_cooccurrence"] = [
        {"a": a, "b": b, "count": n, "pct": round(n / total * 100, 4)} for (a, b), n in top_co]

    # ---- 每患者 study 数 ----
    sp = df.groupby("Subject_id")["Study_id"].nunique()
    res["studies_per_subject_dist"] = {
        "mean": round(float(sp.mean()), 3), "median": int(sp.median()),
        "max": int(sp.max()), "n_subjects": int(len(sp))}
    log("")
    log(f"每患者 study 数：mean {sp.mean():.2f} / median {sp.median():.0f} / max {sp.max()}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="标签分布 EDA")
    ap.add_argument("--data", required=True, help="解压后的 cxr_first 目录")
    ap.add_argument("--out", default=None, help="可选：把结果写成 json")
    args = ap.parse_args()

    root = Path(args.data)
    if not root.is_dir():
        log(f"[FAIL] 目录不存在: {root}")
        return 2

    all_res = []
    for split, fn in (("train", "train.csv"), ("valid", "valid.csv"), ("test", "test.csv")):
        p = root / fn
        if p.exists():
            all_res.append(analyse(p, split))
        else:
            log(f"[WARN] 缺少 {p}")

    if args.out:
        outp = Path(args.out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")
        log("")
        log(f"-> {outp}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log(f"[INTERNAL] eda_labels.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(3)
