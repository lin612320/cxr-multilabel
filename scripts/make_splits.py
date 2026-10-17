#!/usr/bin/env python3
"""make_splits.py — 生成患者级 5 折交叉验证切分。

为什么必须按患者切：
    同一患者的不同 study 是同一人在不同时间的片子，胸廓形状、骨质、心脏轮廓
    高度相似。若按图片随机切，模型在训练时已经"见过这个人"，验证分数虚高，
    而线上崩盘。这种错误从内部看不出来 —— 本地分数会很漂亮。

为什么切分文件不入 git：
    它含 Study_id，属于比赛元数据，官网禁止传播。

两边怎么对齐：
    固定随机种子 + 无时间戳 + 排序输出 ⇒ 两台机器上生成的文件逐字节相同，
    md5 自然一致。gate.py 校验的正是这个 md5。

用法：
    python scripts/make_splits.py --data D:\\cxr_data\\cxr_first --out splits/cv5.json
    python scripts/make_splits.py --data ... --out ... --folds 5 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CLASS_IDS = list(range(1, 11))


def log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "utf-8"
        print(msg.encode(enc, "replace").decode(enc, "replace"), flush=True)


def parse_labels(s: str) -> list[int]:
    """标签字段是分号分隔的多标签串，如 '7;6;9'。不能用逗号切（逗号是列分隔符）。"""
    s = str(s).strip()
    if not s or s.lower() == "nan":
        return []
    return [int(p) for p in s.split(";") if p.strip().isdigit()]


def load_studies(csv_path: Path) -> pd.DataFrame:
    """返回 study 级表：Study_id / Subject_id / labels / n_images。"""
    df = pd.read_csv(csv_path, dtype=str)
    for col in ("Study_id", "Subject_id", "Predict_class"):
        if col not in df.columns:
            raise ValueError(f"{csv_path.name} 缺少必需列: {col}")

    g = df.groupby("Study_id", sort=True)
    out = pd.DataFrame({
        "Subject_id": g["Subject_id"].first(),
        "n_images": g.size(),
        "labels": g["Predict_class"].agg(lambda s: sorted({t for v in s for t in parse_labels(v)})),
    }).reset_index()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="患者级 K 折切分")
    ap.add_argument("--data", required=True, help="解压后的 cxr_first 目录")
    ap.add_argument("--out", required=True, help="输出 json 路径")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.data)
    # 兼容两种传法：给父目录（含 cxr_first/）或直接给 cxr_first 本身。
    # make_cache.py / train.py 要的是父目录，这里自动对齐，免得每个站点都要
    # 踩一次「路径多一层 / 少一层」。
    if (root / "cxr_first" / "train.csv").exists():
        root = root / "cxr_first"
    train_csv = root / "train.csv"
    if not train_csv.exists():
        log(f"[FAIL] 找不到 {train_csv}")
        log(f"       检查 --data 指向的是否为数据根目录或 cxr_first 目录")
        return 2

    studies = load_studies(train_csv)
    n_study, n_subj = len(studies), studies["Subject_id"].nunique()
    log("=" * 76)
    log(f"训练集  {n_study:,} study / {n_subj:,} 患者 / {n_study / n_subj:.2f} study 每患者")
    log("=" * 76)

    # ---- 分层键：取该 study 所含「全局最稀有」的类别 ----
    # 让稀有类在各折均匀分布，这是 Macro-AUC 稳定的前提。
    # 不直接用标签组合做键 —— 组合数太多，分层会退化成随机切。
    label_freq: Counter[int] = Counter()
    for labs in studies["labels"]:
        for c in labs:
            label_freq[c] += 1

    def rarest(labs: list[int]) -> int:
        return min(labs, key=lambda c: (label_freq[c], c)) if labs else 0

    studies["stratum"] = studies["labels"].apply(rarest)
    log("稀有度顺序（study 级正样本数，升序）：")
    for c, n in sorted(label_freq.items(), key=lambda kv: kv[1]):
        log(f"  class {c:>2}  {n:>6,}  study  ({n / n_study * 100:5.2f}%)")

    # ---- 切分 ----
    X = np.zeros(len(studies))
    y = studies["stratum"].to_numpy()
    groups = studies["Subject_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    study_ids = studies["Study_id"].to_numpy()
    folds: list[dict] = []
    for i, (tr, va) in enumerate(sgkf.split(X, y, groups)):
        folds.append({
            "fold": i,
            "train_studies": sorted(study_ids[tr].tolist()),
            "val_studies": sorted(study_ids[va].tolist()),
        })

    # ---- 校验（这几条不过就不许落盘）----
    problems: list[str] = []
    subj_of = dict(zip(studies["Study_id"], studies["Subject_id"]))
    seen_val: Counter[str] = Counter()
    for f in folds:
        tr_subj = {subj_of[s] for s in f["train_studies"]}
        va_subj = {subj_of[s] for s in f["val_studies"]}
        inter = tr_subj & va_subj
        if inter:
            problems.append(f"fold {f['fold']}: 患者交集 {len(inter)} 个（泄漏！）")
        seen_val.update(f["val_studies"])

    dup = [s for s, c in seen_val.items() if c > 1]
    if dup:
        problems.append(f"{len(dup)} 个 study 在多折中被验证过")
    missing = set(studies["Study_id"]) - set(seen_val)
    if missing:
        problems.append(f"{len(missing)} 个 study 从未被验证过")

    if problems:
        log("")
        log("[FAIL] 切分校验不通过：")
        for p in problems:
            log("  - " + p)
        return 1

    # ---- 统计与展示 ----
    lab_of = dict(zip(studies["Study_id"], studies["labels"]))
    per_fold_cls = []
    for f in folds:
        cnt = Counter()
        for s in f["val_studies"]:
            for c in lab_of[s]:
                cnt[c] += 1
        per_fold_cls.append(cnt)

    log("")
    log("每折验证集概况")
    log("-" * 76)
    log(f"{'fold':<6}{'val study':>11}{'val 患者':>10}   " + " ".join(f"c{c:<4}" for c in CLASS_IDS))
    for f, cnt in zip(folds, per_fold_cls):
        nsubj = len({subj_of[s] for s in f["val_studies"]})
        row = " ".join(f"{cnt.get(c, 0):<5}" for c in CLASS_IDS)
        log(f"{f['fold']:<6}{len(f['val_studies']):>11,}{nsubj:>10,}   {row}")

    log("")
    log("各类别跨折均衡性（验证集正样本数）")
    log("-" * 76)
    worst_ratio = 1.0
    for c in CLASS_IDS:
        vals = [cnt.get(c, 0) for cnt in per_fold_cls]
        lo, hi = min(vals), max(vals)
        ratio = (hi / lo) if lo > 0 else float("inf")
        worst_ratio = max(worst_ratio, ratio) if lo > 0 else worst_ratio
        flag = "  <-- 偏" if (lo < 50 or ratio > 1.35) else ""
        log(f"  class {c:>2}  min {lo:>4}  max {hi:>4}  max/min {ratio:5.2f}{flag}")
    log("")
    log(f"最差 max/min 比 = {worst_ratio:.2f}")

    # ---- 与官方 split 的形态对照 ----
    log("")
    log("形态对照（每患者 study 数）")
    log("-" * 76)
    log(f"  本地 CV 验证折 : {np.mean([len(f['val_studies']) for f in folds]) / np.mean([len({subj_of[s] for s in f['val_studies']}) for f in folds]):.2f}")
    for name, fn in (("官方 valid", "valid.csv"), ("官方 test", "test.csv")):
        p = root / fn
        if p.exists():
            d = pd.read_csv(p, dtype=str)
            log(f"  {name:<14}: {len(d) / d['Study_id'].nunique():.2f} 图/study, "
                f"{d['Study_id'].nunique() / d['Subject_id'].nunique():.2f} study/患者")

    # ---- 落盘（无时间戳，保证两台机器字节一致）----
    payload = {
        "version": "cv5_v1",
        "seed": args.seed,
        "n_folds": args.folds,
        "stratify_key": "rarest_positive_label",
        "source": "cxr_first/train.csv",
        "n_studies": int(n_study),
        "n_subjects": int(n_subj),
        "class_ids": CLASS_IDS,
        "folds": folds,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 必须写字节而不是 write_text：Windows 上 write_text 会把 \n 翻译成 \r\n，
    # 导致「内存里算的 md5」和「磁盘上的 md5」不一致。后果是 Windows 侧与
    # Linux 侧对同一份切分算出不同的 md5，gate.py 会把整批拦掉。
    # 用紧凑分隔符同时把文件从 1.8 MB 压到 ~500 KB。
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    out.write_bytes(text.encode("utf-8"))
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()

    log("")
    log("=" * 76)
    log(f"已写入 {out}")
    log(f"MD5    {digest}")
    log("=" * 76)
    log("⚠️ 这个 md5 要填进 batch_manifest.json 的 data_split.md5，")
    log("   黄建豪那边跑同一个脚本、同一个 seed，产出的 md5 必须完全相同。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log(f"[INTERNAL] make_splits.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(3)
