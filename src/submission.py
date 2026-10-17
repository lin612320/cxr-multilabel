"""src/submission.py — 提交文件的写入与校验。

为什么单独成模块：**校验必须能脱离模型和 torch 独立运行。**
上传前你只想确认「这个 csv 格式对不对」，不该为此加载 27 MB 权重。

官方格式（2026-10-16 群内更新后）
--------------------------------
    Subject_id, Study_id, Predict_class, Probability[, Gate]

    · 每个 Study_id **必须输出全部 10 个类别**，即固定 10 行
    · Predict_class 取值 1–10
    · Probability ∈ [0,1]
    · Gate 仅当阈值 ≠ 0.5 时追加，用于说明分类阈值

⚠️ `Subject_id` 列：官网示例图里有，正文文字漏写了。必须输出。

test 共 1414 个 study ⇒ 提交文件固定 14,140 行（+1 表头）。

单独校验已有文件：
    python -m src.submission --check submission.csv --test-csv D:/cxr_data/cxr_first/test.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

NUM_CLASSES = 10
BASE_COLUMNS = ["Subject_id", "Study_id", "Predict_class", "Probability"]
GATE_COLUMN = "Gate"
PROB_DECIMALS = 6


def log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "utf-8"
        print(msg.encode(enc, "replace").decode(enc, "replace"), flush=True)


# --------------------------------------------------------------------------
# 写入
# --------------------------------------------------------------------------

def write_submission(path: str | Path, study_ids: list[str],
                     study_subjects: list[str], probs,
                     thresholds: list[float] | None = None) -> Path:
    """写提交文件。

    study_ids / study_subjects: 长度 N，按同一顺序
    probs: (N, 10) 的 study 级概率
    thresholds: 长度 10 的每类阈值；None 表示全部 0.5（此时不写 Gate 列）
    """
    import numpy as np

    path = Path(path)
    probs = np.asarray(probs, dtype=np.float64)
    n = len(study_ids)
    if probs.shape != (n, NUM_CLASSES):
        raise ValueError(f"probs 形状 {probs.shape} 与 study 数 {n} 不符")
    if len(study_subjects) != n:
        raise ValueError("study_subjects 长度与 study_ids 不符")
    if not np.isfinite(probs).all():
        raise ValueError("probs 含 NaN/Inf —— 拒绝写出，先修模型输出")

    with_gate = thresholds is not None
    if with_gate and len(thresholds) != NUM_CLASSES:
        raise ValueError(f"thresholds 长度应为 {NUM_CLASSES}")

    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="" + lineterminator="\n"：跨平台写出同一份字节
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(BASE_COLUMNS + ([GATE_COLUMN] if with_gate else []))
        for k in range(n):
            sid, sub = study_ids[k], study_subjects[k]
            for c in range(NUM_CLASSES):
                row = [sub, sid, c + 1, f"{probs[k, c]:.{PROB_DECIMALS}f}"]
                if with_gate:
                    row.append(f"{thresholds[c]:.4g}")
                w.writerow(row)
    return path


# --------------------------------------------------------------------------
# 校验
# --------------------------------------------------------------------------

def validate_submission(path: str | Path,
                        test_csv: str | Path | None = None) -> list[str]:
    """返回问题列表；空列表 = 通过。不依赖 torch，可单独调用。"""
    import pandas as pd

    path = Path(path)
    problems: list[str] = []
    if not path.exists():
        return [f"文件不存在: {path}"]

    # BOM 会让不少上传系统把首列表头读成 '\ufeffSubject_id'
    raw = path.read_bytes()
    if raw[:3] == b"\xef\xbb\xbf":
        problems.append("文件带 UTF-8 BOM，首列表头会被读成 '\\ufeffSubject_id'")

    df = pd.read_csv(path, dtype={"Study_id": str, "Subject_id": str})
    cols = list(df.columns)
    if cols[:4] != BASE_COLUMNS:
        problems.append(f"表头前四列应为 {BASE_COLUMNS}，实际 {cols[:4]}")
        return problems
    has_gate = GATE_COLUMN in cols
    if has_gate and cols != BASE_COLUMNS + [GATE_COLUMN]:
        problems.append(f"含 Gate 列时表头应为 {BASE_COLUMNS + [GATE_COLUMN]}，实际 {cols}")

    # 基本类型与范围
    df["Predict_class"] = df["Predict_class"].astype(int)
    if not df["Predict_class"].between(1, NUM_CLASSES).all():
        bad = df.loc[~df["Predict_class"].between(1, NUM_CLASSES), "Predict_class"].unique()
        problems.append(f"Predict_class 越界（应在 1–{NUM_CLASSES}）：{sorted(bad)[:5]}")
    if df["Probability"].isna().any():
        problems.append(f"Probability 有 {int(df['Probability'].isna().sum())} 个空值")
    if not df["Probability"].between(0, 1).all():
        problems.append("Probability 存在超出 [0,1] 的值")

    # 每个 study 恰好 10 行且类别齐全
    grp = df.groupby("Study_id", sort=False)
    counts = grp.size()
    bad_cnt = counts[counts != NUM_CLASSES]
    if len(bad_cnt):
        problems.append(f"{len(bad_cnt)} 个 Study_id 的行数不是 {NUM_CLASSES}，"
                        f"例如 {list(bad_cnt.index[:3])} -> {list(bad_cnt.values[:3])}")

    dup = df.duplicated(subset=["Study_id", "Predict_class"]).sum()
    if dup:
        problems.append(f"存在 {int(dup)} 行 (Study_id, Predict_class) 重复")

    # 每个 study 的类别集合应为 {1..10}
    want = set(range(1, NUM_CLASSES + 1))
    bad_set = [sid for sid, g in df.groupby("Study_id", sort=False)
               if set(g["Predict_class"]) != want]
    if bad_set:
        problems.append(f"{len(bad_set)} 个 Study_id 的类别集合不完整，例如 {bad_set[:3]}")

    # Subject_id 与 Study_id 的对应关系必须与 test.csv 一致
    if test_csv is not None:
        t = pd.read_csv(test_csv, dtype=str)
        truth = t.drop_duplicates("Study_id").set_index("Study_id")["Subject_id"]
        got = grp["Subject_id"].first()
        missing = sorted(set(truth.index) - set(got.index))
        extra = sorted(set(got.index) - set(truth.index))
        if missing:
            problems.append(f"缺少 {len(missing)} 个 study，例如 {missing[:3]}")
        if extra:
            problems.append(f"多出 {len(extra)} 个 study，例如 {extra[:3]}")
        common = [s for s in got.index if s in truth.index]
        mismatch = [s for s in common if got[s] != truth[s]]
        if mismatch:
            problems.append(f"{len(mismatch)} 个 study 的 Subject_id 与 test.csv 不一致，"
                            f"例如 {mismatch[:3]}")
        if not missing and not extra:
            expected_rows = len(truth) * NUM_CLASSES
            if len(df) != expected_rows:
                problems.append(f"总行数应为 {expected_rows}，实际 {len(df)}")

    return [p for p in problems if p]


# --------------------------------------------------------------------------
# 命令行自检
# --------------------------------------------------------------------------

def _main() -> int:
    ap = argparse.ArgumentParser(description="提交文件格式校验（不依赖 torch）")
    ap.add_argument("--check", required=True, help="待校验的 submission.csv")
    ap.add_argument("--test-csv", default=None, help="官方 test.csv，用于交叉核对")
    args = ap.parse_args()

    problems = validate_submission(args.check, args.test_csv)
    log("=" * 70)
    log(f"SUBMISSION CHECK  {args.check}")
    log("=" * 70)
    if not problems:
        log("SUBMISSION OK")
        return 0
    for p in problems:
        log("  [FAIL] " + p)
    log("SUBMISSION INVALID")
    return 1


if __name__ == "__main__":
    sys.exit(_main())
