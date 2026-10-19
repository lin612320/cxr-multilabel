#!/usr/bin/env python3
"""src/calibrate.py — 一份权重，三个分数。用来校准「本地分数 ↔ 线上分数」。

背景
----
线上第 2 次提交 73.80，本地 fold-0 CV 79.67，差 5.87 分。
测试集自身的抽样标准误只有 0.77 分，所以这是结构性偏差。
本机已查明其中 **43%** 来自数据组成偏移：

    只AP/单图   fold-0 占 46.0%   test 占 51.8%   宏平均 AUC 仅 0.7430
    含PA/多图   fold-0 占 35.9%   test 占 25.0%   宏平均 AUC 达 0.8439

同一份权重，两个组差 **10 分**，而 test 更偏向难的那一组。
所以「原始 fold-0 分数」这把尺子从一开始就配错了组成。

本脚本对每份权重输出三个数
--------------------------
  ① official_valid     官方 valid 859 study。从未参与训练、主办方标注、
                       与 train 零患者重叠 ⇒ 它是「另一个 test」。
  ② fold0_raw          我们一直用的 fold-0 原始分数。
  ③ fold0_testmatched  fold-0 按 **test 的 体位 × 图数 联合组成** 重加权。
                       这个数与线上同分布 ⇒ **以后判断模型好坏只看它**。

判据
----
用上线过的权重（批次A-04，fold0=0.796671，线上=0.7380）跑一遍：

  · 若 ③ ≈ 0.77，而 ① ≈ 0.79  ⇒ 组成加权是对的，尺子基本修好；
    剩余 3–4 分指向 best-epoch 选择偏差或 test 患者群体本身更难。
  · 若 ③ 仍 ≈ 0.79            ⇒ 组成加权没用，5.87 分另有原因，
    必须转向 ①（官方 valid）找答案。
  · 若 ① 明显低于 ②（比如 0.74）⇒ 我们的验证协议整体偏乐观，
    此前所有基于 fold-0 的结论都要重审，模型选择改用 ①。

用法
----
    python src/calibrate.py \\
        --ckpt results/batch_20261017_a/04_swin_t_384_pretrained/best.pth \\
        --cache-dir "$CXR_CACHE_384" --data-dir "$CXR_DATA" \\
        --folds "$CXR_SPLIT" --fold 0 \\
        --out results/calibration_batchA04.json

⚠️ 全部 --ckpt 必须与 --cache-dir 分辨率一致，脚本会逐个核对并在不符时直接失败。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset import CXRCache, build_datasets  # noqa: E402
from src.train import (NUM_CLASSES, build_model, evaluate, git_commit,  # noqa: E402
                       json_safe, log, study_labels_from)

GROUP_ORDER = ["含PA", "只AP", "只侧位", "未知"]
MIN_CELL = 30          # 组内 study 少于这个数就不单独估 AUC，权重并入可估部分


# --------------------------------------------------------------------------
# 体位分组
# --------------------------------------------------------------------------
def _classify(views) -> str:
    v = {str(x).upper() for x in views if isinstance(x, str) and x and x != "nan"}
    if v & {"PA", "PA LLD"}:
        return "含PA"
    if "AP" in v:
        return "只AP"
    if v & {"LATERAL", "LL"}:
        return "只侧位"
    return "未知"


def study_view_groups(csv_path: Path) -> dict[str, str]:
    d = pd.read_csv(csv_path, dtype=str)
    out: dict[str, str] = {}
    for sid, g in d.groupby("Study_id"):
        out[str(sid)] = _classify(list(g["ViewPosition"].dropna()))
    return out


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------
def per_class_auc(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    out = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        if 0 < y[:, c].sum() < len(y):
            out[c] = roc_auc_score(y[:, c], p[:, c])
    return out


def macro_of(aucs: np.ndarray) -> float:
    v = aucs[~np.isnan(aucs)]
    return float(v.mean()) if len(v) else float("nan")


def fmt(x) -> str:
    """数值或 None → 固定 6 位小数的字符串，None 显示为破折号。"""
    return "—" if x is None else f"{x:.6f}"


def fmt_delta(x, base) -> str:
    """x − base 的带符号显示；x 为 None 时显示破折号。"""
    return "—" if x is None else f"{x - base:+.6f}"


def aggregate(img_probs: np.ndarray, img_sidx: np.ndarray, n_study: int,
              how: str = "max") -> np.ndarray:
    if how == "mean":
        acc = np.zeros((n_study, NUM_CLASSES))
        cnt = np.zeros(n_study)
        np.add.at(acc, img_sidx, img_probs)
        np.add.at(cnt, img_sidx, 1.0)
        return acc / np.maximum(cnt, 1.0)[:, None]
    out = np.zeros((n_study, NUM_CLASSES))
    np.maximum.at(out, img_sidx, img_probs)
    return out


def test_matched(y: np.ndarray, p: np.ndarray, cells_val: np.ndarray,
                 test_cell_counts: Counter) -> dict:
    """按 test 的单元格组成给分组 AUC 重加权。

    单元格 = (体位分组, 单图/多图)。必须联合起来看：
    「只AP」的 study 绝大多数只有 1 张图，只看体位会把「单图更难」
    误判成「AP 更难」。
    """
    n_test = sum(test_cell_counts.values()) or 1
    cells: dict[str, float] = {}
    detail = []
    for cname in sorted(set(cells_val.tolist())):
        m = cells_val == cname
        w = test_cell_counts.get(cname, 0) / n_test
        if m.sum() < MIN_CELL or w == 0:
            detail.append({"cell": cname, "n_val": int(m.sum()),
                           "test_weight": round(w, 4), "auc": None,
                           "note": "样本太少或无 test 权重，跳过"})
            continue
        a = macro_of(per_class_auc(y[m], p[m]))
        cells[cname] = a
        detail.append({"cell": cname, "n_val": int(m.sum()),
                       "test_weight": round(w, 4), "auc": round(a, 6)})
    wsum = sum(test_cell_counts.get(c, 0) / n_test for c in cells)
    if not cells or wsum == 0:
        return {"macro_auc": None, "coverage": 0.0, "cells": detail}
    val = sum(a * (test_cell_counts.get(c, 0) / n_test) for c, a in cells.items()) / wsum
    return {"macro_auc": float(val), "coverage": float(wsum), "cells": detail}


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
@torch.no_grad()
def infer(model: torch.nn.Module, loader: DataLoader, device: torch.device,
          agg: str) -> tuple[np.ndarray, np.ndarray]:
    """跑一遍推理，返回 (study 级概率, 每个 study 的图数)。"""
    model.eval()
    chunks, sidx = [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        with torch.amp.autocast("cuda", dtype=torch.float16,
                                enabled=device.type == "cuda"):
            logits = model(x)
        chunks.append(torch.sigmoid(logits).float().cpu().numpy())
        sidx.append(batch["study_idx"].numpy())
    probs = np.concatenate(chunks)
    si = np.concatenate(sidx)
    n_st = int(si.max()) + 1
    return aggregate(probs, si, n_st, agg), np.bincount(si, minlength=n_st)


def main() -> int:
    ap = argparse.ArgumentParser(description="一份权重三个分数：官方valid / fold0 / test配平")
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--data-dir", default=os.environ.get("CXR_DATA"))
    ap.add_argument("--folds", default=os.environ.get("CXR_SPLIT"),
                    help="cv5.json；默认读环境变量 CXR_SPLIT")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--agg", default="max", choices=["max", "mean"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not args.data_dir:
        log("[FAIL] 没有 --data-dir，也没有环境变量 CXR_DATA")
        return 2
    if not args.folds:
        log("[FAIL] 没有 --folds，也没有环境变量 CXR_SPLIT")
        return 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = CXRCache(args.cache_dir)
    cache_size = int(cache.size)
    data_dir = Path(args.data_dir)

    # 两个数据集：官方 valid（859 study）/ fold-N 验证集（3,703 study）
    ds_off = build_datasets(args.cache_dir, data_dir, None, valid_official=True)
    ds_fold = build_datasets(args.cache_dir, data_dir, args.folds, fold=args.fold)

    off, fold = ds_off["valid"], ds_fold["valid"]
    y_off = study_labels_from(off)
    y_fold = study_labels_from(fold)

    def loader(ds):
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.workers,
                          pin_memory=(device.type == "cuda"))

    l_off, l_fold = loader(off), loader(fold)

    # 体位分组：fold 的 study 来自 train split；官方 valid 的 study 来自 valid.csv
    g_train = study_view_groups(data_dir / "cxr_first" / "train.csv")
    g_valid = study_view_groups(data_dir / "cxr_first" / "valid.csv")
    g_test = study_view_groups(data_dir / "cxr_first" / "test.csv")
    d_test = pd.read_csv(data_dir / "cxr_first" / "test.csv", dtype=str)
    test_cnt = d_test.groupby("Study_id").size().to_dict()
    test_cells = Counter(f"{g_test[s]}/{'单图' if test_cnt[s] == 1 else '多图'}"
                         for s in g_test)

    log("=" * 82)
    log(f"CALIBRATE   缓存={cache_size}px  device={device}  聚合={args.agg}")
    log(f"官方 valid: {len(off):,} 图 / {len(off.study_list):,} study")
    log(f"fold-{args.fold}  : {len(fold):,} 图 / {len(fold.study_list):,} study")
    log(f"权重 {len(args.ckpt)} 个；test {len(g_test):,} study")
    log("=" * 82)

    rows = []
    for ck in args.ckpt:
        p = Path(ck)
        if not p.exists():
            log(f"[FAIL] 权重不存在: {p}")
            return 2
        state = torch.load(p, map_location=device, weights_only=False)
        name = state.get("model_name") or state.get("config", {}).get("model")
        if not name:
            log(f"[FAIL] {p} 里没有 model_name")
            return 2
        ck_size = state.get("size")
        if ck_size is not None and int(ck_size) != cache_size:
            log(f"[FAIL] {p.name}: 权重 size={ck_size} ≠ 缓存 {cache_size}。"
                f"混分辨率会静默算错，拒绝继续。")
            return 2

        model = build_model(name, NUM_CLASSES, pretrained=False,
                            size=cache_size).to(device)
        model.load_state_dict(state["model"])

        # ① 官方 valid
        p_off, _ = infer(model, l_off, device, args.agg)
        a_off = per_class_auc(y_off, p_off)
        m_off = macro_of(a_off)

        # ② fold-0 原始
        p_fold, cnt_fold = infer(model, l_fold, device, args.agg)
        a_fold = per_class_auc(y_fold, p_fold)
        m_fold = macro_of(a_fold)

        # ③ fold-0 按 test 组成重加权
        cells_val = np.array([
            f"{g_train.get(str(s), '未知')}/{'单图' if cnt_fold[i] == 1 else '多图'}"
            for i, s in enumerate(fold.study_list)])
        tm = test_matched(y_fold, p_fold, cells_val, test_cells)

        row = {
            "ckpt": str(p), "run": p.parent.name, "model": name, "size": ck_size,
            "best_epoch": state.get("epoch"),
            "official_valid_macro": m_off,
            "fold0_raw_macro": m_fold,
            "fold0_testmatched_macro": tm["macro_auc"],
            "testmatched_coverage": tm["coverage"],
            "official_per_class": {str(i + 1): a_off[i] for i in range(NUM_CLASSES)},
            "fold0_per_class": {str(i + 1): a_fold[i] for i in range(NUM_CLASSES)},
            "cells": tm["cells"],
        }
        rows.append(row)

        log("")
        log(f"{row['run']}  ({name}, {ck_size}px, best_epoch={row['best_epoch']})")
        m_tm = tm["macro_auc"]
        log(f"  ① 官方 valid       {m_off:.6f}")
        log(f"  ② fold-{args.fold} 原始      {m_fold:.6f}")
        log(f"  ③ fold-{args.fold} test配平  {fmt(m_tm)}"
            f"  (覆盖率 {tm['coverage'] * 100:.1f}%)")
        log(f"  ①−② = {m_off - m_fold:+.6f}   ③−② = {fmt_delta(m_tm, m_fold)}")

    # ---- 汇总 ----
    log("")
    log("=" * 82)
    log("| 权重 | ① 官方valid | ② fold0原始 | ③ test配平 | ①−② | ③−② |")
    log("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        t = r["fold0_testmatched_macro"]
        raw = r["fold0_raw_macro"]
        log(f"| {r['run']} | {r['official_valid_macro']:.6f} | {raw:.6f} | "
            f"{fmt(t)} | {r['official_valid_macro'] - raw:+.6f} | "
            f"{fmt_delta(t, raw)} |")
    log("")
    log("判据：③ 若落在 0.77 附近 ⇒ 组成加权有效，尺子基本修好；")
    log("      ③ 仍 ≈ 0.79      ⇒ 加权没用，5.87 分另有原因；")
    log("      ① 明显低于 ②    ⇒ 验证协议整体偏乐观，此前结论要重审。")
    log("=" * 82)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "git_commit": git_commit(), "cache_size": cache_size,
            "fold": args.fold, "agg": args.agg,
            "official_valid_n_study": len(off.study_list),
            "fold_n_study": len(fold.study_list),
            "online_reference": {"local_fold0": 0.796671, "online": 0.7380,
                                 "gap": -0.0587},
            "models": rows,
        }
        out.write_bytes(json.dumps(json_safe(payload), ensure_ascii=False,
                                   indent=2, allow_nan=False).encode("utf-8"))
        log(f"-> {out}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log(f"[INTERNAL] calibrate.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(3)
