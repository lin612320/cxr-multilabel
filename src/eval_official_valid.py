#!/usr/bin/env python3
"""src/eval_official_valid.py — 在官方 valid（859 study / 1,422 图）上评估已有权重。

为什么需要它
------------
线上第 2 次提交拿到 73.80，而本地 fold-0 CV 是 79.67，**本地系统性高估 5.87 分**。
测试集本身的抽样标准误只有 0.77 分，所以 5.87 分（7.6σ）是结构性偏差，不是运气。

要定位它，必须先回答一个问题：**是我们的验证方法偏乐观，还是 test 这个分布更难？**

官方 valid 是唯一能证伪这件事的尺子：
  · 与 train **零患者重叠**（已实测）
  · 从未参与任何训练或选模型
  · 由主办方标注，与 test 同源
它就是「另一个 test」。

判据
----
  · 官方 valid ≈ fold-0（比如都在 0.79 附近）⇒ 尺子没坏，折扣来自 test 本身，
    本地无法预测线上，方案转入「只做期望值确定更高的改进」。
  · 官方 valid 明显更低（0.73–0.74）⇒ **尺子坏了**，折扣主要来自验证集选择偏差。
    此前的结论（尤其「预训练 +2.07 分」）都要重审，模型选择改用官方 valid。

本脚本只做推理，不改训练，分钟级，不占 run 预算。

用法
----
    python src/eval_official_valid.py \\
        --ckpt results/batch_20261018_a/*/best.pth \\
        --cache-dir cache/v1_320 \\
        --out results/official_valid_eval.json

⚠️ 所有 --ckpt 必须与 --cache-dir 的分辨率一致。
   混进分辨率不符的权重会**静默**用错尺寸前向 —— 不报错，数是错的。
   本脚本会逐个核对 ckpt 里的 size 并在不符时直接失败。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset import CXRCache  # noqa: E402
from src.train import (NUM_CLASSES, build_model, evaluate, git_commit,  # noqa: E402
                       json_safe, log, model_report, study_labels_from)
from src.dataset import build_datasets  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="在官方 valid 上评估权重")
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--data-dir", default=os.environ.get("CXR_DATA"),
                    help="含 cxr_first/ 的目录；默认读环境变量 CXR_DATA")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--agg", default="max", choices=["max", "mean"])
    ap.add_argument("--out", default=None, help="结果 json 路径")
    args = ap.parse_args()

    if not args.data_dir:
        log("[FAIL] 没有 --data-dir，也没有环境变量 CXR_DATA")
        return 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = CXRCache(args.cache_dir)
    cache_size = int(cache.size)

    ds = build_datasets(args.cache_dir, args.data_dir, None, valid_official=True)
    va = ds["valid"]
    va_labels = study_labels_from(va)
    loader = DataLoader(va, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers,
                        pin_memory=(device.type == "cuda"))

    log("=" * 78)
    log(f"OFFICIAL VALID 评估   主机={os.environ.get('COMPUTERNAME') or os.name} "
        f"device={device}  缓存={cache_size}px")
    log(f"官方 valid: {len(va):,} 图 / {len(va.study_list):,} study")
    log(f"权重 {len(args.ckpt)} 个，聚合={args.agg}")
    log("=" * 78)

    rows = []
    for ck in args.ckpt:
        p = Path(ck)
        if not p.exists():
            log(f"[FAIL] 权重不存在: {p}")
            return 2
        state = torch.load(p, map_location=device, weights_only=False)
        name = state.get("model_name") or state.get("config", {}).get("model")
        if not name:
            log(f"[FAIL] {p} 里找不到 model_name")
            return 2

        ck_size = state.get("size")
        if ck_size is not None and int(ck_size) != cache_size:
            log(f"[FAIL] {p.name}: 权重 size={ck_size} 与缓存 {cache_size} 不一致。"
                f"混用分辨率会静默算错，拒绝继续。")
            return 2

        model = build_model(name, NUM_CLASSES, pretrained=False,
                            size=cache_size).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        n_par, mb = model_report(model)

        ev = evaluate(model, loader, device, va_labels, args.agg)
        fold0 = state.get("macro_auc")
        row = {
            "ckpt": str(p),
            "model": name,
            "params_m": round(n_par / 1e6, 2),
            "fp32_mb": round(mb, 1),
            "size": ck_size,
            "best_epoch": state.get("epoch"),
            "fold0_macro_auc": fold0,
            "official_macro_auc": ev["macro_auc"],
            "drop": (ev["macro_auc"] - fold0) if isinstance(fold0, (int, float)) else None,
            "official_macro_f1": ev["macro_f1"],
            "official_per_class_auc": ev["per_class_auc"],
            "n_study": ev["n_study"],
        }
        rows.append(row)
        d = row["drop"]
        log(f"{p.parent.name:<40} fold0={fold0 if fold0 is None else f'{fold0:.6f}'}  "
            f"官方valid={ev['macro_auc']:.6f}  "
            f"差={('—' if d is None else f'{d:+.6f}')}")
        log("    per-class: " + " ".join(
            f"c{k}={v:.4f}" for k, v in ev["per_class_auc"].items()))

    # ---- 汇总 ----
    log("")
    log("=" * 78)
    drops = [r["drop"] for r in rows if r["drop"] is not None]
    offs = [r["official_macro_auc"] for r in rows]
    log(f"官方 valid 宏平均：  均值 {np.mean(offs):.6f}  "
        f"范围 {min(offs):.6f}–{max(offs):.6f}")
    if drops:
        log(f"相对 fold-0 的落差： 均值 {np.mean(drops):+.6f}  "
            f"范围 {min(drops):+.6f}–{max(drops):+.6f}")
        log("")
        log("判据：")
        log("  · 落差接近 0（|均值| < 0.01）⇒ 尺子没坏，5.87 分折扣来自 test 本身")
        log("  · 落差约 -0.05        ⇒ 尺子坏了，折扣来自验证集选择偏差，")
        log("                          改用官方 valid 选模型，并重审此前全部结论")
        log(f"  · 线上实测折扣 = 79.67 → 73.80，即 -0.0587")
    log("=" * 78)

    payload = {
        "git_commit": git_commit(),
        "cache_dir": str(args.cache_dir),
        "cache_size": cache_size,
        "split": "official_valid",
        "n_images": len(va),
        "n_study": len(va.study_list),
        "agg": args.agg,
        "online_reference": {"local_fold0": 0.796671, "online": 0.7380,
                             "gap": -0.0587},
        "models": rows,
    }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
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
        log(f"[INTERNAL] eval_official_valid.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(3)
