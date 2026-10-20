#!/usr/bin/env python3
"""src/make_submission.py — 用训练好的权重生成提交文件。

流程：读 test 缓存 → 逐图预测 → 按 study 聚合 → 写 csv → **立刻自检**。

设计要点
--------
- 评测粒度必须与提交粒度一致：提交是 study 级，所以先图级预测再聚合。
- 支持多权重集成：多个 ckpt 的概率取平均（比投票稳，且对 AUC 友好）。
- **写完一定自检。** 每日只有 2 次提交机会，格式错一次就废掉一次。
- 阈值只影响 Macro-F1，不影响 Macro-AUC（见 PROJECT.md 1.4），
  所以默认不加 Gate 列；只有显式指定非 0.5 阈值时才追加。

用法
----
    # 单模型
    python src/make_submission.py --ckpt results/a/best.pth \\
        --cache-dir cache/v1_384 --out submission.csv

    # 集成 + 每类阈值
    python src/make_submission.py --ckpt a/best.pth b/best.pth \\
        --cache-dir cache/v1_384 --out submission.csv \\
        --thresholds 0.35,0.40,0.45,0.45,0.50,0.50,0.50,0.50,0.50,0.50 \\
        --test-csv D:/cxr_data/cxr_first/test.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset import CXRCache, CXRDataset, compute_stats  # noqa: E402
from src.submission import (NUM_CLASSES, validate_submission,  # noqa: E402
                            write_submission)
from src.train import build_model, log  # noqa: E402


@torch.no_grad()
def predict(ckpts: list[Path], cache_dir: Path, batch_size: int,
            workers: int, agg_mode: str = "max"
            ) -> tuple[np.ndarray, list[str], list[str], dict]:
    """返回 (study 级概率 (N,10), study_ids, study_subjects, 信息)。

    agg_mode：study 内多图的聚合方式。"max" 取最大值（病灶存在性语义），
    "mean" 取平均（对噪声更平滑）。2026-10-20 起两者都可用，
    之前 --agg 参数存在但内部硬编码 max，传 mean 不生效。
    """
    if agg_mode not in ("max", "mean"):
        raise ValueError(f"agg_mode 只能是 max/mean，收到 {agg_mode}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = CXRCache(cache_dir)
    mean, std = compute_stats(cache, "train")
    ds = CXRDataset(cache, "test", None, None, train=False, mean=mean, std=std)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=(device.type == "cuda"))

    probs_sum = None
    sidx_all = None
    info: dict = {"models": [], "device": str(device), "n_images": len(ds)}

    for ck in ckpts:
        state = torch.load(ck, map_location=device, weights_only=False)
        name = state.get("model_name") or state.get("config", {}).get("model")
        if not name:
            raise ValueError(f"{ck} 里找不到 model_name，无法重建结构")
        # ViT 的位置编码是固定尺寸的，必须按缓存分辨率插值后再载入权重
        model = build_model(name, NUM_CLASSES, pretrained=False,
                            size=int(cache.size)).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        info["models"].append({"ckpt": str(ck), "model": name,
                               "size": state.get("size"),
                               "epoch": state.get("epoch"),
                               "val_macro_auc": state.get("macro_auc")})

        chunks, sidx = [], []
        for b in loader:
            x = b["image"].to(device, non_blocking=True)
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)
            with torch.amp.autocast("cuda", dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                logits = model(x)
            chunks.append(torch.sigmoid(logits).float().cpu().numpy())
            sidx.append(b["study_idx"].numpy())

        img_probs = np.concatenate(chunks)
        sidx_all = np.concatenate(sidx)

        n_study = int(sidx_all.max()) + 1
        agg = np.zeros((n_study, NUM_CLASSES), dtype=np.float64)
        if agg_mode == "mean":
            np.add.at(agg, sidx_all, img_probs.astype(np.float64))
            cnt = np.bincount(sidx_all, minlength=n_study)[:, None]
            agg = agg / np.maximum(cnt, 1)
        elif agg_mode == "max":
            np.maximum.at(agg, sidx_all, img_probs.astype(np.float64))
        else:
            raise ValueError(f"未知 agg: {agg_mode}")
        probs_sum = agg if probs_sum is None else probs_sum + agg
        log(f"  已预测 {ck.name}（{name}）")

    study_probs = (probs_sum / len(ckpts)).astype(np.float64)

    study_ids = ds.study_list
    subj_of = {}
    for e in cache.entries:
        subj_of.setdefault(e["study"], e["subject"])
    study_subjects = [subj_of[s] for s in study_ids]
    info["n_studies"] = len(study_ids)
    return study_probs, study_ids, study_subjects, info


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 submission.csv")
    ap.add_argument("--ckpt", nargs="+", required=True, help="一个或多个 best.pth")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-csv", default=None, help="官方 test.csv，用于交叉核对")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="统一阈值；等于 0.5 时不输出 Gate 列")
    ap.add_argument("--thresholds", default=None,
                    help="10 个逗号分隔的每类阈值，优先于 --threshold")
    ap.add_argument("--agg", default="max", choices=["max", "mean"],
                    help="study 内多图聚合方式：max=取最大（默认，病灶存在性语义），"
                         "mean=取平均（对噪声更平滑）。2026-10-20 前该参数是死参数，"
                         "内部恒为 max")
    args = ap.parse_args()

    ckpts = [Path(p) for p in args.ckpt]
    for p in ckpts:
        if not p.exists():
            log(f"[FAIL] 权重不存在: {p}")
            return 2

    # 阈值
    if args.thresholds:
        th = [float(x) for x in args.thresholds.split(",")]
        if len(th) != NUM_CLASSES:
            log(f"[FAIL] --thresholds 需要 {NUM_CLASSES} 个值，收到 {len(th)}")
            return 2
    else:
        th = [float(args.threshold)] * NUM_CLASSES
    use_gate = any(abs(t - 0.5) > 1e-9 for t in th)

    log("=" * 74)
    log(f"MAKE SUBMISSION  集成 {len(ckpts)} 个权重")
    log("=" * 74)
    probs, study_ids, study_subjects, info = predict(
        ckpts, Path(args.cache_dir), args.batch_size, args.workers,
        agg_mode=args.agg)

    log("")
    log(f"study 数 {info['n_studies']:,}   预计写出 "
        f"{info['n_studies'] * NUM_CLASSES:,} 行"
        f"{'  (含 Gate 列)' if use_gate else ''}")
    for c in range(NUM_CLASSES):
        col = probs[:, c]
        log(f"  c{c + 1:<2} prob mean={col.mean():.3f} max={col.max():.3f} "
            f">= {th[c]:.2f} 的 study 数={int((col >= th[c]).sum()):>5}")

    out = write_submission(args.out, study_ids, study_subjects, probs,
                           thresholds=th if use_gate else None)
    log("")
    log(f"-> {out}  ({out.stat().st_size / 1024:.0f} KB)")

    # ---- 自检（这一步不能省）----
    log("")
    log("自检中…")
    problems = validate_submission(out, args.test_csv)
    if problems:
        log("=" * 74)
        for p in problems:
            log("  [FAIL] " + p)
        log("SUBMISSION INVALID —— 不要上传这个文件")
        return 1

    log("=" * 74)
    log("SUBMISSION OK")
    (Path(args.out).parent / "submission_meta.json").write_text(
        json.dumps({"n_studies": info["n_studies"],
                    "rows": info["n_studies"] * NUM_CLASSES,
                    "has_gate": use_gate, "thresholds": th,
                    "models": info["models"]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log(f"[INTERNAL] make_submission.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(3)
