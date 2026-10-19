#!/usr/bin/env python
"""cRT · Classifier Re-Training（分类器重训）

动机（Kang et al., ICLR 2020「Decoupling representation and classifier」）：
    长尾数据下，backbone 学到的表示没问题，是**分类头被多数类带偏**。
    所以冻住 backbone，把分类头**重新初始化**，用类别加权只训头。

文献参考（CXR-LT 2026，ResNet-50）：
    BCE 0.8410 → LDAM-DRW 0.8435 → +cRT **0.8828**（AUROC）

本实现的两个关键点：
    1. backbone 全部 requires_grad=False；分类头**重建**（不是续训）
    2. 支持两种类别处理：--mode weighted（pos_weight 加权的 BCE，稳）/
       --mode balanced（按最稀有标签做加权采样，接近文献做法）

产物：
    <out>/crt.pth          —— 与 best.pth 同格式，可直接喂给 make_submission.py
    <out>/crt_metrics.json —— before / after 的 macro AUC 与 per-class AUC
    <out>/crt.log

用法：
    python src/crt.py \
      --ckpt results/batch_20261018_a/04_swin_t_320_e14_lr1e4/best.pth \
      --data-split "$CXR_SPLIT" --fold 0 \
      --cache-dir "$CXR_CACHE_320" --data-dir "$CXR_DATA" \
      --epochs 5 --lr 1e-3 --mode weighted \
      --out results/crt/b04_swin320
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.dataset import build_datasets  # noqa: E402
from src.train import (NUM_CLASSES, _replace_head, build_model,  # noqa: E402
                       compute_pos_weight, evaluate, set_seed, study_labels_from)

MB_LIMIT = 500


def log(msg: str = "") -> None:
    print(msg, flush=True)


class _Tee:
    def __init__(self, path: Path):
        self.fh = open(path, "w", encoding="utf-8", buffering=1)

    def __call__(self, msg: str = "") -> None:
        print(msg, flush=True)
        self.fh.write(msg + "\n")

    def close(self) -> None:
        self.fh.close()


def build_head_mask(model: nn.Module, head_param_names: set[str]) -> None:
    """把非分类头的参数全部冻结。head_param_names 由调用方从 named_parameters 里挑。"""
    for name, p in model.named_parameters():
        p.requires_grad = name in head_param_names


def head_param_names_of(model: nn.Module, prefix_names: list[str]) -> list[str]:
    """挑出名字以给定前缀开头的参数（即分类头）。"""
    return [n for n, _ in model.named_parameters()
            if any(n == p or n.startswith(p + ".") for p in prefix_names)]


def balanced_weights(ds) -> np.ndarray:
    """按「最稀有标签」给每个样本定权：稀有标签的样本权重大。"""
    lab = np.asarray(ds.labels, dtype=np.float64)
    pos = lab.sum(axis=0)
    n = len(lab)
    # 每类的逆频率；取该样本所有正标签里最大的逆频率（=最稀有）
    inv = np.where(pos > 0, n / np.maximum(pos, 1.0), 0.0)
    w = np.zeros(n, dtype=np.float64)
    for i in range(n):
        r = np.flatnonzero(lab[i] > 0)
        w[i] = inv[r].max() if len(r) else inv.min() if inv.size else 1.0
    if not np.isfinite(w).all() or w.sum() <= 0:
        w = np.ones(n, dtype=np.float64)
    return w


def main() -> int:
    ap = argparse.ArgumentParser(description="cRT 分类器重训")
    ap.add_argument("--ckpt", required=True, help="原始 best.pth")
    ap.add_argument("--data-split", required=True, help="cv5.json 路径")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--mode", choices=["weighted", "balanced"], default="weighted",
                    help="weighted=pos_weight 加权 BCE；balanced=加权采样")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--agg", default="max", choices=["max", "mean"])
    ap.add_argument("--max-train-images", type=int, default=0, help="仅自检用；0=全量")
    ap.add_argument("--max-val-images", type=int, default=0, help="仅自检用；0=全量")
    ap.add_argument("--save-val-pred-dir", default=None,
                    help="存 best 模型验证集图级预测的目录；缺省存到 <out>/val_pred")
    ap.add_argument("--no-save-val-pred", action="store_true",
                    help="不保存验证集逐样本预测（默认保存）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    llog = _Tee(out_dir / "crt.log")

    t0 = time.time()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck_path = Path(args.ckpt)
    if not ck_path.exists():
        log(f"[FAIL] 权重不存在: {ck_path}")
        return 2
    state = torch.load(ck_path, map_location="cpu", weights_only=False)
    name = state.get("model_name") or state.get("config", {}).get("model")
    if not name:
        log(f"[FAIL] {ck_path} 里没有 model_name")
        return 2
    ck_size = state.get("size")

    llog("=" * 80)
    llog(f"cRT  源权重={ck_path}  model={name}  size={ck_size}")
    llog(f"     device={device}  mode={args.mode}  epochs={args.epochs}  lr={args.lr}")
    llog("=" * 80)

    # ---- 数据
    ds = build_datasets(Path(args.cache_dir), Path(args.data_dir),
                        args.data_split, valid_official=False, fold=args.fold)
    tr, va = ds["train"], ds["valid"]

    if args.max_train_images:
        n = args.max_train_images
        tr.indices, tr.labels = tr.indices[:n], tr.labels[:n]
        tr.study_idx = tr.study_idx[:n]
        tr.study_list = sorted({ds["cache"].study_of[i] for i in tr.indices})
        llog(f"[selfcheck] 训练集截断到 {n} 图")
    if args.max_val_images:
        n = args.max_val_images
        va.indices, va.labels = va.indices[:n], va.labels[:n]
        va.study_idx = va.study_idx[:n]
        va.study_list = sorted({ds["cache"].study_of[i] for i in va.indices})
        llog(f"[selfcheck] 验证集截断到 {n} 图")

    llog(f"train {len(tr):,} 图 / {len(tr.study_list):,} study")
    llog(f"valid {len(va):,} 图 / {len(va.study_list):,} study")
    llog(f"缓存 size={int(ds['cache'].size)}px")

    if ck_size is not None and int(ck_size) != int(ds["cache"].size):
        log(f"[FAIL] 权重 size={ck_size} ≠ 缓存 {int(ds['cache'].size)}，拒绝继续")
        return 2

    va_labels = study_labels_from(va)
    va_loader = DataLoader(va, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.workers,
                           pin_memory=(device.type == "cuda"),
                           persistent_workers=args.workers > 0)

    # ---- 模型：先冻结全部，再换头（新头自动可训）
    model = build_model(name, NUM_CLASSES, pretrained=False,
                            size=int(ds["cache"].size)).to(device)
    model.load_state_dict(state["model"])

    llog("")
    llog("[1/3] 重训前基线")
    before = evaluate(model, va_loader, device, va_labels, agg=args.agg)
    llog(f"  before macro_auc = {before['macro_auc']:.6f}")

    for p in model.parameters():
        p.requires_grad = False
    model = _replace_head(model, name, NUM_CLASSES).to(device)

    # 找出分类头的参数名（换头后新建的那一层）
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_train = sum(p.numel() for _, p in trainable)
    llog("")
    llog(f"[2/3] 已冻结 backbone，重建分类头")
    llog(f"  可训练参数 {n_train:,} / 全部 {sum(p.numel() for p in model.parameters()):,}")
    for n, p in trainable:
        llog(f"    trainable: {n}  {tuple(p.shape)}")

    # ---- 类别处理
    if args.mode == "balanced":
        w = balanced_weights(tr)
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                        num_samples=len(tr), replacement=True)
        tr_loader = DataLoader(tr, batch_size=args.batch_size, sampler=sampler,
                               num_workers=args.workers, drop_last=True,
                               pin_memory=(device.type == "cuda"),
                               persistent_workers=args.workers > 0)
        criterion = nn.BCEWithLogitsLoss()
        llog(f"  模式=balanced（加权采样）权重范围 {w.min():.2f}..{w.max():.2f}")
    else:
        pos_weight = compute_pos_weight(tr).to(device)
        tr_loader = DataLoader(tr, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.workers, drop_last=True,
                               pin_memory=(device.type == "cuda"),
                               persistent_workers=args.workers > 0)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        llog("  模式=weighted（pos_weight）：" +
             " ".join(f"c{i+1}={v:.1f}" for i, v in enumerate(pos_weight.cpu())))

    opt = torch.optim.AdamW([p for _, p in trainable], lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    # ---- 训练只训头
    llog("")
    llog("[3/3] 只训分类头")
    best = {"macro_auc": before["macro_auc"], "epoch": 0, "state": None}
    for ep in range(1, args.epochs + 1):
        model.train()
        run_loss, nb = 0.0, 0
        for batch in tr_loader:
            x = batch["image"].to(device, non_blocking=True)
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)
            y = batch["label"].to(device, non_blocking=True).float()
            with torch.amp.autocast("cuda", dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += float(loss.detach())
            nb += 1
        sched.step()

        res = evaluate(model, va_loader, device, va_labels, agg=args.agg)
        llog(f"  epoch {ep:>2}/{args.epochs}  loss={run_loss / max(nb, 1):.4f}  "
             f"val macro_auc={res['macro_auc']:.6f}  "
             f"(before {before['macro_auc']:.6f}, Δ={res['macro_auc'] - before['macro_auc']:+.6f})")
        if res["macro_auc"] > best["macro_auc"]:
            best = {"macro_auc": res["macro_auc"], "epoch": ep,
                    "per_class_auc": res["per_class_auc"],
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}}

    # ---- 收尾：有提升则存 best epoch 的权重，否则退回原权重
    improved = best["epoch"] > 0
    out_name = "crt.pth" if improved else "crt_no_gain.pth"
    if improved and best.get("state") is not None:
        final_state = best["state"]
    else:
        final_state = {k: v.cpu() for k, v in model.state_dict().items()}

    payload_state = dict(state)          # 保留原元数据，确保 make_submission 能读
    payload_state["model"] = final_state
    payload_state["crt"] = {
        "source_ckpt": str(ck_path),
        "mode": args.mode, "epochs": args.epochs, "lr": args.lr,
        "best_epoch": best["epoch"],
        "before_macro_auc": before["macro_auc"],
        "after_macro_auc": best["macro_auc"],
        "delta": best["macro_auc"] - before["macro_auc"],
        "fold": args.fold,
        "n_trainable": int(n_train),
    }
    torch.save(payload_state, out_dir / out_name)

    # ---- 用 best 模型重算验证集预测并存 npz（供离线复算集成）
    val_pred_path = None
    if not args.no_save_val_pred:
        if improved and best.get("state") is not None:
            model.load_state_dict({k: v.to(device) for k, v in best["state"].items()})
        model.eval()
        res_final = evaluate(model, va_loader, device, va_labels, agg=args.agg)
        pred_dir = (Path(args.save_val_pred_dir) if args.save_val_pred_dir
                    else (out_dir / "val_pred"))
        pred_dir.mkdir(parents=True, exist_ok=True)
        val_pred_path = pred_dir / f"{out_dir.name}.npz"
        np.savez_compressed(
            val_pred_path,
            img_probs=np.asarray(res_final["img_probs"], dtype=np.float32),
            img_sidx=np.asarray(res_final["img_sidx"], dtype=np.int32),
            labels=np.asarray(va_labels, dtype=np.float32),
            model=name, size=ck_size, fold=args.fold,
            macro_auc=np.float32(res_final["macro_auc"]),
            kind="crt",
        )
        llog("")
        llog(f"  val_pred -> {val_pred_path}  "
             f"(macro_auc={res_final['macro_auc']:.6f})")

    metrics = {
        "source_ckpt": str(ck_path), "model": name, "size": ck_size,
        "fold": args.fold, "agg": args.agg,
        "mode": args.mode, "epochs": args.epochs, "lr": args.lr,
        "before": {"macro_auc": before["macro_auc"],
                   "per_class_auc": before["per_class_auc"]},
        "after": {"macro_auc": best["macro_auc"], "epoch": best["epoch"],
                  "per_class_auc": best.get("per_class_auc")},
        "delta": best["macro_auc"] - before["macro_auc"],
        "n_trainable": int(n_train),
        "n_train_img": int(len(tr)), "n_val_img": int(len(va)),
        "seconds": round(time.time() - t0, 1),
        "saved": out_name,
        "val_pred": (str(val_pred_path) if val_pred_path else None),
    }
    with open(out_dir / "crt_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    llog("")
    llog("=" * 80)
    llog(f"before  {before['macro_auc']:.6f}")
    llog(f"after   {best['macro_auc']:.6f}   (epoch {best['epoch']})")
    llog(f"Δ       {best['macro_auc'] - before['macro_auc']:+.6f}")
    llog(f"保存    {out_dir / out_name}")
    llog(f"耗时    {time.time() - t0:.0f} s")
    llog(f"判据    本地增益需显著 > 0.005 才值得继续（本项目纪律）")
    llog("=" * 80)
    llog.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
