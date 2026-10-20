"""TTA（测试时增强）评估：同一批验证集上对比「无 TTA / 3 视图 / 5 视图」。

为什么先做这个：项目此前误判 TTA 被 100ms 延迟卡死而搁置，后来在 PROJECT.md 1.6/2.9
查到评测环境是 T4 16GB，延迟「极宽松（估算 1.5–6ms）」。TTA 不需要重训，
用现成 best.pth 跑一遍推理即可，是当前最便宜的潜在增益。

⚠️ 只在**推理**上加增强，不碰权重、不改训练。

用法：
    python src/eval_tta.py \
        --ckpt results/batch_20261018_a/08_convnext_t_320_e10_lr1e4_seed7/best.pth \
        --cache-dir "$CXR_CACHE_320" \
        --data-split splits/cv5.json --fold 0 --agg mean \
        --out results/tta_check/convnext_t_seed7.json

输出：无 TTA / 3 视图 / 5 视图各自的 macro-AUC、逐类 AUC、额外视图耗时。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibrate import macro_of, per_class_auc  # noqa: E402
from src.dataset import build_datasets  # noqa: E402
from src.train import NUM_CLASSES, build_model, log, study_labels_from  # noqa: E402

NAMES = "ABCDEFGHIJ"


def rotate(x: torch.Tensor, deg: float, pad: int = 12) -> torch.Tensor:
    """绕中心旋转。先 reflection 补边再转再裁回来，避免出现纯黑角。

    黑边在胸片上是「体外」信号，直接 zero padding 会引入模型没见过的输入。
    """
    if pad > 0:
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    B, C, H, W = x.shape
    rad = float(np.deg2rad(deg))
    cos, sin = np.cos(rad), np.sin(rad)
    theta = torch.tensor([[cos, -sin, 0.0], [sin, cos, 0.0]],
                         dtype=x.dtype, device=x.device).unsqueeze(0).repeat(B, 1, 1)
    grid = F.affine_grid(theta, torch.Size((B, C, H, W)), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection",
                        align_corners=False)
    if pad > 0:
        out = out[:, :, pad:-pad, pad:-pad]
    return out


def make_views(x: torch.Tensor, mode: str) -> list[tuple[str, torch.Tensor]]:
    """生成视图。x 是 (B,3,S,S) 已归一化张量。

    mode:
      none  → 只有原图
      three → 原图 + 旋转 ±3°
      five  → 原图 + 旋转 ±3° + 各自水平翻转
    """
    views = [("orig", x)]
    if mode in ("three", "five"):
        views.append(("rot+3", rotate(x, 3.0)))
        views.append(("rot-3", rotate(x, -3.0)))
    if mode == "five":
        views.append(("rot+3_flip", rotate(x, 3.0).flip(-1)))
        views.append(("rot-3_flip", rotate(x, -3.0).flip(-1)))
    return views


@torch.no_grad()
def run_mode(model, loader, device, mode):
    """跑一遍指定 TTA 模式。返回 (每个视图的图级概率, study 索引, 标签, 计时)。"""
    model.eval()
    buckets: dict[str, list[np.ndarray]] = {}
    sidx_all: list[np.ndarray] = []
    labels = None
    n_extra_img = 0
    t_extra = 0.0

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        if labels is None:
            labels = batch["label"].numpy()
        sidx_all.append(batch["study_idx"].numpy())

        for vname, vx in make_views(x, mode):
            is_extra = (vname != "orig")
            if is_extra:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
            p = torch.sigmoid(model(vx)).float().cpu().numpy()
            if is_extra:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_extra += (time.time() - t0) * 1000.0
                n_extra_img += x.shape[0]
            buckets.setdefault(vname, []).append(p)

    probs = {k: np.concatenate(v, axis=0) for k, v in buckets.items()}
    per_extra_view_ms = (t_extra / max(n_extra_img, 1)) if n_extra_img else 0.0
    return probs, np.concatenate(sidx_all, axis=0), labels, per_extra_view_ms


def to_study(img_probs: np.ndarray, sidx: np.ndarray, n_st: int, agg: str) -> np.ndarray:
    if agg == "max":
        sp = np.zeros((n_st, img_probs.shape[1]))
        np.maximum.at(sp, sidx, img_probs)
        return sp
    sums = np.zeros((n_st, img_probs.shape[1]))
    np.add.at(sums, sidx, img_probs)
    cnt = np.bincount(sidx, minlength=n_st)[:, None]
    return sums / np.maximum(cnt, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--data-dir", default=os.environ.get("CXR_DATA"))
    ap.add_argument("--data-split", default="splits/cv5.json")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--agg", default="max", choices=["max", "mean"])
    ap.add_argument("--mode", default="both", choices=["three", "five", "both"],
                    help="跑哪些 TTA 配置")
    ap.add_argument("--limit", type=int, default=0,
                    help="只跑前 N 张图（0=全量）。仅用于本地快速自测，分数无意义")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("=" * 70)
    log(f"TTA 评估   device={device}   聚合={args.agg}")
    log("=" * 70)

    ds = build_datasets(args.cache_dir, args.data_dir, args.data_split, fold=args.fold)
    va = ds["valid"]
    if args.limit and args.limit < len(va):
        va.indices = va.indices[:args.limit]
        va.labels = va.labels[:args.limit]
        va.study_idx = va.study_idx[:args.limit]
        va.study_list = sorted({ds["cache"].study_of[i] for i in va.indices})
        log(f"⚠️ --limit {args.limit}：只跑前 {args.limit} 张图，分数仅用于验证脚本能跑通")
    y = study_labels_from(va)
    loader = DataLoader(va, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=(device.type == "cuda"))
    log(f"验证集 {len(va):,} 图 / {len(va.study_list):,} study")

    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    name = state.get("model_name") or state.get("config", {}).get("model")
    size = int(state.get("size") or int(ds["cache"].size))
    model = build_model(name, NUM_CLASSES, pretrained=False, size=size).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    log(f"权重 {Path(args.ckpt).name}  model={name}  size={size}  "
        f"best_epoch={state.get('epoch')}  训练时val={state.get('macro_auc')}")
    log("")

    modes = ["none"] + (["three", "five"] if args.mode == "both" else [args.mode])
    res = {}
    for mode in modes:
        t0 = time.time()
        probs, sidx, labels, per_ms = run_mode(model, loader, device, mode)
        elapsed = time.time() - t0
        avg = np.mean(list(probs.values()), axis=0)
        pc = per_class_auc(y, to_study(avg, sidx, len(y), args.agg))
        a = macro_of(pc)
        res[mode] = {"macro_auc": float(a),
                     "per_class": [float(v) for v in pc],
                     "n_views": len(probs),
                     "extra_view_ms_per_image": float(per_ms),
                     "wall_seconds": float(elapsed)}
        log(f"[{mode:<5}] views={len(probs)}  macro-AUC={a:.6f}  "
            f"额外视图 {per_ms:.1f} ms/图  总耗时 {elapsed:.0f}s")

    base = res["none"]["macro_auc"]
    log("")
    log("-" * 70)
    log(f"{'配置':<26}{'macro-AUC':>12}{'Δ vs 无TTA':>14}")
    log(f"{'无 TTA（基准）':<26}{base:>12.6f}{0.0:>+14.6f}")
    for mode in modes:
        if mode == "none":
            continue
        d = res[mode]["macro_auc"] - base
        tag = f"{res[mode]['n_views']} 视图"
        log(f"{tag:<26}{res[mode]['macro_auc']:>12.6f}{d:>+14.6f}")
    log("-" * 70)

    pc0 = np.array(res["none"]["per_class"])
    for mode in modes:
        if mode == "none":
            continue
        pcx = np.array(res[mode]["per_class"])
        d = pcx - pc0
        log(f"\n[{mode}] 逐类 Δ（相对无 TTA）")
        log("  " + "  ".join(f"{NAMES[i]}={d[i]:+.4f}" for i in range(len(d))))
        log(f"  {int((d > 0).sum())}/{len(d)} 类变好")

    out = {"ckpt": str(args.ckpt), "model": name, "size": size,
           "fold": args.fold, "agg": args.agg,
           "n_image": len(va), "n_study": int(len(y)),
           "results": res,
           "delta": {m: res[m]["macro_auc"] - base for m in modes if m != "none"}}
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"\n-> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
