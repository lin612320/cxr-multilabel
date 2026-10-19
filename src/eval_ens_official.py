#!/usr/bin/env python
"""在官方 valid 上评估「多权重集成」——专为跨折集成（ens10）设计。

为什么需要它：
    跨折集成的 10 个模型来自 5 个不同的 fold，**没有共同验证集**，
    因此 fold-0 口径算不出集成分数。官方 valid（859 study / 1422 图）
    是唯一「所有模型都没训练过」的集合。

做什么：
    1. 逐个 ckpt 在官方 valid 上推理，存**图级**概率（与 val_pred.npz 同格式）
    2. 算每个单模型的 macro AUC
    3. 按 --ens-size 算「前 k 个模型概率平均」的 macro AUC（k 可多个）
    4. 配对 bootstrap 比较（best single / ens6 / ens10）

用法（L2 上）：
    "$CXR_PYTHON" src/eval_ens_official.py \
      --ckpt <10 个 best.pth> \
      --cache-dir "$CXR_CACHE_320" --data-dir "$CXR_DATA" \
      --ens-size 6 10 \
      --save-pred-dir results/ens_official_pred \
      --out results/ens_official_eval.json

注意：所有 ckpt 必须是同一 size，混分辨率会静默算错，脚本会拒绝。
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

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.calibrate import aggregate, macro_of, per_class_auc  # noqa: E402
from src.dataset import CXRCache, build_datasets  # noqa: E402
from src.train import NUM_CLASSES, build_model  # noqa: E402


def log(msg: str = "") -> None:
    print(msg, flush=True)


@torch.no_grad()
def infer_img_level(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """返回 (图级概率 (n_img,10), 图->study 索引)。与 val_pred.npz 同口径。"""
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
    return np.concatenate(chunks), np.concatenate(sidx)


def study_labels_from_img(lab_img: np.ndarray, sidx: np.ndarray) -> np.ndarray:
    """图级标签 -> study 级标签（同一 study 取 max，与多标签语义一致）。"""
    lab = np.asarray(lab_img, dtype=np.float64)
    n_st = int(sidx.max()) + 1
    out = np.zeros((n_st, NUM_CLASSES), dtype=np.float64)
    np.maximum.at(out, sidx, lab)
    return out


def paired_boot(named_probs: dict[str, np.ndarray], y: np.ndarray,
                n_boot: int, seed: int = 42) -> dict:
    """同一批重采样下比较多个系统的 macro AUC。"""
    rng = np.random.default_rng(seed)
    n = len(y)
    dist = {k: np.empty(n_boot) for k in named_probs}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        for k, p in named_probs.items():
            dist[k][b] = macro_of(per_class_auc(yy, p[idx]))
    out = {}
    for k, v in dist.items():
        v2 = v[~np.isnan(v)]
        lo, hi = np.percentile(v2, [2.5, 97.5]) if len(v2) else (np.nan, np.nan)
        out[k] = {"mean": float(v2.mean()) if len(v2) else float("nan"),
                  "ci95": [float(lo), float(hi)], "n_boot": int(len(v2))}
    # 两两配对差值
    comps = {}
    keys = list(named_probs.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            d = dist[b] - dist[a]
            d = d[~np.isnan(d)]
            if len(d) == 0:
                continue
            lo, hi = np.percentile(d, [2.5, 97.5])
            comps[f"{a} -> {b}"] = {
                "delta": float(d.mean()), "ci95": [float(lo), float(hi)],
                "p_b_better": float((d > 0).mean()),
                "significant": bool(lo > 0 or hi < 0)}
    return {"systems": out, "comparisons": comps}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="官方 valid 上的多权重集成评估（跨折集成专用）")
    ap.add_argument("--ckpt", nargs="+", required=True,
                    help="按集成顺序给出；顺序会影响 --ens-size 指定的子集")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--data-dir", default=os.environ.get("CXR_DATA"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--agg", default="max", choices=["max", "mean"])
    ap.add_argument("--ens-size", nargs="+", type=int, default=[],
                    help="算前 k 个模型的平均集成，例如 6 10")
    ap.add_argument("--save-pred-dir", default=None,
                    help="存每个模型的图级概率 npz（便于回传复算）")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not args.data_dir:
        log("[FAIL] 没有 --data-dir，也没有环境变量 CXR_DATA")
        return 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = CXRCache(args.cache_dir)
    cache_size = int(cache.size)
    data_dir = Path(args.data_dir)

    # ---- 官方 valid（study 索引与 study 级标签在第一次推理后确定）
    ds = build_datasets(args.cache_dir, data_dir, None, valid_official=True)["valid"]
    y_img = np.asarray(ds.labels, dtype=np.float64)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers,
                        pin_memory=(device.type == "cuda"))

    log("=" * 82)
    log(f"ENS-OFFICIAL   缓存={cache_size}px  device={device}  聚合={args.agg}")
    log(f"官方 valid: {len(ds):,} 图   权重 {len(args.ckpt)} 个")
    log("=" * 82)

    sidx_img = None
    y_st = None
    n_st = 0

    # ---- 逐个推理（图级概率保存，再聚合到 study 级）
    per_model_probs: list[np.ndarray] = []
    per_model_rows = []
    pred_dir = Path(args.save_pred_dir) if args.save_pred_dir else None
    if pred_dir:
        pred_dir.mkdir(parents=True, exist_ok=True)

    for i, ck in enumerate(args.ckpt, 1):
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
        img_p, img_s = infer_img_level(model, loader, device)
        if sidx_img is None:
            sidx_img = img_s
            n_st = int(sidx_img.max()) + 1
            y_st = study_labels_from_img(y_img, sidx_img)
            log(f"  官方 valid study 数 = {n_st:,}")
        elif not np.array_equal(img_s, sidx_img):
            log(f"[FAIL] {p.name}: study 索引顺序与基准不一致")
            return 2

        p_st = aggregate(img_p, img_s, n_st, args.agg)
        a = per_class_auc(y_st, p_st)
        m = macro_of(a)
        per_model_probs.append(p_st)
        row = {
            "idx": i, "run": p.parent.name, "model": name,
            "size": ck_size, "best_epoch": state.get("best_epoch"),
            "official_macro_auc": m,
            "official_per_class": {str(c + 1): (None if np.isnan(a[c]) else float(a[c]))
                                   for c in range(NUM_CLASSES)},
        }
        per_model_rows.append(row)
        log(f"  [{i:>2}/{len(args.ckpt)}] {p.parent.name:<36} "
            f"{name:<12} official={m:.6f}")

        if pred_dir:
            np.savez_compressed(
                pred_dir / f"{i:02d}_{p.parent.name}.npz",
                img_probs=img_p.astype(np.float32),
                img_sidx=img_s.astype(np.int32),
                labels=y_st.astype(np.float32),
                model=name, size=ck_size,
                best_epoch=int(state.get("best_epoch") or -1))
        model.to("cpu")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- 集成
    ens_rows = []
    named = {}
    best_i = int(np.argmax([r["official_macro_auc"] for r in per_model_rows]))
    named[f"single_best({per_model_rows[best_i]['run']})"] = per_model_probs[best_i]
    log("")
    log("[" + "-" * 80 + "]")
    log(f"  单模型最好: {per_model_rows[best_i]['run']}  "
        f"{per_model_rows[best_i]['official_macro_auc']:.6f}")

    for k in sorted(set(args.ens_size)):
        if k < 1 or k > len(per_model_probs):
            log(f"  [skip] ens-size={k} 超出范围 1..{len(per_model_probs)}")
            continue
        p_ens = np.mean(per_model_probs[:k], axis=0)
        a = per_class_auc(y_st, p_ens)
        m = macro_of(a)
        ens_rows.append({
            "k": k, "official_macro_auc": m,
            "members": [r["run"] for r in per_model_rows[:k]],
            "official_per_class": {str(c + 1): (None if np.isnan(a[c]) else float(a[c]))
                                   for c in range(NUM_CLASSES)},
        })
        named[f"ens{k}"] = p_ens
        log(f"  ens{k:<3} (前 {k} 个平均)          {m:.6f}")

    # ---- bootstrap
    boot = None
    if args.bootstrap > 0 and len(named) >= 2:
        log("")
        log(f"[配对 bootstrap {args.bootstrap} 次]")
        boot = paired_boot(named, y_st, args.bootstrap)
        for k, v in boot["systems"].items():
            log(f"  {k:<46} mean={v['mean']:.6f} "
                f"CI95=[{v['ci95'][0]:.6f}, {v['ci95'][1]:.6f}]")
        log("")
        log("  配对差值（正 = 后者更好）：")
        for k, v in boot["comparisons"].items():
            log(f"    {k}")
            log(f"      Δ={v['delta']:+.6f} CI95=[{v['ci95'][0]:+.6f}, "
                f"{v['ci95'][1]:+.6f}] P={v['p_b_better']:.3f} "
                f"{'显著' if v['significant'] else '不显著'}")

    payload = {
        "cache_size": cache_size,
        "agg": args.agg,
        "official_valid": {"n_img": int(len(ds)), "n_study": int(n_st)},
        "per_model": per_model_rows,
        "ensembles": ens_rows,
        "bootstrap": boot,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        log("")
        log(f"[已保存] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
