#!/usr/bin/env python3
"""scripts/collect_member_probs.py — 把一批「干净」成员在 test 上的预测缓存下来。

为什么要有这个脚本
------------------
合规审计后，当前线上最高的 4 个成员里有 2 个带医学预训练权重，必须换掉。
换掉之后要在**剩下 15~17 个干净成员**里重新挑集成。

挑集成需要每个成员的 test 预测。如果每次试一个新组合都重新前向一遍，
代价是 15 个模型 × 2218 图，而且会反复占卡。所以：
**一次性把所有干净成员的 study 级概率都算出来存成 npz，之后任意组合在 CPU 上复算。**

这跟 `train.py` 存 `val_pred.npz` 是同一个思路（一次前向，永久复用）。

输出格式
--------
一个 npz，里面按成员名存：
    <run_id>__probs   (N_study, 10) float32   study 级概率（study 内 mean 聚合）
    <run_id>__meta    json 字符串             model / size / 参数量 / fp32 MB / val_macro_auc
外加：
    study_ids         (N_study,) 字符串数组
    n_images          (N_study,) 每 study 图数（用于体位×图数分析）

⚠️ 聚合方式必须与 `src/make_submission.py --agg mean` 完全一致，
否则离线搜出来的组合和实际提交会对不上。这里照抄它的实现。
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset import NUM_CLASSES, CXRCache, CXRDataset, compute_stats  # noqa: E402
from src.train import build_model, log  # noqa: E402


def resolve_cache(cache_roots, size: int) -> Path:
    """在多个缓存根里找 `v1_<size>`。

    为什么允许多个根：保长宽比（pad-aspect）的成员放在另一个 root 下，
    但叶目录名仍然是 v1_320 —— 这样 CXRCache 一行都不用改。
    """
    roots = cache_roots if isinstance(cache_roots, (list, tuple)) else [cache_roots]
    for r in roots:
        cand = Path(r) / f"v1_{size}"
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "这些缓存根下都没有 v1_%d：%s" % (size, ", ".join(str(r) for r in roots)))


def find_ckpt(run_id: str, roots: list[Path]) -> Path | None:
    """在 results/*/<run_id>/best.pth 里找。找不到返回 None（不猜）。

    两种布局都要认：
        results/<batch>/<run_id>/best.pth    ← --results-root results
        <root>/<run_id>/best.pth             ← --results-root results/<batch>
    2026-11-02 那次作业只写了后一种，而调用方传的是 `--results-root results/<batch>`，
    于是变成 results/<batch>/*/<run_id>/best.pth，必然 0 命中、三个新成员全被跳过。
    这是调用方的错，但工具不该因此整个失效 —— 两种都可能有人写。
    """
    for root in roots:
        for pat in (f"{run_id}/best.pth", f"*/{run_id}/best.pth"):
            hits = sorted(root.glob(pat))
            if hits:
                return hits[0]
    return None


@torch.no_grad()
def predict_study(ckpt: Path, data_dir: Path, cache_root: Path,
                  split: str, batch_size: int, workers: int,
                  device: torch.device, want_tta: bool = False,
                  limit_studies: int = 0, input_size: int = 0):
    """返回 (study 级概率, hflip-TTA 的 study 级概率或 None, study_ids, 每 study 图数, 元信息)。

    want_tta=True 时多跑一遍水平翻转的前向，两次概率取平均。
    为什么是"同一批权重、多跑一遍"而不是训练时增强：这是**推理期**的 TTA，
    不增加任何权重体积，代价只是 2 倍前向时间。

    input_size > 0 时**覆盖 ckpt 里记录的输入分辨率**，用于多尺度 TTA：
    同一个 @320 训出来的权重喂 384 的缓存再推一遍。convnext / efficientnet
    是全卷积 + 自适应池化，任意尺寸都能吃；但训练/推理尺度不一致，分数可能
    掉，所以这条只做实测，不做假设。
    """
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    name = state.get("model_name") or state.get("config", {}).get("model")
    if not name:
        raise ValueError(f"{ckpt} 里没有 model_name")
    ckpt_size = int(state.get("size") or state.get("config", {}).get("size") or 320)
    size = int(input_size) if input_size else ckpt_size
    if size != ckpt_size:
        log(f"    ⚠️ 输入分辨率覆盖：ckpt 记录 {ckpt_size}，本次按 {size} 前向（多尺度 TTA）")
    cache_dir = resolve_cache(cache_root, size)
    if not cache_dir.exists():
        raise FileNotFoundError(f"缓存不存在: {cache_dir}")
    cache = CXRCache(cache_dir)
    mean, std = compute_stats(cache, "train")
    ds = CXRDataset(cache, split, None, None, train=False, mean=mean, std=std)
    if limit_studies:
        # 只给冒烟用：取前 N 个 study，正式批次不传这个参数
        keep = ds.study_list[:int(limit_studies)]
        ds = CXRDataset(cache, split, None, keep, train=False, mean=mean, std=std)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=workers,
                        pin_memory=(device.type == "cuda"))

    model = build_model(name, NUM_CLASSES, pretrained=False, size=size).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    def _pass(flip: bool):
        chunks, sidx_chunks = [], []
        for b in loader:
            x = b["image"].to(device, non_blocking=True)
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)
            if flip:
                x = torch.flip(x, dims=[-1])
            with torch.amp.autocast("cuda", dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                logits = model(x)
            chunks.append(torch.sigmoid(logits).float().cpu().numpy())
            sidx_chunks.append(b["study_idx"].numpy())
        return np.concatenate(chunks), np.concatenate(sidx_chunks)

    img_probs, sidx = _pass(False)
    img_probs_tta = None
    if want_tta:
        flip_probs, sidx_f = _pass(True)
        if not np.array_equal(sidx, sidx_f):
            raise RuntimeError("TTA 两遍的 study 顺序不一致 —— 这会静默错位，必须停下")
        img_probs_tta = (img_probs.astype(np.float64) +
                         flip_probs.astype(np.float64)) / 2.0

    # ---- study 聚合：与 make_submission.py 的 --agg mean 逐行等价 ----
    def _agg(ip):
        n_study = int(sidx.max()) + 1
        acc = np.zeros((n_study, NUM_CLASSES), dtype=np.float64)
        np.add.at(acc, sidx, np.asarray(ip, dtype=np.float64))
        cnt = np.bincount(sidx, minlength=n_study)
        return (acc / np.maximum(cnt, 1)[:, None]).astype(np.float32), cnt

    study_probs, cnt = _agg(img_probs)
    study_tta = _agg(img_probs_tta)[0] if img_probs_tta is not None else None

    n_par = sum(p.numel() for p in model.parameters())
    meta = {
        "run_id": ckpt.parent.name,
        "ckpt": str(ckpt),
        "model": name,
        "size": size,
        "n_params": int(n_par),
        "fp32_mb": round(n_par * 4 / 2**20, 2),
        "fp16_mb": round(n_par * 2 / 2**20, 2),
        "epoch": state.get("epoch"),
        "val_macro_auc": state.get("macro_auc"),
        "tta": "hflip" if want_tta else "none",
        # 训练时**选 best.pth 用的聚合方式**（src/train.py 用 cfg.agg）。
        # 这决定了这个权重在哪种 study 聚合口径下才是最优的。
        # 历史上 collect / 提交一律用 mean，所以 agg=max 的成员一直被用错了口径。
        "agg_trained": (state.get("config") or {}).get("agg"),
    }
    return (study_probs, study_tta, list(ds.study_list), cnt, meta,
            img_probs, np.asarray(sidx, dtype=np.int32))


def main() -> int:
    ap = argparse.ArgumentParser(description="缓存干净成员的 test/valid 预测")
    ap.add_argument("--run-ids", nargs="+", required=True,
                    help="要收集的 run_id 列表（如 g04_densenet201_320_e10_s42_full）")
    ap.add_argument("--split", default="test", choices=["test", "valid", "train"])
    ap.add_argument("--data-dir", required=True, help="cxr_first 的父目录")
    ap.add_argument("--cache-root", required=True, nargs="+",
                    help="含 v1_320 / v1_384 的目录；可以给多个（pad 缓存放另一个根）")
    ap.add_argument("--results-root", nargs="+", default=["results"])
    ap.add_argument("--out", required=True, help="输出 npz")
    ap.add_argument("--tta-out", default=None,
                    help="再输出一份 hflip-TTA 的 npz。给了它，同一批权重会多跑一遍翻转前向，"
                         "两次概率取平均 —— 不增加任何权重体积，只多花时间。")
    ap.add_argument("--limit-studies", type=int, default=0,
                    help="只跑前 N 个 study（**只给冒烟用**，正式批次不要传）")
    ap.add_argument("--input-size", type=int, default=0,
                    help="覆盖 ckpt 里记录的输入分辨率（0=用 ckpt 里的）。"
                         "多尺度 TTA 用：权重是 @320 训的，这里传 384 就会去读 "
                         "v1_384 缓存并按 384 前向。⚠️ 训练/推理尺度不一致，"
                         "分数可能掉，必须实测。")
    ap.add_argument("--save-image-level", action="store_true",
                    help="额外把**图级**概率和 study_idx 存进同一个 npz（<rid>__img / study_idx）。"
                         "用来诊断 study 聚合方式的损耗、以及 per-member 聚合口径。"
                         "体积很小：2218 图 × 10 类 × 4B ≈ 89KB/成员。")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = [Path(p) for p in args.results_root]
    out = Path(args.out)
    out_tta = Path(args.tta_out) if args.tta_out else None
    tta_on = out_tta is not None

    log("=" * 78)
    log(f"COLLECT  split={args.split}  n_members={len(args.run_ids)}  device={device}")
    log(f"         TTA={'hflip' if tta_on else 'off'}"
        + (f"  → 额外写 {out_tta}" if tta_on else ""))
    log("=" * 78)

    store: dict[str, np.ndarray] = {}
    store_tta: dict[str, np.ndarray] = {}
    metas: list[dict] = []
    study_ids: list[str] | None = None
    n_images: np.ndarray | None = None
    missing: list[str] = []
    failed: list[str] = []

    for i, rid in enumerate(args.run_ids, 1):
        ckpt = find_ckpt(rid, roots)
        if ckpt is None:
            log(f"[{i}/{len(args.run_ids)}] ❌ 找不到 {rid}/best.pth —— 跳过")
            missing.append(rid)
            continue
        try:
            probs, probs_tta, sids, cnt, meta, i_probs, i_sidx = predict_study(
                ckpt, Path(args.data_dir), [Path(p) for p in args.cache_root],
                args.split,
                args.batch_size, args.workers, device,
                want_tta=tta_on, limit_studies=args.limit_studies,
                input_size=args.input_size)
        except Exception as exc:
            log(f"[{i}/{len(args.run_ids)}] ❌ {rid} 失败: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            failed.append(rid)
            continue

        if study_ids is None:
            study_ids, n_images = sids, cnt
        elif sids != study_ids:
            log(f"[{i}/{len(args.run_ids)}] ❌ {rid} 的 study 顺序与已收集的不一致 —— 跳过"
                f"（这会静默错位，必须停下）")
            failed.append(rid)
            continue

        store[f"{rid}__probs"] = probs
        store[f"{rid}__meta"] = np.array(json.dumps(meta, ensure_ascii=False))
        if args.save_image_level:
            # 图级概率用 float32：2218×10×4B ≈ 89KB/成员，没必要省这点空间，
            # 而 float16 聚合会引入额外的舍入，干扰"聚合方式"这个变量本身的比较。
            store[f"{rid}__img"] = np.asarray(i_probs, dtype=np.float32)
            if "study_idx" not in store:
                store["study_idx"] = i_sidx
            elif not np.array_equal(store["study_idx"], i_sidx):
                log(f"[{i}/{len(args.run_ids)}] ❌ {rid} 的 study_idx 与已收集的不一致 —— 跳过")
                failed.append(rid)
                continue
        if tta_on:
            if probs_tta is None:
                log(f"[{i}/{len(args.run_ids)}] ❌ {rid} 没算出 TTA 概率")
                failed.append(rid)
                continue
            store_tta[f"{rid}__probs"] = probs_tta
            store_tta[f"{rid}__meta"] = np.array(json.dumps(meta, ensure_ascii=False))
        metas.append(meta)
        log(f"[{i}/{len(args.run_ids)}] ✅ {rid}  {meta['model']}@{meta['size']} "
            f"val={meta['val_macro_auc']}  fp32={meta['fp32_mb']}MB"
            f"  agg_trained={meta.get('agg_trained')}")

    if not metas:
        log("[FAIL] 一个成员都没收集到")
        return 2

    def _dump(path: Path, payload: dict, tag: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            study_ids=np.array(study_ids, dtype=str),
            n_images=np.asarray(n_images, dtype=np.int32),
            **payload,
        )
        log(f"已写 {tag} {path}  ({path.stat().st_size / 2**20:.1f} MB)")

    log("")
    log("=" * 78)
    _dump(out, store, "plain")
    if tta_on:
        _dump(out_tta, store_tta, "tta  ")
    log(f"成功 {len(metas)} / 请求 {len(args.run_ids)}")
    if missing:
        log(f"缺失 {len(missing)}: {missing}")
    if failed:
        log(f"失败 {len(failed)}: {failed}")
    log(f"study 数 {len(study_ids)}  图数 {int(n_images.sum())}")
    tot = sum(m["fp32_mb"] for m in metas)
    log(f"全部成员 fp32 合计 {tot:.1f} MB（fp16 约 {tot/2:.1f} MB）"
        f"  ← 500MB 预算要在**子集**里挑")
    log("=" * 78)

    (out.parent / "collect_meta.json").write_text(
        json.dumps({"split": args.split, "tta": "hflip" if tta_on else "none",
                    "members": metas, "missing": missing, "failed": failed},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if not failed else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc()
        log(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(3)
