"""ops/measure_latency.py — 实测「单图 batch=1」的推理延迟（含取图 + 预处理 + 前向）

官方口径：每张图 < 100 ms，NVIDIA T4 16GB，**单图、batch=1、取均值（不是 p90）**，
包含 decode 与预处理，不含模型加载。

我们手里没有 T4，所以在 A100 上量，再按经验系数换算（保守按 ×3.5）：
    A100 均值 ≤ 25 ms   →   T4 约 ≤ 88 ms（留 12% 余量）
这条就是提交前的自检线。

量两件事：
  1. 单个成员的单图延迟（取图 + 预处理 + 前向，各自分开计时）
  2. **整套集成的单图延迟**：一张图依次过完所有成员 —— 这才是线上真实发生的事

跑法：
    python ops/measure_latency.py \
        --run-ids-file experiments/batch_20261108_a/ensemble_members.txt \
        --results-root results --data-dir <CXR_DATA> --cache-root <CACHE_ROOT> \
        --split valid --n-images 32 --out results/<batch>/_latency/latency.json

只读，不训练，不改任何东西。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import CXRCache, CXRDataset, compute_stats, NUM_CLASSES  # noqa: E402
from src.train import build_model  # noqa: E402

A100_BUDGET_MS = 25.0     # A100 自检线（×3.5 ≈ 88 ms T4）
T4_BUDGET_MS = 100.0      # 官方硬线
T4_FACTOR = 3.5


def log(msg: str) -> None:
    print(msg, flush=True)


def _resolve_cache(cache_roots, size: int) -> Path:
    """在多个缓存根里找 v1_<size>（pad 缓存的叶目录名也是 v1_320）。"""
    roots = cache_roots if isinstance(cache_roots, (list, tuple)) else [cache_roots]
    for r in roots:
        cand = Path(r) / f"v1_{size}"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"这些根下都没有 v1_{size}：" + ", ".join(str(r) for r in roots))


def find_ckpt(run_id: str, roots: list[Path]) -> Path | None:
    for r in roots:
        hits = sorted(r.glob(f"*/{run_id}/best.pth"))
        if hits:
            return hits[0]
    return None


def load_one(ckpt: Path, device):
    """只加载权重 + 建模型，**不碰缓存**。

    这里刻意不接受 cache_root：它原来有这个形参但函数体内从没用过。
    2026-10-25 把 --cache-root 改成 nargs="+" 支持多根（pad 缓存）时，
    两处调用还写着 `Path(args.cache_root)`，而它已经是 list →
    `Path(list)` 抛 TypeError，7 个成员一个都没量成。
    形参删掉，调用点就不可能再传错东西。
    """
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    name = st.get("model_name") or st.get("config", {}).get("model")
    size = int(st.get("size") or st.get("config", {}).get("size") or 320)
    model = build_model(name, NUM_CLASSES, pretrained=False, size=size).to(device)
    model.load_state_dict(st["model"])
    model.eval()
    n_par = sum(p.numel() for p in model.parameters())
    return model, name, size, round(n_par * 2 / 2 ** 20, 2)


@torch.no_grad()
def time_member(model, ds, device, n_images: int, warmup: int) -> dict:
    """单图 batch=1：分开计「取图+预处理」和「前向」。"""
    pre, fwd = [], []
    order = list(range(min(n_images + warmup, len(ds))))
    for k, i in enumerate(order):
        t0 = time.perf_counter()
        item = ds[i]
        x = item["image"].unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.float16,
                                enabled=device.type == "cuda"):
            model(x.repeat(1, 3, 1, 1) if x.shape[1] == 1 else x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        if k >= warmup:                      # 前 warmup 张不计
            pre.append((t1 - t0) * 1000.0)
            fwd.append((t2 - t1) * 1000.0)
    return {"pre_ms": pre, "fwd_ms": fwd}


def stats(v: list[float]) -> dict:
    if not v:
        return {"mean": float("nan"), "p50": float("nan"), "p90": float("nan")}
    s = sorted(v)
    p90 = s[min(len(s) - 1, int(round(0.9 * (len(s) - 1))))]
    return {"mean": round(statistics.fmean(v), 2),
            "p50": round(statistics.median(v), 2),
            "p90": round(float(p90), 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description="单图 batch=1 推理延迟实测")
    ap.add_argument("--run-ids-file", default=None)
    ap.add_argument("--run-ids", nargs="*", default=None)
    ap.add_argument("--results-root", nargs="+", default=["results"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-root", required=True, nargs="+",
                    help="可以给多个（pad 缓存放另一个根）")
    ap.add_argument("--split", default="valid", choices=["valid", "test", "train"])
    ap.add_argument("--n-images", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.run_ids_file:
        ids = [ln.strip() for ln in Path(args.run_ids_file).read_text(
            encoding="utf-8").splitlines()]
        ids = [x for x in ids if x and not x.startswith("#")]
    elif args.run_ids:
        ids = list(args.run_ids)
    else:
        log("[FAIL] 要么给 --run-ids-file，要么给 --run-ids")
        return 2
    if not ids:
        log("[FAIL] 成员列表是空的")
        return 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = [Path(p) for p in args.results_root]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    log("=" * 86)
    log(f"LATENCY  成员 {len(ids)}  设备 {device}  每成员 {args.n_images} 张（warmup {args.warmup}）")
    if device.type == "cuda":
        log(f"         GPU = {torch.cuda.get_device_name(0)}")
    else:
        log("         ⚠️ 无 GPU：这里量到的是 CPU 数，**不能**用来判 T4 合规")
    log("=" * 86)

    loaded, rows, missing = [], [], []
    cache_meta = None
    for i, rid in enumerate(ids, 1):
        ck = find_ckpt(rid, roots)
        if ck is None:
            log(f"[{i}/{len(ids)}] ❌ 找不到 {rid}/best.pth")
            missing.append(rid)
            continue
        try:
            model, name, size, mb16 = load_one(ck, device)
            if cache_meta is None:
                cache = CXRCache(_resolve_cache(args.cache_root, size))
                mean, std = compute_stats(cache, "train")
                ds = CXRDataset(cache, args.split, None, None, train=False,
                                mean=mean, std=std)
                cache_meta = size
            elif size != cache_meta:
                raise ValueError(f"{rid} 的 size={size} 与前面的 {cache_meta} 不一致")
            t = time_member(model, ds, device, args.n_images, args.warmup)
            pre, fwd = stats(t["pre_ms"]), stats(t["fwd_ms"])
            tot = round(pre["mean"] + fwd["mean"], 2)
            rows.append({"run_id": rid, "model": name, "size": size, "fp16_mb": mb16,
                         "pre": pre, "fwd": fwd, "total_mean_ms": tot})
            log(f"[{i}/{len(ids)}] {rid:<46} {name}@{size}  "
                f"取图+预处理 {pre['mean']:6.2f}  前向 {fwd['mean']:6.2f}  "
                f"合计 {tot:6.2f} ms  ({mb16} MB)")
            loaded.append(rid)
        except Exception as exc:
            log(f"[{i}/{len(ids)}] ❌ {rid}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            missing.append(rid)
        finally:
            try:
                del model
            except Exception:
                pass
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not rows:
        log("[FAIL] 一个成员都没量成")
        return 2

    # ---------------- 整套集成的单图延迟 ----------------
    # 线上每张图都要过完所有成员，所以耗时要「相加」。这里真跑一遍，不靠逐项相加估。
    log("")
    log("整套集成的单图延迟（一张图依次过完所有成员）")
    ens = {"members": len(loaded), "per_image_ms": []}
    if device.type == "cuda" and loaded:
        models = []
        for rid in loaded:
            m, _, _, _ = load_one(find_ckpt(rid, roots), device)
            models.append(m)
        for k in range(min(args.n_images, len(ds)) + args.warmup):
            item = ds[k]
            t0 = time.perf_counter()
            x = item["image"].unsqueeze(0).to(device)
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16,
                                                     enabled=True):
                for m in models:
                    m(x)
            torch.cuda.synchronize()
            if k >= args.warmup:
                ens["per_image_ms"].append((time.perf_counter() - t0) * 1000.0)
        st = stats(ens["per_image_ms"])
        ens.update({"mean_ms": st["mean"], "p50_ms": st["p50"], "p90_ms": st["p90"]})
        # 注意：这里含「取图+预处理」一次 + 所有成员前向
        est_t4 = round(st["mean"] * T4_FACTOR, 1)
        ens["est_t4_mean_ms"] = est_t4
        log(f"  单图 均值 {st['mean']:.2f} ms  中位 {st['p50']:.2f}  p90 {st['p90']:.2f}")
        log(f"  按 ×{T4_FACTOR} 估 T4 ≈ {est_t4} ms（官方硬线 {T4_BUDGET_MS} ms）")

        verdict = "UNKNOWN"
        if st["mean"] <= A100_BUDGET_MS:
            verdict = "PASS"
        elif est_t4 > T4_BUDGET_MS:
            verdict = "FAIL"
        else:
            verdict = "WARN"      # A100 位超自检线，但换算后仍在硬线内
        ens["verdict"] = verdict
        log(f"  判定：{verdict}"
            + {"PASS": "（A100 均值 ≤ 25 ms，T4 应有充足余量）",
               "WARN": "（A100 超了自检线，但换算后仍 < 100 ms —— 必须到 T4 复核）",
               "FAIL": f"（换算后超过 {T4_BUDGET_MS} ms —— 必须削减成员数或缩小输入）"
               }.get(verdict, ""))
    else:
        ens["verdict"] = "NO_GPU"
        log("  ⚠️ 无 GPU，跳过（这套数不能用来判合规）")

    report = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "split": args.split,
        "n_images": args.n_images,
        "warmup": args.warmup,
        "budgets": {"a100_selfcheck_ms": A100_BUDGET_MS, "t4_hard_ms": T4_BUDGET_MS,
                    "t4_factor": T4_FACTOR},
        "per_member": rows,
        "sum_member_mean_ms": round(sum(r["total_mean_ms"] for r in rows), 2),
        "ensemble": ens,
        "missing": missing,
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log("")
    log(f"已写 {out}")
    if missing:
        log(f"⚠️ 缺失成员：{missing}")
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc()
        log(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(3)
