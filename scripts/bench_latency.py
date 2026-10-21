#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按官方口径测端到端单图延迟，并给出分阶段耗时 + 预处理方案对比。

官方答疑 #24 的原话：
  「不考虑 batch，单次推理的时间，计算模型加载后，单张图片从读取到输出预测
    结果的所有处理时间」

2026-10-21 的教训：第一版脚本只报了总数（6 成员 p90 = 228.75ms），
定位不到瓶颈。真实原因是原图平均 6.67 百万像素（中位 2780x2544），
而基线预处理是「按原尺寸全解码再缩到 320」——
所以本版把 读文件 / 解码 / resize / 上卡 / 前向 五段分开计时，
并对比 full（全解码）与 draft（JPEG 缩尺度解码）两种预处理。

用法：
  python scripts/bench_latency.py --ckpt a.pth b.pth ... \
      --data-dir "$CXR_DATA/cxr_first" --n 40 --modes full draft --nmodels 6 3 1
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.train import build_model  # noqa: E402

NUM_CLASSES = 10
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def gather(root: Path, n: int) -> list[Path]:
    files = [p for p in sorted(root.rglob("*")) if p.suffix.lower() in EXTS]
    if not files:
        raise SystemExit(f"[FAIL] 在 {root} 下没找到图片（递归找 {sorted(EXTS)}）")
    step = max(1, len(files) // n)
    return files[::step][:n]


def load_models(paths: list[Path], device: torch.device):
    models, sizes = [], []
    for p in paths:
        st = torch.load(p, map_location="cpu", weights_only=False)
        nm = st.get("model_name") or st.get("config", {}).get("model")
        sz = int(st.get("size") or 320)
        m = build_model(nm, NUM_CLASSES, pretrained=False, size=sz).to(device)
        m.load_state_dict(st["model"])
        m.eval()
        models.append(m)
        sizes.append(sz)
        print(f"  {p.parent.name:44s} {nm:18s} @{sz}")
    if len(set(sizes)) != 1:
        raise SystemExit(f"[FAIL] 模型分辨率不一致 {sorted(set(sizes))}")
    return models, sizes[0]


def prep(path: Path, size: int, device: torch.device, mode: str, t: dict) -> torch.Tensor:
    """完整处理链，五段分别累加到 t。"""
    t0 = time.perf_counter()
    with open(path, "rb") as fh:
        buf = fh.read()
    t1 = time.perf_counter()

    img = Image.open(io.BytesIO(buf))
    if mode == "draft":
        # JPEG 专用：让解码器直接按 1/2、1/4、1/8 的尺度解，像素量骤降。
        # 对 PNG 等格式是 no-op，不会报错。
        img.draft("RGB", (size, size))
    img = img.convert("RGB")
    t2 = time.perf_counter()

    img = img.resize((size, size), Image.BILINEAR)
    t3 = time.perf_counter()

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    x = x.to(device, non_blocking=True)
    t4 = time.perf_counter()

    t["read"].append((t1 - t0) * 1000)
    t["decode"].append((t2 - t1) * 1000)
    t["resize"].append((t3 - t2) * 1000)
    t["todev"].append((t4 - t3) * 1000)
    return x


def run_case(models, size, files, device, mode, warmup, budget_ms):
    from collections import defaultdict
    t = defaultdict(list)
    fwd = []
    n = len(models)

    with torch.no_grad():
        for f in files[:warmup]:
            x = prep(f, size, device, mode, defaultdict(list))
            acc = None
            for m in models:
                o = torch.sigmoid(m(x))
                acc = o if acc is None else acc + o
            _ = acc / n
        if device.type == "cuda":
            torch.cuda.synchronize()

        for f in files[warmup:]:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            x = prep(f, size, device, mode, t)
            t4 = time.perf_counter()
            acc = None
            for m in models:
                o = torch.sigmoid(m(x))
                acc = o if acc is None else acc + o
            _ = acc / n
            if device.type == "cuda":
                torch.cuda.synchronize()
            t5 = time.perf_counter()
            fwd.append((t5 - t4) * 1000)

    def med(k):
        v = np.array(t[k])
        return float(np.median(v)) if len(v) else 0.0

    total = np.array(fwd) + np.array(t["read"]) + np.array(t["decode"]) + \
        np.array(t["resize"]) + np.array(t["todev"])
    p90 = float(np.percentile(total, 90))
    print(f"\n--- mode={mode:5s}  成员={n}  ---")
    print(f"  读文件 {med('read'):7.2f} | 解码 {med('decode'):7.2f} | "
          f"resize {med('resize'):7.2f} | 上卡 {med('todev'):7.2f} | "
          f"前向 {np.median(fwd):7.2f}")
    print(f"  合计 中位 {np.median(total):7.2f} ms   p90 {p90:7.2f} ms   "
          f"最大 {total.max():7.2f} ms   → {'✅ 通过' if p90 <= budget_ms else '❌ 超预算'}")
    return p90


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--budget-ms", type=float, default=100.0)
    ap.add_argument("--modes", nargs="+", default=["full", "draft"],
                    choices=["full", "draft"])
    ap.add_argument("--nmodels", nargs="+", type=int, default=None,
                    help="要测的成员数（从小到大）；默认只测全部")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    print(f"集成成员 {len(args.ckpt)} 个：")
    models, size = load_models([Path(p) for p in args.ckpt], device)

    files = gather(Path(args.data_dir), args.n + args.warmup)
    print(f"\n取样 {len(files)} 张（前 {args.warmup} 张热身不计时），分辨率 {size}")

    counts = args.nmodels or [len(models)]
    counts = [min(c, len(models)) for c in counts]

    print("\n" + "=" * 74)
    print("分阶段耗时 / 预处理方案对比")
    print("=" * 74)
    summary = {}
    for mode in args.modes:
        for c in sorted(counts):
            p90 = run_case(models[:c], size, files, device, mode,
                           args.warmup, args.budget_ms)
            summary[(mode, c)] = p90
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

    print("\n" + "=" * 74)
    print("汇总 p90（ms）")
    print("=" * 74)
    hdr = "  成员数 | " + " | ".join(f"{m:>8s}" for m in args.modes)
    print(hdr)
    for c in sorted(counts):
        row = " | ".join(f"{summary[(m, c)]:8.2f}" for m in args.modes)
        print(f"  {c:>6d} | {row}")
    print(f"\n预算 {args.budget_ms:.0f} ms")
    print("  若 full 超预算而 draft 通过，说明瓶颈在解码，不在模型：")
    print("  应把 draft 写进正式的预处理路径，而不是砍集成成员。")

    # ---- 精度影响：draft 换成小尺度解码，预测会变，但不能变太多
    if "full" in args.modes and "draft" in args.modes:
        print("\n" + "=" * 74)
        print("draft 对预测的影响（同图、同模型、只改解码尺度）")
        print("=" * 74)
        from collections import defaultdict
        with torch.no_grad():
            for f in files[:args.warmup]:
                _ = prep(f, size, device, "draft", defaultdict(list))
            if device.type == "cuda":
                torch.cuda.synchronize()
            deltas = []
            for f in files[args.warmup:]:
                pf, pd = None, None
                for mode, box in (("full", "f"), ("draft", "d")):
                    x = prep(f, size, device, mode, defaultdict(list))
                    acc = None
                    for m in models:
                        o = torch.sigmoid(m(x))
                        acc = o if acc is None else acc + o
                    acc = (acc / len(models)).squeeze(0).cpu().numpy()
                    if box == "f":
                        pf = acc
                    else:
                        pd = acc
                deltas.append(np.abs(pf - pd))
        d = np.array(deltas)                     # (n_img, 10)
        print(f"  逐图逐类 |Δp|：均值 {d.mean():.5f}  中位 {np.median(d):.5f}  "
              f"最大 {d.max():.5f}")
        print(f"  有超过 0.01 的格点：{int((d > 0.01).sum())} / {d.size}")
        safe = d.max() < 0.02
        print(f"  判定（阈值 max|Δp| < 0.02）：{'✅ 安全' if safe else '⚠️ 需复核'}")

    ok = any(v <= args.budget_ms for v in summary.values())
    print(f"\n存在合规方案：{'✅ 是' if ok else '❌ 否'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
