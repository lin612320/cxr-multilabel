#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按官方口径测端到端单图延迟。

官方答疑 #24 的原话：
  「不考虑 batch，单次推理的时间，计算模型加载后，单张图片从读取到输出预测
    结果的所有处理时间」

所以计时必须包含：读文件 → 解码 → resize → 归一化 → 送 GPU → 每个模型前向 → 集成平均。
不能只测 forward，也不能用 batch 摊销。这条是晋级复现校验的硬门槛（≤100ms）。

用法：
  python scripts/bench_latency.py \
      --ckpt a.pth b.pth ... \
      --data-dir "$CXR_DATA/cxr_first" --n 60
"""
from __future__ import annotations

import argparse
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
        raise SystemExit(f"[FAIL] 模型分辨率不一致 {sorted(set(sizes))}，"
                         "本脚本只支持同分辨率集成")
    return models, sizes[0]


def one_image(path: Path, size: int, device: torch.device) -> torch.Tensor:
    """完整走一遍官方口径的处理链：读 → 解码 → resize → 归一化 → 上卡。"""
    with open(path, "rb") as fh:              # 1) 读文件（必须计时）
        buf = fh.read()
    import io
    img = Image.open(io.BytesIO(buf)).convert("RGB")   # 2) 解码
    img = img.resize((size, size), Image.BILINEAR)     # 3) resize
    arr = np.asarray(img, dtype=np.float32) / 255.0    # 4) 归一化
    arr = (arr - MEAN) / STD
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return x.to(device, non_blocking=True)             # 5) 上卡


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--budget-ms", type=float, default=100.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    print(f"集成成员 {len(args.ckpt)} 个：")
    models, size = load_models([Path(p) for p in args.ckpt], device)
    n_members = len(models)

    files = gather(Path(args.data_dir), args.n + args.warmup)
    print(f"\n取样 {len(files)} 张（前 {args.warmup} 张作热身，不计时），"
          f"分辨率 {size}")

    with torch.no_grad():
        for f in files[:args.warmup]:
            x = one_image(f, size, device)
            acc = None
            for m in models:
                out = torch.sigmoid(m(x))
                acc = out if acc is None else acc + out
            _ = acc / n_members
        if device.type == "cuda":
            torch.cuda.synchronize()

        times = []
        for f in files[args.warmup:]:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            x = one_image(f, size, device)
            acc = None
            for m in models:
                out = torch.sigmoid(m(x))
                acc = out if acc is None else acc + out
            _ = acc / n_members
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)

    t = np.array(times)
    print(f"\n=== 端到端单图延迟（{len(t)} 张）===")
    print(f"  均值 {t.mean():7.2f} ms")
    print(f"  中位 {np.median(t):7.2f} ms")
    print(f"  p90  {np.percentile(t, 90):7.2f} ms")
    print(f"  最大 {t.max():7.2f} ms")
    if device.type == "cuda":
        print(f"  显存峰值 {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")

    worst = float(np.percentile(t, 90))
    ok = worst <= args.budget_ms
    print(f"\n预算 {args.budget_ms:.0f} ms（按 p90 判）→ "
          f"{'✅ 通过' if ok else '❌ 超预算'}")
    print(f"成员数 {n_members}，若需腾时间可考虑减少成员")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
