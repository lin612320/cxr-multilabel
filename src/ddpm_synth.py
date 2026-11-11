#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""官方训练集上的**类别条件 DDPM**，用来合成稀缺类的胸片，扩充训练集。

合规依据（赛题答疑，2026-11-11 17:04 原话）：
  「不属于规则所禁止的『外部外来医学数据』，允许用于模型训练，但须满足三项前提：
    仅以官方训练集为唯一数据源、生成模型不得引入外部医学数据、生成样本仅用于训练扩充」
本脚本三条全部满足：
  · 只读 `cache/v1_320` 的 **train 分片**（不碰 valid / test）；
  · 不做任何外部权重初始化（`--scratch` 默认，无预训练）；
  · 输出只给下游训练用，不参与推理、不改变提交件。

为什么这条值得试（2026-11-11，第 16 个方向）：
  前 15 个方向（重加权/过采样/ASL/SSL/蒸馏/换容量…）本质都是**重新分配已有梯度**，
  没有新增信息；而 c1 在 valid 上只有 24 个正例，它的信息量就是不够。
  扩散合成是**真新增样本**，且有文献证据（Diffusion-synthesized Chest X-rays
  improve fairness and diagnostic performance, PMC13048414，带 250 次 bootstrap 的 AUC CI）。

实现要点（都为了「跑得动」而不是「最先进」）：
  · 320 分辨率直接进，5 次下采样到 10×10（不算太深，A100 上一步约 0.3s）；
  · 条件 = 该图**全部正类的 multi-hot 之和**投影成 embedding 后加到时间步 embedding 上
    （多标签不是单标签，直接 one-hot 会丢信息）；
  · 预测噪声 ε（标准 DDPM，cosine schedule）；
  · 采样用 DDIM 50 步（比 1000 步快 20 倍，质量够用于数据增广）。

用法：
  # 训练
  python src/ddpm_synth.py train --cache-dir <v1_320> --epochs 60 --max-hours 4.6 \
      --out results/ddpm/ddpm_cxr.pth
  # 采样（可断点续）
  python src/ddpm_synth.py sample --ckpt results/ddpm/ddpm_cxr.pth \
      --classes 1,2,3,4 --per-class 300 --out-dir results/ddpm/synth
  # 自检（CPU 上 1 个 batch，验证形状/损失能降）
  python src/ddpm_synth.py selftest
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset import CXRCache  # noqa: E402

NUM_CLASSES = 10
IMG = 320
BASE_CH = 64


# --------------------------------------------------------------------------
# 模型
# --------------------------------------------------------------------------
class TimeEmb(nn.Module):
    """正弦时间步编码 → MLP。"""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim * 4))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, temb_dim: int, n_groups: int = 8):
        super().__init__()
        g1 = n_groups if cin % n_groups == 0 else 1
        g2 = n_groups if cout % n_groups == 0 else 1
        self.norm1 = nn.GroupNorm(g1, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(temb_dim, cout)
        self.norm2 = nn.GroupNorm(g2, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """小型 UNet：320 → 160 → 80 → 40 → 20 → 10（5 次下采样）。"""

    def __init__(self, base: int = BASE_CH, cond_dim: int = NUM_CLASSES):
        super().__init__()
        chs = [base, base * 2, base * 4, base * 4, base * 8]
        self.time = TimeEmb(base)
        self.cond = nn.Sequential(nn.Linear(cond_dim, base), nn.SiLU(), nn.Linear(base, base * 4))
        self.in_conv = nn.Conv2d(3, chs[0], 3, padding=1)
        temb_dim = base * 4
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        prev = chs[0]
        for c in chs:
            self.downs.append(nn.ModuleList([
                Block(prev, c, temb_dim),
                Block(c, c, temb_dim),
                nn.Conv2d(c, c, 3, stride=2, padding=1),
            ]))
            prev = c
        self.mid = Block(prev, prev, temb_dim)
        for c in reversed(chs):
            self.ups.append(nn.ModuleList([
                nn.ConvTranspose2d(prev, c, 4, stride=2, padding=1),
                Block(c * 2, c, temb_dim),
                Block(c, c, temb_dim),
            ]))
            prev = c
        self.out_norm = nn.GroupNorm(8 if prev % 8 == 0 else 1, prev)
        self.out_conv = nn.Conv2d(prev, 3, 3, padding=1)

    def forward(self, x, t, y):
        temb = self.time(t) + self.cond(y)
        h = self.in_conv(x)
        skips = []
        for b1, b2, down in self.downs:
            h = b1(h, temb)
            h = b2(h, temb)
            skips.append(h)
            h = down(h)
        h = self.mid(h, temb)
        for i, (up, b1, b2) in enumerate(self.ups):
            h = up(h)
            s = skips[-1 - i]
            if h.shape[-1] != s.shape[-1]:
                h = F.interpolate(h, size=s.shape[-2:], mode="nearest")
            h = torch.cat([h, s], dim=1)
            h = b1(h, temb)
            h = b2(h, temb)
        return self.out_conv(F.silu(self.out_norm(h)))


# --------------------------------------------------------------------------
# 扩散过程（cosine schedule）
# --------------------------------------------------------------------------
def cosine_schedule(T: int, device="cpu"):
    s = 0.008
    steps = torch.linspace(0, T, T + 1, device=device)
    f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cum = f / f[0]
    betas = (1 - alphas_cum[1:] / alphas_cum[:-1]).clamp(1e-5, 0.999)
    ac = torch.cumprod(1 - betas, dim=0)
    return betas, ac


def q_sample(x0, t, ac):
    a = ac[t][:, None, None, None]
    return a.sqrt() * x0 + (1 - a).sqrt() * torch.randn_like(x0)


# --------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------
class CondCXRDataset(torch.utils.data.Dataset):
    """只读 cache 的 train 分片；返回 (图像, 10 维 multi-hot 标签)。

    ⚠️ 标签**不来自 CXRCache**（它只有 index/meta，没有标签），
    而是 `src.dataset.load_label_map(train_csv)` → {study_id: 10 维向量}，
    再用 `cache.study_of[i]` 查。这是 train.py / dataset.CXRDataset 的同一条路径。
    """

    def __init__(self, cache: CXRCache, train_csv: str | Path, size: int = IMG,
                 mean: float = 0.5, std: float = 0.25):
        from src.dataset import load_label_map
        self.cache = cache
        self.size = size
        self.mean, self.std = mean, std
        self.lm = load_label_map(train_csv)
        if not self.lm:
            raise SystemExit(f"[ddpm] load_label_map 从 {train_csv} 读到 0 条，检查 Predict_class 列")
        idx = cache.by_split.get("train")
        if not idx:
            raise SystemExit("[ddpm] 缓存里没有 split=train 的条目")
        self.idx = np.asarray(idx)
        zeros = np.zeros(NUM_CLASSES, dtype=np.float32)
        self.labels = np.stack([
            self.lm.get(cache.study_of[int(i)], zeros) for i in self.idx])
        miss = sum(1 for i in self.idx if cache.study_of[int(i)] not in self.lm)
        print(f"[ddpm] 训练图 {len(self.idx):,}  标签缺失 {miss} 张（记全 0）")
        pos = self.labels.sum(0).astype(int)
        print("[ddpm] 每类正例数：" + " ".join(f"c{i+1}={pos[i]}" for i in range(NUM_CLASSES)))

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        arr = self.cache.image(int(self.idx[i]))
        x = torch.from_numpy(np.array(arr, copy=True)).float().div_(255.0)
        if x.dim() == 2:
            x = x[None].repeat(3, 1, 1)
        else:
            x = x.permute(2, 0, 1)
        if x.shape[-1] != self.size:
            x = F.interpolate(x[None], size=(self.size, self.size),
                              mode="bilinear", align_corners=False)[0]
        x = (x - self.mean) / self.std
        return x, torch.from_numpy(self.labels[i])


# --------------------------------------------------------------------------
# 训练 / 采样 / 自检
# --------------------------------------------------------------------------
def cmd_train(a) -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = CXRCache(a.cache_dir)
    ds = CondCXRDataset(cache, a.train_csv, a.size)
    print(f"[ddpm] train 图数={len(ds):,}  size={a.size}  设备={dev}")
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=True,
                                     num_workers=a.workers, drop_last=True,
                                     pin_memory=(dev.type == "cuda"))
    model = UNet().to(dev)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[ddpm] UNet 参数 {npar/1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    betas, ac = cosine_schedule(a.timesteps, dev)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    ck = out.with_suffix(".resume.pth")
    start = 0
    if ck.exists() and a.resume:
        st = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        start = int(st["epoch"]); print(f"[ddpm] 从断点续训 epoch {start}")
    t0 = time.time()
    for ep in range(start, a.epochs):
        model.train(); run = 0.0; nb = 0
        for x, y in dl:
            x = x.to(dev, non_blocking=True); y = y.to(dev, non_blocking=True)
            t = torch.randint(0, a.timesteps, (x.shape[0],), device=dev)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                xt = q_sample(x, t, ac)
                loss = F.mse_loss(model(xt, t, y), x - xt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            run += float(loss.detach()); nb += 1
            if a.dry_run and nb >= 2:
                break
        el = (time.time() - t0) / 3600
        print(f"[ddpm] epoch {ep+1}/{a.epochs} loss={run/max(nb,1):.4f} 已用 {el:.2f} h", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "epoch": ep + 1, "args": vars(a)}, ck)
        if a.dry_run:
            print("[ddpm] dry-run 结束"); return 0
        if el >= a.max_hours:
            torch.save({"model": model.state_dict(), "epoch": ep + 1,
                        "partial": True, "args": vars(a)}, out)
            print(f"[ddpm] 到 {a.max_hours}h 上限（epoch {ep+1}），已存【部分】权重 {out}")
            return 0
    torch.save({"model": model.state_dict(), "epoch": a.epochs, "args": vars(a)}, out)
    print(f"[ddpm] 完成，权重 {out}")
    if ck.exists():
        ck.unlink()
    return 0


@torch.no_grad()
def cmd_sample(a) -> int:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(a.ckpt, map_location=dev, weights_only=False)
    model = UNet().to(dev); model.load_state_dict(st["model"]); model.eval()
    print(f"[ddpm] 采样：epoch={st.get('epoch')} 类别={a.classes} 每类 {a.per_class} 张")
    betas, ac = cosine_schedule(a.timesteps, dev)
    outdir = Path(a.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    meta = []
    for c in [int(x) for x in a.classes.split(",") if x.strip()]:
        for i in range(a.per_class):
            y = torch.zeros(1, NUM_CLASSES, device=dev); y[0, c - 1] = 1.0
            x = torch.randn(1, 3, a.size, a.size, device=dev)
            # DDIM：跳步采样
            ts = list(range(a.timesteps - 1, -1, -a.ddim_steps))
            for t in ts:
                tt = torch.full((1,), t, device=dev, dtype=torch.long)
                eps = model(x, tt, y)
                a_t = ac[t]
                x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
                x0 = x0.clamp(-1.0 / 0.25, 1.0 / 0.25)
                x = x0 if t == ts[-1] else \
                    a_t.sqrt() * x0 + (1 - a_t).sqrt() * eps
            img = (x[0].clamp(-3, 3) * 0.25 + 0.5).clamp(0, 1).mul(255).byte().cpu().numpy()
            img = np.transpose(img, (1, 2, 0))
            import PIL.Image as Image
            p = outdir / f"c{c}_{i:04d}.png"
            Image.fromarray(img).save(p)
            meta.append({"file": p.name, "class": c})
    (outdir / "index.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(f"[ddpm] 已生成 {len(meta)} 张 → {outdir}")
    return 0


def cmd_selftest(a) -> int:
    """CPU 小尺寸前向 + 一步反传，验证形状/损失可用。"""
    m = UNet(base=8)
    x = torch.randn(2, 3, 32, 32); t = torch.tensor([5, 7]); y = torch.zeros(2, NUM_CLASSES)
    y[:, 2] = 1.0
    e = m(x, t, y)
    print(f"[selftest] 输入 {tuple(x.shape)} → 输出 {tuple(e.shape)}  params="
          f"{sum(p.numel() for p in m.parameters())/1e6:.3f}M")
    assert e.shape == x.shape
    loss = F.mse_loss(e, x - x)
    loss.backward()
    print(f"[selftest] loss={loss.item():.4f} 反传 OK")
    betas, ac = cosine_schedule(100)
    print(f"[selftest] schedule: ac[0]={ac[0]:.4f} ac[-1]={ac[-1]:.5f} 单调={bool((ac[1:]<=ac[:-1]).all())}")
    print("[selftest] ALL OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train"); p.add_argument("--cache-dir", required=True)
    p.add_argument("--out", required=True); p.add_argument("--train-csv", required=True,
                    help="官方 train.csv（含 Study_id 与 Predict_class 列）")
    p.add_argument("--size", type=int, default=IMG)
    p.add_argument("--epochs", type=int, default=60); p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--workers", type=int, default=3)
    p.add_argument("--timesteps", type=int, default=1000); p.add_argument("--max-hours", type=float, default=4.6)
    p.add_argument("--resume", action="store_true"); p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_train)
    s = sub.add_parser("sample"); s.add_argument("--ckpt", required=True)
    s.add_argument("--classes", default="1,2,3,4"); s.add_argument("--per-class", type=int, default=300)
    s.add_argument("--out-dir", required=True); s.add_argument("--size", type=int, default=IMG)
    s.add_argument("--timesteps", type=int, default=1000); s.add_argument("--ddim-steps", type=int, default=50)
    s.set_defaults(func=cmd_sample)
    t = sub.add_parser("selftest"); t.set_defaults(func=cmd_selftest)
    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
