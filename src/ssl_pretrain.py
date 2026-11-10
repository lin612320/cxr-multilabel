#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在官方训练集上做自监督预训练（SimCLR），只用图像不用标签。

为什么做这条
------------
我们现在的底座是 ImageNet（自然图像），与胸部 X 光差一个域。之前测过「借用别人的
胸部权重」（MoCo-CXR / XRV）只有 ±0.0025，但那是别人的预训练；**在我们自己的
30,344 张图上做自监督**从来没试过。

规则明确允许：答疑 #22 原话「仅在官方训练数据上做自监督预训练允许」。

设计取舍
--------
- 复用 v1_320 缓存，在线 RandomResizedCrop 到 224。理由：SimCLR 的增广本身就要
  随机裁剪缩放，320→224 的在线缩放是免费附带的；而且 224 比 320 快约 2 倍，
  100 epoch 能压进一个 4 小时作业。
- 只读 cache.by_split['train']，绝不碰 valid/test。
- --max-hours 守卫：到点保存断点退出，下次 --resume 续跑。L2 的 MaxWall 是 4 小时，
  没有断点续训的长时间训练一定会被杀在半路。
- 只保存骨干（去掉分类头）的 state_dict，供下游 train.py 用 init_from 加载。

用法
----
  python src/ssl_pretrain.py --cache-dir $CXR_CACHE_320 \
      --model convnext_tiny --crop 224 --epochs 100 --max-hours 3.5 \
      --out results/ssl/convnext_t_ssl.pth
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset import CXRCache  # noqa: E402
from src.train import build_model  # noqa: E402


# ---------------------------------------------------------------- 骨干
def strip_head(model: nn.Module, name: str) -> tuple[nn.Module, int]:
    """把分类头换成 Identity，返回 (model, 特征维度)。逐族对应，与 _replace_head 一致。"""
    if name.startswith("densenet"):
        dim = model.classifier.in_features
        model.classifier = nn.Identity()
    elif name.startswith(("resnet", "resnext", "wide_resnet")):
        dim = model.fc.in_features
        model.fc = nn.Identity()
    elif name.startswith("convnext"):
        dim = model.classifier[-1].in_features
        model.classifier[-1] = nn.Identity()
    elif name.startswith("swin"):
        dim = model.head.in_features
        model.head = nn.Identity()
    elif name.startswith(("efficientnet", "regnet", "mobilenet")):
        dim = model.classifier[-1].in_features
        model.classifier[-1] = nn.Identity()
    elif name.startswith(("vit", "maxvit")):
        dim = model.heads.head.in_features
        model.heads = nn.Identity()
    else:
        raise ValueError(f"不认识的 backbone: {name}")
    return model, dim


class SimCLR(nn.Module):
    """骨干 + 两层投影头。投影头只在预训练用，不保存进最终权重。"""

    def __init__(self, backbone: nn.Module, dim: int, proj: int = 256):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(dim, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Linear(512, proj),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


# ---------------------------------------------------------------- 数据
class TwoViewCXR(Dataset):
    """每次返回同一张图的两个随机增广视图。标签完全不参与。"""

    def __init__(self, cache: CXRCache, crop: int, mean: float, std: float,
                 flip: bool = False):
        self.cache = cache
        self.idxs = list(cache.by_split["train"])
        if not self.idxs:
            raise RuntimeError("缓存里没有 train 划分")
        self.crop = crop
        self.mean, self.std = mean, std
        self.flip = flip

    def __len__(self) -> int:
        return len(self.idxs)

    @staticmethod
    def _augment(img: np.ndarray, crop: int, mean: float, std: float,
                 flip: bool, rng: np.random.Generator) -> torch.Tensor:
        x = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)  # (1,H,W)
        h, w = x.shape[-2:]
        # 随机裁剪缩放（SimCLR 的核心增广）：面积 30%~100%
        area = rng.uniform(0.30, 1.0)
        ar = rng.uniform(3 / 4, 4 / 3)
        ch = int(round(math.sqrt(area * h * w / ar)))
        cw = int(round(math.sqrt(area * h * w * ar)))
        ch, cw = min(ch, h), min(cw, w)
        top = rng.integers(0, h - ch + 1)
        left = rng.integers(0, w - cw + 1)
        x = x[:, top:top + ch, left:left + cw]
        x = F.interpolate(x.unsqueeze(0), size=(crop, crop),
                          mode="bilinear", align_corners=False).squeeze(0)
        if flip and rng.random() < 0.5:
            x = torch.flip(x, dims=[-1])
        # 亮度/对比度抖动（胸部 X 光的曝光差异很大）
        if rng.random() < 0.8:
            b = float(rng.uniform(-0.2, 0.2))
            c = float(rng.uniform(0.8, 1.2))
            x = torch.clamp((x - 0.5) * c + 0.5 + b, 0.0, 1.0)
        x = (x - mean) / std
        return x.repeat(3, 1, 1)

    def __getitem__(self, k: int):
        i = self.idxs[k]
        img = self.cache.image(i)
        rng = np.random.default_rng((torch.initial_seed() + k) % (2**32))
        return (self._augment(img, self.crop, self.mean, self.std, self.flip, rng),
                self._augment(img, self.crop, self.mean, self.std, self.flip, rng))


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temp: float) -> torch.Tensor:
    """SimCLR 的 NT-Xent。2N 个样本，正样本是同一张图的另一个视图。

    ⚠️ 必须在彻底关掉 autocast 的上下文里算。

    2026-10-22 连续踩了两次，记清楚：
      第一次：直接对 half 张量 fill_diagonal_(-1e9) → fp16 最大只有 65504，溢出。
      第二次：以为在函数开头加 .float() 就够了 —— **不够**。调用点在
         `torch.autocast(...)` 里，而 matmul 在 autocast 的降精度名单上，
         z @ z.t() 会把 fp32 输入重新降成 fp16，sim 又是 half，照样溢出。
    所以这里用 `torch.autocast(enabled=False)` 把整个计算包住，而不是只转 dtype。
    SimCLR 原实现也是把损失放在 fp32 —— 对比损失对数值范围很敏感。
    """
    with torch.autocast(device_type=z1.device.type, enabled=False):
        z1, z2 = z1.float(), z2.float()
        n = z1.shape[0]
        z = torch.cat([z1, z2], dim=0)
        z = F.normalize(z, dim=1)
        sim = z @ z.t() / temp
        sim.fill_diagonal_(-1e9)
        tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
        return F.cross_entropy(sim, tgt)


# ---------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--model", default="convnext_tiny")
    ap.add_argument("--crop", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--flip", action="store_true",
                    help="开启水平翻转。默认关闭：胸片左右有解剖含义，"
                         "而且这个数据集里左右标记不一定规范")
    ap.add_argument("--max-hours", type=float, default=3.5,
                    help="到点保存断点退出，避免被 L2 的 4 小时 MaxWall 杀掉")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="只跑 2 个 batch 验证代码路径")
    ap.add_argument("--scratch", action="store_true",
                    help="不加载预训练权重（只用于本地 CPU 冒烟，正式跑不要开）")
    ap.add_argument("--init-from", default=None,
                    help="从**本地**骨干权重开始做 SSL 续训（例如 ImageNet-22k 的转换件）。"
                         "给了它就不再加载 torchvision 的 ImageNet-1k 权重 —— "
                         "「22k 预训练 + 官方训练集 SSL」这个组合是我们在合规范围内能造出的"
                         "唯一新信息源。骨干参数有缺口会直接抛错，不会静默从零训。")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = CXRCache(args.cache_dir)
    mean, std = 0.5, 0.25          # 缓存已按这个口径做过统计，见 stats_train.json
    try:
        st = json.loads((Path(args.cache_dir) / "stats_train.json").read_text())
        mean, std = float(st["mean"]), float(st["std"])
    except Exception:
        print(f"[ssl] ⚠️ 读不到 stats_train.json，用默认 mean={mean} std={std}")

    # 初始化优先级：--scratch > --init-from（本地权重）> torchvision ImageNet-1k
    _pretrained = (not args.scratch) and (args.init_from is None)
    base, dim = strip_head(build_model(args.model, 10, _pretrained, size=args.crop), args.model)
    if args.init_from:
        from src.train import init_missing_backbone_keys
        _p = Path(args.init_from)
        if not _p.exists():
            raise FileNotFoundError(f"--init-from 指向的权重不存在: {_p}")
        _st = torch.load(_p, map_location="cpu", weights_only=False)
        _sd = _st.get("model") or _st.get("state_dict") or _st if isinstance(_st, dict) else _st
        _miss, _unexp = base.load_state_dict(_sd, strict=False)
        _bad = init_missing_backbone_keys(_miss)
        print(f"[ssl] init_from={_p.name}  missing(骨干)={_bad or '无'}  unexpected={len(_unexp)}")
        if _bad:
            raise RuntimeError(
                f"--init-from 的骨干参数有 {len(_bad)} 个没装上（例：{_bad[:5]}）。"
                f"继续训等于从零开始，已中止。检查转换脚本/路径。")
    model = SimCLR(base, dim).to(dev)
    n_par = sum(p.numel() for p in model.backbone.parameters())
    print(f"[ssl] backbone={args.model}  params={n_par/1e6:.2f}M  特征维度={dim}")

    ds = TwoViewCXR(cache, args.crop, mean, std, flip=args.flip)
    print(f"[ssl] train 图数={len(ds):,}  crop={args.crop}  batch={args.batch_size}")

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.workers, drop_last=True, pin_memory=(dev.type == "cuda"))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_ep = max(len(dl), 1)
    total = steps_per_ep * args.epochs
    warm = steps_per_ep * args.warmup_epochs

    def lam(step: int) -> float:
        if step < warm:
            return (step + 1) / max(warm, 1)
        prog = (step - warm) / max(total - warm, 1)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_suffix(".resume.pth")

    start_ep = 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_ep = int(ck["epoch"])
        print(f"[ssl] 从断点续训：epoch {start_ep}")

    t0 = time.time()
    gstep = start_ep * steps_per_ep
    for ep in range(start_ep, args.epochs):
        model.train()
        run, nb = 0.0, 0
        for v1, v2 in dl:
            v1 = v1.to(dev, non_blocking=True)
            v2 = v2.to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = nt_xent(model(v1), model(v2), args.temp)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            gstep += 1
            run += float(loss.detach())
            nb += 1
            if args.dry_run and nb >= 2:
                break
        el = (time.time() - t0) / 60
        print(f"[ssl] epoch {ep+1}/{args.epochs}  loss={run/max(nb,1):.4f}  "
              f"lr={sched.get_last_lr()[0]:.2e}  已用 {el:.1f} 分钟", flush=True)

        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep + 1,
                    "args": vars(args)}, ckpt_path)

        if args.dry_run:
            break
        if el >= args.max_hours * 60:
            # ⚠️ 必须先存骨干再退出：下游微调靠这个文件，只存断点会让整条链断掉。
            #    没训满的骨干仍然可用，比没有强。
            torch.save({"model": model.backbone.state_dict(),
                        "model_name": args.model, "crop": args.crop,
                        "epochs": ep + 1, "ssl": True, "partial": True}, out_path)
            print(f"[ssl] 到 {args.max_hours} 小时上限（epoch {ep+1}），"
                  f"已保存【部分】骨干到 {out_path}；断点保留，可续训")
            return

    # 只保存骨干，去掉投影头 —— 下游 train.py 用它当初始化
    torch.save({"model": model.backbone.state_dict(), "model_name": args.model,
                "crop": args.crop, "epochs": args.epochs, "ssl": True},
               out_path)
    print(f"[ssl] 完成，骨干已保存：{out_path}")
    if ckpt_path.exists():
        ckpt_path.unlink()
        print("[ssl] 断点文件已清理")


if __name__ == "__main__":
    main()
