"""把 MoCo-CXR（斯坦福，CheXpert 20 万张无标签胸片自监督预训练）转成
torchvision 可直接加载的骨干权重。

官方 FAQ 已确认这类用法合规：
  「是否允许使用外部无标注胸部X光影像做自监督预训练？」→ **外部无标注可以用**

MoCo checkpoint 里有 encoder_q / encoder_k 两份（momentum 训练），取 encoder_q。
键名形如 module.encoder_q.layer1.0.conv1.weight，需要剥掉前缀。

输入通道：MoCo-CXR 在 CheXpert 灰度图上预训练，conv1/conv0 是单通道；
本项目输入是 3 通道灰度复制，故 repeat(1,3,1,1)/3 保持激活尺度。

用法：
    python scripts/convert_moco_weights.py --pt tmp/mocoxr/r8w.pth.tar
    python scripts/convert_moco_weights.py --pt tmp/mocoxr/d1w.pth.tar
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as tvm


def detect_arch(sd: dict, declared: str | None = None) -> str:
    """优先信 checkpoint 自带的 arch 字段，其次按键名推断。"""
    KNOWN = {"resnet18", "resnet34", "resnet50", "densenet121"}
    if declared in KNOWN:
        return declared
    sample = " ".join(list(sd)[:200])
    if "denseblock" in sample:
        return "densenet121"
    if "layer1" in sample:
        # resnet18/34 用 BasicBlock（downsample.1 后面还有 conv2），
        # resnet50 用 Bottleneck。用 layer1.0 里是否存在 conv3 来区分。
        has_conv3 = any(k.startswith("layer1.0.conv3") for k in sd)
        return "resnet50" if has_conv3 else "resnet18"
    raise ValueError("无法从键名推断架构")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print(f"[1/5] 加载 {args.pt}")
    ck = torch.load(args.pt, map_location="cpu", weights_only=False)
    sd_all = ck["state_dict"] if "state_dict" in ck else ck
    arch_declared = ck.get("arch") if isinstance(ck, dict) else None
    print(f"      arch(声明)={arch_declared}  epoch={ck.get('epoch') if isinstance(ck, dict) else '?'}")

    print("[2/5] 提取 encoder_q 并剥前缀")
    enc = {}
    for k, v in sd_all.items():
        if not k.startswith("module.encoder_q."):
            continue
        enc[k[len("module.encoder_q."):]] = v
    print(f"      encoder_q 条目: {len(enc)}")

    arch = detect_arch(enc, arch_declared if isinstance(arch_declared, str) else None)
    print(f"[3/5] 架构: {arch}（checkpoint 声明={arch_declared}）")

    if arch == "densenet121":
        m = tvm.densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, 10)
        c_first = "features.conv0.weight"
    elif arch == "resnet18":
        m = tvm.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 10)
        c_first = "conv1.weight"
    elif arch == "resnet34":
        m = tvm.resnet34(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 10)
        c_first = "conv1.weight"
    else:
        m = tvm.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 10)
        c_first = "conv1.weight"

    print(f"      首层键: {c_first}  moco={tuple(enc.get(c_first, torch.empty(0)).shape)}")

    tv_sd = m.state_dict()
    final = dict(tv_sd)
    copied = skipped = 0
    for k, v in tv_sd.items():
        if k not in enc:
            continue
        w = enc[k]
        if w.shape == v.shape:
            final[k] = w.clone()
            copied += 1
        elif k == c_first and w.dim() == 4 and w.shape[1] == 1 and v.shape[1] == 3:
            final[k] = w.repeat(1, 3, 1, 1) / 3.0
            copied += 1
            print(f"      {k}: {tuple(w.shape)} -> {tuple(final[k].shape)}（÷3 保尺度）")
        else:
            skipped += 1
            if skipped <= 5:
                print(f"      [skip] {k}: moco{tuple(w.shape)} vs tv{tuple(v.shape)}")

    print(f"[4/5] 复制 {copied} 项，跳过 {skipped} 项（分类头保持随机）")
    missing, unexpected = m.load_state_dict(final, strict=False)
    bone_missing = [k for k in missing if not (k.startswith("classifier") or k.startswith("fc"))]
    print(f"      missing(骨干) = {bone_missing or '无'}")
    print(f"      unexpected    = {list(unexpected) or '无'}")

    m.eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, 320, 320))
    print(f"[5/5] 前向: {tuple(out.shape)}（应为 (2,10)），值域 [{out.min():.3f}, {out.max():.3f}]")

    tag = Path(args.pt).stem.replace(".pth", "")
    out_path = Path(args.out or f"weights/mocoxr_{arch}_{tag}.pth")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": m.state_dict(),
        "model_name": arch,
        "size": 320,
        "source": "MoCo-CXR",
        "moco_ckpt": Path(args.pt).name,
        "note": f"encoder_q 提取；首层扩成 3 通道÷3；分类头随机初始化 10 类",
    }, out_path)
    mb = out_path.stat().st_size / 2 ** 20
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()[:16]
    n = sum(v.numel() for v in m.state_dict().values())
    print(f"\n[已保存] {out_path}  ({mb:.1f} MB, sha256={sha}...)")
    print(f"参数量: {n/1e6:.1f}M")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
