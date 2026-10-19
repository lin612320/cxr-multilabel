"""把 torchxrayvision 的胸片预训练 DenseNet121 转成 torchvision 可直接加载的权重。

背景（官方 FAQ 已确认）：
    「可以用外部开源的预训练模型权重，不限制」，且明确点名 torchxrayvision 合规。

做法：
    只取 features.*（骨干），跳过 classifier.*（xrv 是 18 类，我们是 10 类）。
    conv0 在 xrv 里是单通道 (64,1,7,7)，我们项目输入是 3 通道灰度复制，
    所以把 (64,1,7,7) 复制成 (64,3,1,7,7)/3 保持激活尺度。

产出：
    weights/xrv_densenet121_<weights>.pth
    格式与 train.py 的 best.pth 兼容，可直接作为初始化权重。

用法：
    python scripts/convert_xrv_weights.py --weights densenet121-res224-all
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
import torchvision.models as tvm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="densenet121-res224-all",
                    help="xrv 权重名：all / chex / nih / pc / rsna / mimic_nb / mimic_ch")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torchxrayvision as xrv

    print(f"[1/4] 加载 xrv 权重: {args.weights}")
    xrv_m = xrv.models.DenseNet(weights=args.weights)
    xrv_sd = xrv_m.state_dict()

    print("[2/4] 建 torchvision densenet121 并换成 10 类头")
    import torch.nn as nn

    m = tvm.densenet121(weights=None)
    m.classifier = nn.Linear(m.classifier.in_features, 10)
    tv_sd = m.state_dict()          # ← 以 10 类头为基准，避免 classifier 形状冲突

    print("[3/4] 映射 features.*")
    new_sd = dict(tv_sd)
    copied = 0
    for k in tv_sd:
        if not k.startswith("features."):
            continue
        if k not in xrv_sd:
            continue
        w = xrv_sd[k]
        if w.shape == tv_sd[k].shape:
            new_sd[k] = w.clone()
            copied += 1
        elif k == "features.conv0.weight" and w.shape[1] == 1:
            # 单通道 → 三通道：复制并除以 3，保持激活尺度
            new_sd[k] = w.repeat(1, 3, 1, 1) / 3.0
            copied += 1
            print(f"      conv0: {tuple(w.shape)} -> {tuple(new_sd[k].shape)}（÷3 保尺度）")

    print(f"      复制 {copied} 个 features 键；classifier 为随机初始化的 10 类头")
    missing, unexpected = m.load_state_dict(new_sd, strict=False)
    if unexpected:
        print(f"      ⚠️ unexpected: {unexpected}")
    # missing 里应只有 classifier.weight / classifier.bias
    ms = [k for k in missing if not k.startswith("classifier.")]
    if ms:
        print(f"      ⚠️ 骨干有缺失键: {ms}")
    else:
        print(f"      missing 仅限分类头: {missing}")

    m.eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, 320, 320))
    print(f"[4/4] 前向: {tuple(out.shape)}（应为 (2,10)），值域 "
          f"[{out.min():.3f}, {out.max():.3f}]")

    out_path = Path(args.out or f"weights/xrv_densenet121_{args.weights.replace('densenet121-res224-','')}.pth")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": m.state_dict(),
        "model_name": "densenet121",
        "size": 320,
        "source": "torchxrayvision",
        "xrv_weights": args.weights,
        "note": "features.* 来自胸片预训练；classifier 为随机初始化的 10 类头；conv0 已扩成 3 通道",
    }
    torch.save(payload, out_path)
    size_mb = out_path.stat().st_size / 2 ** 20
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()[:16]
    print(f"\n[已保存] {out_path}  ({size_mb:.1f} MB, sha256={sha}...)")
    print(f"参数量: {sum(v.numel() for v in m.state_dict().values())/1e6:.1f}M")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
