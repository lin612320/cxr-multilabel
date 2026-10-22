#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 BioViL-T 的图像编码器权重映射进 torchvision 的 resnet50。

为什么需要这一步
----------------
我们的容器只有 torch + torchvision，没有 timm，也没有 hi-ml-multimodal。
但 BioViL-T 的图像侧就是标准的 ResNet-50（在 MIMIC-CXR 上继续训练过），
键名带两层前缀 `encoder.encoder.`，所以可以剥掉前缀直接喂给
torchvision.models.resnet50。

来源与完整性（2026-10-22 已核）
------------------------------
文件：biovil_t_image_model_proj_size_128.pt，109,745,561 字节
镜像：https://hf-mirror.com/microsoft/BioViL-T/resolve/main/...（官方 HF 的镜像）
sha256 与 HF 官方 LFS oid 完全一致：
  b2399d73dc2a68b9f3a1950e864ae0ecd24093fb07aa459d7e65807ebdc0fb77

用法
----
  python scripts/convert_biovil_weights.py \
      --src weights/biovil/biovil_t_image_model_proj_size_128.pt \
      --out weights/biovil/biovil_t_resnet50.pth
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import torch
import torchvision.models as tvm

PREFIX = "encoder.encoder."
EXPECT_SHA256 = "b2399d73dc2a68b9f3a1950e864ae0ecd24093fb07aa459d7e65807ebdc0fb77"


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-hash", action="store_true",
                    help="跳过 sha256 校验（只在没有官方 oid 可对时用）")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    if not src.exists():
        raise SystemExit(f"[FAIL] 源文件不存在：{src}")

    if not args.skip_hash:
        got = sha256_of(src)
        if got != EXPECT_SHA256:
            raise SystemExit(f"[FAIL] sha256 不匹配\n  期望 {EXPECT_SHA256}\n  实际 {got}")
        print(f"✅ 源文件 sha256 与 HF 官方 LFS oid 一致")

    raw = torch.load(src, map_location="cpu", weights_only=False)
    sd = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    print(f"源权重键数 = {len(sd)}")

    # ---- 剥前缀
    trunk = {}
    other = []
    for k, v in sd.items():
        if k.startswith(PREFIX):
            trunk[k[len(PREFIX):]] = v
        else:
            other.append(k)
    print(f"剥掉 `{PREFIX}` 后得到 {len(trunk)} 个 ResNet-50 键")
    print(f"非主干键 {len(other)} 个（投影头等，不使用）：{other[:6]}")

    # ---- 对照 torchvision resnet50
    ref = tvm.resnet50(weights=None)
    ref_sd = ref.state_dict()
    missing = [k for k in ref_sd if k not in trunk]
    unexpected = [k for k in trunk if k not in ref_sd]
    shape_bad = [k for k in trunk if k in ref_sd and tuple(trunk[k].shape) != tuple(ref_sd[k].shape)]

    print("\n=== 与 torchvision resnet50 的对照 ===")
    print(f"  覆盖 {len(ref_sd) - len(missing)}/{len(ref_sd)} 键")
    print(f"  missing    = {missing or '无'}")
    print(f"  unexpected = {unexpected or '无'}")
    print(f"  形状不符   = {shape_bad or '无'}")

    # fc 是我们本来就要换掉的分类头，缺它不算问题
    bone_missing = [k for k in missing if not k.startswith("fc.")]
    if bone_missing or shape_bad:
        raise SystemExit(f"[FAIL] 主干没对齐：missing={bone_missing} shape_bad={shape_bad}")
    print("  ✅ 主干全部对齐（只有 fc.* 缺失，分类头本来就要重建）")

    # ---- 真正 load 一遍验证（strict=False）
    msg = ref.load_state_dict(trunk, strict=False)
    print(f"  torch 层验证：missing={list(msg.missing_keys)} "
          f"unexpected={list(msg.unexpected_keys) or '无'}")

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": trunk, "model_name": "resnet50",
                "source": "microsoft/BiomedVLP-BioViL-T",
                "src_sha256": EXPECT_SHA256, "biovil": True}, out)
    print(f"\n✅ 已保存：{out}  ({out.stat().st_size/2**20:.1f} MB)")
    print("   下游 train.py 用 init_from 加载它即可")


if __name__ == "__main__":
    main()
