#!/usr/bin/env python3
"""code/model.py — 模型结构与权重装载。

只依赖 torch / torchvision。**推理侧只需要这个文件 + utils.py。**

为什么单独成文件
----------------
官方附录 A 规定 `code/` 下必须有 `model.py`。更实际的理由是：训练代码有 1900 行
（SupCon / EMA / 采样器 / 各种损失），而推理只需要「按 backbone 名搭出结构 +
换掉分类头」这 100 行。把推理路径压到最小，才能保证主办方复测时加载的东西
和我们本地跑的**完全同一份结构代码**，不会因为训练侧某个开关默认值漂移。

全部 7 个成员都是 torchvision 原生 backbone（densenet / convnext / efficientnet），
没有自定义层，所以这里只做结构名的分派。
"""

from __future__ import annotations

import torch.nn as nn

NUM_CLASSES = 10


def log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:                      # 极简容器里 stdout 可能不是 utf-8
        enc = getattr(__import__("sys").stdout, "encoding", None) or "utf-8"
        print(msg.encode(enc, "replace").decode(enc, "replace"), flush=True)


# --------------------------------------------------------------------------
# 分类头定位
# --------------------------------------------------------------------------

def head_in_features(model: nn.Module, name: str) -> int:
    """取分类头的输入维度。只按 torchvision 的命名分派，不引额外库。"""
    if name.startswith("densenet"):
        return int(model.classifier.in_features)
    if name.startswith(("resnet", "resnext", "wide_resnet")):
        return int(model.fc.in_features)
    if name.startswith("convnext"):
        return int(model.classifier[-1].in_features)
    if name.startswith("swin"):
        return int(model.head.in_features)
    if name.startswith(("efficientnet", "regnet", "mobilenet")):
        return int(model.classifier[-1].in_features)
    if name.startswith(("vit", "maxvit")):
        return int(model.heads.head.in_features)
    raise ValueError(f"不认识的 backbone: {name}")


def replace_head(model: nn.Module, name: str, num_classes: int) -> nn.Module:
    """把 ImageNet 的 1000 类头换成 num_classes。"""
    in_f = head_in_features(model, name)
    if name.startswith("densenet"):
        model.classifier = nn.Linear(in_f, num_classes)
    elif name.startswith(("resnet", "resnext", "wide_resnet")):
        model.fc = nn.Linear(in_f, num_classes)
    elif name.startswith("convnext"):
        # Sequential(LayerNorm2d, Flatten, Linear)
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif name.startswith("swin"):
        model.head = nn.Linear(in_f, num_classes)
    elif name.startswith(("efficientnet", "regnet", "mobilenet")):
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif name.startswith(("vit", "maxvit")):
        model.heads.head = nn.Linear(in_f, num_classes)
    else:
        raise ValueError(f"不认识的 backbone: {name}")
    return model


def resize_vit_pos_embed(model: nn.Module, new_size: int) -> nn.Module:
    """把 ViT 固定尺寸的位置编码双三次插值到 new_size。

    当前 7 个成员没有 ViT，保留它是为了「换 backbone 不用改这个文件」。
    """
    import torch.nn.functional as F

    old_size = int(model.image_size)
    p = int(model.patch_size)
    if old_size == new_size:
        return model
    old_n = (old_size // p) ** 2
    new_n = (new_size // p) ** 2
    pe = model.encoder.pos_embedding                     # (1, old_n+1, D)
    if pe.shape[1] != old_n + 1:
        raise ValueError(f"pos_embedding 长度 {pe.shape[1]} 与推算的 {old_n + 1} 不符")
    cls_pe, patch_pe = pe[:, :1], pe[:, 1:]
    d = patch_pe.shape[-1]
    g = int(round(old_n ** 0.5))
    ng = new_size // p

    patch_pe = patch_pe.reshape(1, g, g, d).permute(0, 3, 1, 2)
    patch_pe = F.interpolate(patch_pe, size=(ng, ng), mode="bicubic",
                             align_corners=False)
    patch_pe = patch_pe.permute(0, 2, 3, 1).reshape(1, new_n, d)

    with __import__("torch").no_grad():
        new_pe = __import__("torch").cat([cls_pe, patch_pe], dim=1)
        model.encoder.pos_embedding = nn.Parameter(new_pe.clone())
    model.image_size = new_size
    return model


def build_model(name: str, num_classes: int = NUM_CLASSES,
                pretrained: bool = False, size: int | None = None) -> nn.Module:
    """按名字搭模型。

    pretrained=True 会去下载 ImageNet 权重 —— **推理/计费路径永远传 False**，
    权重一律来自打分好的 best.pth。默认就是 False，防止误触联网。
    """
    import torchvision.models as tvm

    if not hasattr(tvm, name):
        raise ValueError(f"torchvision 没有模型 {name}")
    weights = "DEFAULT" if pretrained else None
    model = getattr(tvm, name)(weights=weights)
    model = replace_head(model, name, num_classes)
    if size is not None and (name.startswith("vit") or name.startswith("maxvit")):
        model = resize_vit_pos_embed(model, int(size))
        log(f"    ViT 位置编码已插值：{int(size)}x{int(size)}")
    return model
