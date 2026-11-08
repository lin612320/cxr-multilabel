#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 timm 的 ConvNeXt（ImageNet-22k）权重转成 torchvision 的 state_dict。

为什么需要：`src/train.py` 的 `build_model` 走 `getattr(torchvision.models, name)`，
`init_from` 用 `load_state_dict(strict=True)`。timm 与 torchvision 的 key 命名不同，必须换名。

torchvision 的真实结构（2026-11-08 在 torchvision 0.25.0 上实测，不是猜的）：
    features.0                        stem = Conv2dNormActivation
                                      → 0.0 conv(4x4)  0.1 LayerNorm2d
    features.{2i+1}  i=0..3           stage i，内含 depths[i] 个 block
                                      每个 block：layer_scale +
                                        block.0 dwconv / block.2 LayerNorm2d /
                                        block.3 pwconv1 / block.5 pwconv2
    features.{2i+2}  i=0..2           downsample i = Sequential(LayerNorm2d, conv 2x2)
                                      → .0 norm  .1 conv
    classifier.0 LayerNorm    classifier.2 Linear

timm 的对应键：
    stem.0 / stem.1
    stages.{i}.blocks.{j}.conv_dw / .norm / .mlp.fc1 / .mlp.fc2 / .gamma
    stages.{i}.downsample.0 / .1
    head.fc（或 head.weight）+ 可能的 head.norm

取舍：**要么全对全落盘，要么一个字节都不写。**
本脚本会先做形状比对 + strict 加载，任何一处不符就打印清单后退出。
本机已用「torchvision → 伪造 timm → 反向转换」的往返测试验证映射自洽（见文件末尾 __main__ 的 --selftest）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

STAGE_KEYS = (("conv_dw", "0"), ("norm", "2"), ("mlp.fc1", "3"), ("mlp.fc2", "5"))


def load_src(path: Path) -> dict:
    """读 timm 权重，兼容 .bin / .safetensors，以及被包了 state_dict / model 一层。"""
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file as _lf
        sd = _lf(str(path))
    else:
        obj = torch.load(str(path), map_location="cpu", weights_only=False)
        if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
            obj = obj["state_dict"]
        elif isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
            obj = obj["model"]
        sd = obj
    if not isinstance(sd, dict):
        raise SystemExit(f"读到的东西不是 state_dict：{type(sd)}")
    return {k: v for k, v in sd.items() if torch.is_tensor(v)}


def classify_features(tv_model) -> tuple[dict[int, int], dict[int, int]]:
    """返回 (stage 特征下标 → stage 序号, downsample 特征下标 → 序号)。按结构分类，不按位置猜。"""
    feats = list(tv_model.features.children())
    stages: dict[int, int] = {}
    downs: dict[int, int] = {}
    for idx, mod in enumerate(feats):
        if idx == 0:
            continue                                  # stem
        first = mod[0] if hasattr(mod, "__getitem__") else None
        if first is not None and hasattr(first, "block"):
            stages[idx] = len(stages)                 # CNBlock：带 .block 子序列
        else:
            downs[idx] = len(downs)                   # downsample：首个是 LayerNorm2d
    return stages, downs


def build_mapping(tv_model, src: dict, consumed: set | None = None) -> tuple[dict, list[str]]:
    """把 timm 的 key 映射到 torchvision。映射不出来时返回空 dict。

    传入 `consumed`（一个 set）时，会把实际用到的 timm 键记进去，供调用方核对
    「源文件里有没有整类权重被漏掉」——这一条只有真文件能验出来。
    """
    out: dict[str, torch.Tensor] = {}
    notes: list[str] = []

    def take(tk: str, vk: str, value: torch.Tensor) -> None:
        out[vk] = value
        if consumed is not None:
            consumed.add(tk)

    stages, downs = classify_features(tv_model)

    # ---- stem ----
    for tk, vk in (("stem.0.weight", "features.0.0.weight"), ("stem.0.bias", "features.0.0.bias"),
                   ("stem.1.weight", "features.0.1.weight"), ("stem.1.bias", "features.0.1.bias")):
        if tk in src:
            take(tk, vk, src[tk])
        else:
            notes.append(f"缺 {tk}")

    # ---- stages / blocks ----
    for fidx, si in stages.items():
        n_blk = len(list(tv_model.features[fidx].children()))
        for b in range(n_blk):
            for tsuf, vsuf in STAGE_KEYS:
                for p in ("weight", "bias"):
                    tk, vk = f"stages.{si}.blocks.{b}.{tsuf}.{p}", f"features.{fidx}.{b}.block.{vsuf}.{p}"
                    if tk in src:
                        take(tk, vk, src[tk])
                    else:
                        notes.append(f"缺 {tk}")
            # layer scale：timm 叫 gamma，torchvision 是名为 layer_scale 的 Parameter
            tk, vk = f"stages.{si}.blocks.{b}.gamma", f"features.{fidx}.{b}.layer_scale"
            if tk in src:
                v = src[tk]
                take(tk, vk, v.reshape(-1, 1, 1) if v.dim() == 1 else v)
            else:
                notes.append(f"缺 {tk}")

    # ---- downsample ----
    # ⚠️ 2026-11-08 修：timm 的 **stage 0 没有 downsample**（首次下采样由 stem 完成），
    #    它的 downsample 只存在于 stages.1 / 2 / 3 —— 命名是「目标 stage」而不是「源 stage」。
    #    原来写 stages.{di} 整体错位一格，导致 features.2 三组全缺、features.4/6 拿到上一级的张量
    #    （作业 20261108 真转换时报 12 处不匹配）。这里 +1。
    for fidx, di in downs.items():
        for tsuf, vsuf in (("0", "0"), ("1", "1")):                  # 0=norm, 1=conv
            for p in ("weight", "bias"):
                tk, vk = f"stages.{di + 1}.downsample.{tsuf}.{p}", f"features.{fidx}.{vsuf}.{p}"
                if tk in src:
                    take(tk, vk, src[tk])
                else:
                    notes.append(f"缺 {tk}")

    # ---- head ----
    for cand in ("head.fc.weight", "head.weight"):
        if cand in src:
            take(cand, "classifier.2.weight", src[cand])
            break
    else:
        notes.append("缺 head 线性层权重")
    for cand in ("head.fc.bias", "head.bias"):
        if cand in src:
            take(cand, "classifier.2.bias", src[cand])
            break

    # classifier 前的 LayerNorm：timm 有 head.norm 就用，没有就 ones/zeros
    if "head.norm.weight" in src:
        take("head.norm.weight", "classifier.0.weight", src["head.norm.weight"])
        take("head.norm.bias", "classifier.0.bias", src["head.norm.bias"])
    else:
        ln = tv_model.classifier[0]
        out["classifier.0.weight"] = torch.ones_like(ln.weight.data)
        out["classifier.0.bias"] = torch.zeros_like(ln.bias.data)
        notes.append("classifier 前的 LayerNorm 用 ones/zeros（timm 无 head.norm；只影响 imagenet 头，微调会重训）")

    return out, notes


def convert(src_path: Path, model_name: str, out_path: Path, num_classes: int = 1000) -> int:
    import torchvision.models as tvm

    if not src_path.exists():
        print(f"[FAIL] 源权重不存在：{src_path}", file=sys.stderr)
        return 2

    print(f"[1/5] 读 {src_path}  ({src_path.stat().st_size/1e6:.1f} MB)")
    src = load_src(src_path)
    print(f"      {len(src)} 个张量；样例键：{sorted(src)[:4]}")

    print(f"[2/5] 建 torchvision {model_name}（weights=None）")
    tv_model = getattr(tvm, model_name)(weights=None, num_classes=num_classes)
    tv_sd = tv_model.state_dict()
    stages, downs = classify_features(tv_model)
    print(f"      {len(tv_sd)} 个参数；stages={len(stages)} downsample={len(downs)} "
          f"depths={[len(list(tv_model.features[i].children())) for i in sorted(stages)]}")

    print("[3/5] 映射 key")
    consumed: set = set()
    mapped, notes = build_mapping(tv_model, src, consumed=consumed)
    for n in notes:
        print(f"      ! {n}")
    if not mapped:
        print("[FAIL] 映射为空，退出，不落盘", file=sys.stderr)
        return 3

    print("[4/5] 形状比对")
    bad = []
    for k, v in tv_sd.items():
        if k not in mapped:
            bad.append(f"缺 {k} {tuple(v.shape)}")
        elif tuple(mapped[k].shape) != tuple(v.shape):
            bad.append(f"形状不符 {k}: tv={tuple(v.shape)} src={tuple(mapped[k].shape)}")
    for k in mapped:
        if k not in tv_sd:
            bad.append(f"多出 {k}")
    # 反向核对：源文件里有没有我们**没消费**的键。
    # 这一条是防止「映射自洽但漏掉一整类权重」——只有真文件能验出来，往返自检验不出来。
    unconsumed = sorted(set(src) - consumed)
    if unconsumed:
        benign = [k for k in unconsumed if k.endswith("num_batches_tracked")]
        real = [k for k in unconsumed if k not in benign]
        if real:
            print(f"[WARN] 源文件里有 {len(real)} 个键没被消费（前 10）：{real[:10]}", file=sys.stderr)
    if bad:
        print(f"[FAIL] {len(bad)} 处不匹配，退出，不落盘：", file=sys.stderr)
        for b in bad[:25]:
            print("      " + b, file=sys.stderr)
        return 4
    print(f"      {len(tv_sd)} 个参数形状全部一致")

    print("[5/5] strict 加载并落盘")
    clean = {k: v.to(tv_sd[k].dtype).contiguous() for k, v in mapped.items()}
    tv_model.load_state_dict(clean, strict=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 落盘时**去掉分类头**：训练侧的分类头永远是重新随机初始化的 10 类（还可能
    # 带体位条件头），1000 类的 classifier.2 留在文件里会让 load_state_dict 直接
    # 因 shape mismatch 报错（strict=False 也救不了）。LayerNorm（classifier.0/1）
    # timm 本来就没有，默认 ones/zeros，丢掉无损。
    head_keys = sorted(k for k in clean if k.startswith("classifier."))
    save_sd = {k: v for k, v in clean.items() if not k.startswith("classifier.")}
    # 键名用 "model"："state_dict" 也一并写，训练侧两种封装都认；裸 dict 也认。
    torch.save({"model": save_sd, "state_dict": save_sd,
                "model_name": model_name, "num_classes": num_classes,
                "dropped_head_keys": head_keys,
                "source": f"timm:{model_name}.fb_in22k_ft_in1k",
                "converted_by": "scripts/convert_in22k_convnext.py"}, out_path)
    print(f"      去掉分类头 {len(head_keys)} 个键：{head_keys}")
    print(f"[OK] {out_path}  ({out_path.stat().st_size/1e6:.1f} MB)")
    return 0


def selftest() -> int:
    """往返测试：torchvision → 伪造 timm 键 → 用本脚本映射回 torchvision，必须逐位相同。

    这一步不需要网络、不需要 timm，本机就能证明**实现**自洽。

    ⚠️ 但它证明不了**约定**（比如 timm 的 downsample 到底按源 stage 还是目标 stage 编号）——
    因为伪造键和转换用的是同一个约定，属循环论证。这一点在 2026-11-08 吃过一次亏：
    自检全过，真文件却报 12 处不匹配（timm 的 stage 0 没有 downsample，编号是目标 stage）。
    约定只能由真文件验：convert() 里的「源文件有键没被消费」检查就是为此加的。
    """
    import torchvision.models as tvm
    for name in ("convnext_tiny", "convnext_small", "convnext_base"):
        m = getattr(tvm, name)(weights=None)
        tv_sd = m.state_dict()
        stages, downs = classify_features(m)

        fake: dict[str, torch.Tensor] = {
            "stem.0.weight": tv_sd["features.0.0.weight"], "stem.0.bias": tv_sd["features.0.0.bias"],
            "stem.1.weight": tv_sd["features.0.1.weight"], "stem.1.bias": tv_sd["features.0.1.bias"],
        }
        for fidx, si in stages.items():
            for b in range(len(list(m.features[fidx].children()))):
                for tsuf, vsuf in STAGE_KEYS:
                    for p in ("weight", "bias"):
                        fake[f"stages.{si}.blocks.{b}.{tsuf}.{p}"] = \
                            tv_sd[f"features.{fidx}.{b}.block.{vsuf}.{p}"]
                fake[f"stages.{si}.blocks.{b}.gamma"] = tv_sd[f"features.{fidx}.{b}.layer_scale"].reshape(-1)
        for fidx, di in downs.items():
            for tsuf, vsuf in (("0", "0"), ("1", "1")):
                for p in ("weight", "bias"):
                    fake[f"stages.{di + 1}.downsample.{tsuf}.{p}"] = tv_sd[f"features.{fidx}.{vsuf}.{p}"]
        fake["head.fc.weight"] = tv_sd["classifier.2.weight"]
        fake["head.fc.bias"] = tv_sd["classifier.2.bias"]
        fake["head.norm.weight"] = tv_sd["classifier.0.weight"]
        fake["head.norm.bias"] = tv_sd["classifier.0.bias"]

        mapped, notes = build_mapping(m, fake)
        hard = [n for n in notes if not n.startswith("classifier 前的 LayerNorm")]
        if hard:
            print(f"[FAIL] {name}: 映射有缺口 {hard[:3]}")
            return 5
        diff = [k for k in tv_sd if k not in mapped or mapped[k].shape != tv_sd[k].shape
                or not torch.equal(mapped[k].reshape(-1), tv_sd[k].reshape(-1))]
        if diff:
            print(f"[FAIL] {name}: {len(diff)} 个键往返不一致，样例 {diff[:5]}")
            return 6
        m.load_state_dict({k: v.to(tv_sd[k].dtype) for k, v in mapped.items()}, strict=True)
        print(f"[OK] {name}: {len(tv_sd)} 个参数往返逐位一致，strict 加载通过")
    print("\n[ALL OK] 映射自洽。剩下的唯一未知是「真实 timm .bin 的键名是否如预期」，"
          "真跑时脚本会打印缺口清单。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--model", choices=["convnext_tiny", "convnext_small", "convnext_base", "convnext_large"])
    ap.add_argument("--out")
    ap.add_argument("--num-classes", type=int, default=1000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not (a.src and a.model and a.out):
        ap.error("需要 --src / --model / --out，或用 --selftest")
    return convert(Path(a.src), a.model, Path(a.out), a.num_classes)


if __name__ == "__main__":
    sys.exit(main())
