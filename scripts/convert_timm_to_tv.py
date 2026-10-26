#!/usr/bin/env python3
"""scripts/convert_timm_to_tv.py — 把 timm 的 ImageNet-22k 权重转成 torchvision 格式。

为什么值得做
------------
我们五条轴全试完了（换成员 +0.0003、并入 valid +0.0002、多尺度 TTA −0.0013、
convnext_large −0.0018/−0.0048），valid 卡在 0.8224。这些轴改的都是训练配方，
预训练权重一直是 torchvision 的 ImageNet-1k（1000 类、128 万张）。

ImageNet-22k 有 21,841 类、约 1400 万张，是 1k 的十倍。社区里「22k 预训练 →
1k 微调」的权重（timm 的 `*.fb_in22k_ft_in1k`）在迁移任务上普遍强一档，而且
**合规**：主数据集是 ImageNet-22k（通用自然图像，非医学），Apache-2.0，
公开可下、非 gated，第 1 条完全放行。

为什么不硬编码键名映射
--------------------
timm 与 torchvision 的 ConvNeXt 结构语义相同但**层级索引不同**：
  · timm  `stages.0.downsample.0` 是 LayerNorm、`1` 是 Conv2d
  · tv    `features.1.0.1` 是 LayerNorm、`3` 是 Conv2d（中间隔着两个 Permute）
  · timm  `norm` ↔ tv `classifier.0`；timm `gamma` ↔ tv `layer_scale`
硬写映射表要维护 180+ 条，改一次 timm 版本就崩。所以这里按
**参数注册顺序**逐对匹配，并用形状做硬断言 —— 顺序错了形状必然对不上，
会当场拒绝，不会静默产出半对半错的权重。

产出格式
--------
`{"model": state_dict, "timm_name": ..., "source": ...}`，与 `src/train.py`
的 `init_from` 兼容（它用 `strict=False` 加载，classifier 会 missing，
那就是我们想要的：骨干来自 22k，分类头随机初始化后微调）。

用法
----
    python scripts/convert_timm_to_tv.py \
        --timm-name convnext_base.fb_in22k_ft_in1k \
        --model convnext_base \
        --out weights/convnext_base_in22k_ft1k.pth

    # 离线：自己下好 pytorch_model.bin 再喂进来
    python scripts/convert_timm_to_tv.py --timm-name ... --model ... \
        --local-weights /tmp/pytorch_model.bin --out ...
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import traceback
import urllib.request
from pathlib import Path

import torch

# 国内直连 huggingface.co 基本会超时（本地实测），所以默认走镜像并自动回退。
# 顺序：环境变量 HF_ENDPOINT（如果设了）→ hf-mirror → 官方。
# 三个都不通时不要硬扛，报错并提示用 --local-weights（自己下好再喂进来）。
def _endpoints() -> list[str]:
    out: list[str] = []
    env = os.environ.get("HF_ENDPOINT", "").strip()
    if env:
        out.append(env.rstrip("/"))
    out.extend(["https://hf-mirror.com", "https://huggingface.co"])
    seen, uniq = set(), []
    for e in out:
        if e not in seen:
            seen.add(e)
            uniq.append(e)
    return uniq


HF_PATH = "/timm/{name}/resolve/main/pytorch_model.bin"

# 只映射「骨干」。头一定不映射：22k 版是 1000 类（1k 微调后），我们是 10 类。
HEAD_PREFIXES_TV = ("classifier.2",)          # torchvision 的最终 Linear
HEAD_PREFIXES_TM = ("head.fc",)               # timm 的最终 Linear


def log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(msg.encode(enc, "replace").decode(enc, "replace"), flush=True)


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download(name: str, dst: Path) -> Path:
    """依次尝试各个 endpoint，第一个成功的就落地；全失败时抛错。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    errs: list[str] = []
    for base in _endpoints():
        url = base + HF_PATH.format(name=name)
        log(f"  尝试 {url}")
        tmp = dst.with_suffix(dst.suffix + ".part")
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as fh:
                total = int(r.headers.get("Content-Length") or 0)
                got, last = 0, -1
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    got += len(chunk)
                    pct = int(got * 100 / total) if total else 0
                    if pct != last and pct % 20 == 0:
                        log(f"    {pct}%  ({got/2**20:.0f} MB / {total/2**20:.0f} MB)")
                        last = pct
            if got < 1_000_000:
                raise RuntimeError(f"只下到 {got} 字节，不像权重文件（可能打到了错误页）")
            tmp.replace(dst)
            log(f"  ✅ 从 {base} 下成功：{dst}  {dst.stat().st_size:,} 字节")
            return dst
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            msg = f"{base}: {type(exc).__name__}: {exc}"
            errs.append(msg)
            log(f"  ✗ {msg}")
    raise RuntimeError(
        "所有 endpoint 都失败：\n    " + "\n    ".join(errs)
        + "\n  备选：①在能联网的机器上下好 pytorch_model.bin 后 cp 过来，"
          "用 --local-weights 指定；②pip install timm 后 "
          "HF_ENDPOINT=https://hf-mirror.com python -c \"import timm; timm.create_model('"
        + name + "', pretrained=True)\"，权重会落到 ~/.cache/huggingface，再用 --local-weights 指过去")


def flatten_state_dict(obj) -> dict[str, torch.Tensor]:
    """兼容几种常见封装：裸 state_dict / {"state_dict":...} / {"model":...}。"""
    if not isinstance(obj, dict):
        raise TypeError(f"权重文件不是 dict，而是 {type(obj)}")
    for key in ("state_dict", "model", "module"):
        if key in obj and isinstance(obj[key], dict):
            log(f"  权重文件是封装格式，取其中的 '{key}'")
            obj = obj[key]
            break
    out = {}
    for k, v in obj.items():
        kk = k[len("module."):] if k.startswith("module.") else k
        if torch.is_tensor(v) and (v.is_floating_point() or v.dtype.is_complex):
            out[kk] = v
    return out


def convert(tm_sd: dict[str, torch.Tensor], model_name: str,
            num_classes: int) -> tuple[dict[str, torch.Tensor], list[str]]:
    """按注册顺序把 timm 的骨干参数搬到 torchvision 的骨架上。"""
    import torchvision.models as tvm

    if not hasattr(tvm, model_name):
        raise ValueError(f"torchvision 没有 {model_name}")
    tv = getattr(tvm, model_name)(weights=None)
    # 把头改成 num_classes，这样 classifier.2 的形状是对的、但我们不映射它
    if hasattr(tv, "classifier") and isinstance(tv.classifier, torch.nn.Sequential):
        in_f = tv.classifier[-1].in_features
        tv.classifier[-1] = torch.nn.Linear(in_f, num_classes)

    tv_pairs = [(n, p) for n, p in tv.named_parameters()
                if not any(n.startswith(pfx) for pfx in HEAD_PREFIXES_TV)]
    tm_pairs = [(n, v) for n, v in tm_sd.items()
                if not any(n.startswith(pfx) for pfx in HEAD_PREFIXES_TM)]

    log("")
    log(f"  torchvision 骨干张量 {len(tv_pairs)} 个 / timm 骨干张量 {len(tm_pairs)} 个")
    if len(tv_pairs) != len(tm_pairs):
        raise RuntimeError(
            f"张量数量不一致（tv {len(tv_pairs)} vs timm {len(tm_pairs)}）—— "
            f"多半是 --model 与 --timm-name 的架构不是同一档，停下")

    new_sd: dict[str, torch.Tensor] = {}
    bad: list[str] = []
    reshaped: list[str] = []
    for (tvn, tvp), (tmn, tmv) in zip(tv_pairs, tm_pairs):
        if tuple(tvp.shape) == tuple(tmv.shape):
            new_sd[tvn] = tmv.detach().clone()
            continue
        # 唯一的已知特例：逐块的 layer scale。同一个标量乘子，两边存法不同 ——
        # timm 存成 (D,)，torchvision 存成 (D,1,1) 以便和 HxW 特征广播。
        # 判据只看「位置上是 layer_scale」+「元素数相等」，不要求 timm 那边叫 gamma：
        # 键名在不同 timm 版本里叫 gamma / ls / layer_scale 都见过，绑名字反而脆。
        # 位置由注册顺序唯一确定（每个 block 恰好一个），所以这样是安全的。
        if (tvn.endswith("layer_scale") and tvp.numel() == tmv.numel()):
            new_sd[tvn] = tmv.detach().reshape(tvp.shape).clone()
            reshaped.append(f"{tvn} {tuple(tmv.shape)}→{tuple(tvp.shape)}")
            continue
        bad.append(f"{tvn} {tuple(tvp.shape)}  <=  {tmn} {tuple(tmv.shape)}")
    if reshaped:
        log("")
        log(f"  reshape 特例 {len(reshaped)} 处（layer_scale ↔ gamma，同一标量乘子的两种存法）：")
        for r in reshaped[:4]:
            log("    " + r)
        if len(reshaped) > 4:
            log(f"    … 其余 {len(reshaped) - 4} 处相同形式")
    if bad:
        log("  [FAIL] 这些位置的形状对不上（顺序或架构不匹配）：")
        for b in bad[:12]:
            log("    " + b)
        raise RuntimeError(f"共 {len(bad)} 处形状不一致，拒绝产出半对半错的权重")

    # 逐层打印前 6 对，方便人眼看一眼映射是否合理
    log("")
    log("  映射抽样（前 6 对）：")
    for (tvn, tvp), (tmn, _) in list(zip(tv_pairs, tm_pairs))[:6]:
        log(f"    {tvn:44s} {str(tuple(tvp.shape)):20s} <= {tmn}")
    return new_sd, [tvn for tvn, _ in tv_pairs]


def main() -> int:
    ap = argparse.ArgumentParser(description="timm(ImageNet-22k) → torchvision 权重转换")
    ap.add_argument("--timm-name", required=True,
                    help="如 convnext_base.fb_in22k_ft_in1k")
    ap.add_argument("--model", required=True, help="如 convnext_base（torchvision 名）")
    ap.add_argument("--num-classes", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--local-weights", default=None,
                    help="离线场景：自己下好的 pytorch_model.bin 路径，给了就不联网")
    ap.add_argument("--keep-raw", action="store_true", help="保留下载的原始权重")
    args = ap.parse_args()

    out = Path(args.out)
    if args.local_weights:
        raw = Path(args.local_weights)
        if not raw.exists():
            log(f"[FAIL] {raw} 不存在")
            return 2
        log(f"  用本地权重 {raw}")
    else:
        raw = Path("tmp/_timm_dl") / f"{args.timm_name}.pth"
        if raw.exists():
            log(f"  复用已下载的 {raw}")
        else:
            try:
                download(args.timm_name, raw)
            except Exception as exc:
                log(f"[FAIL] 下载失败: {type(exc).__name__}: {exc}")
                log("  备选：pip install timm 后用 --local-weights 指向 "
                    "~/.cache/huggingface 里的权重，或手工从 HF 下载")
                return 3

    log("")
    log(f"  原始权重 sha256 = {sha256_file(raw)}")
    obj = torch.load(raw, map_location="cpu", weights_only=False)
    tm_sd = flatten_state_dict(obj)
    log(f"  读出浮点张量 {len(tm_sd)} 个")

    if "head.fc.weight" in tm_sd:
        log(f"  timm 分类头形状 = {tuple(tm_sd['head.fc.weight'].shape)}"
            f"（不参与映射，我们要 {args.num_classes} 类的新头）")

    new_sd, tv_names = convert(tm_sd, args.model, args.num_classes)

    # 自检：加载回 torchvision 骨干，missing 只应该剩分类头
    import torchvision.models as tvm
    tv = getattr(tvm, args.model)(weights=None)
    if hasattr(tv, "classifier") and isinstance(tv.classifier, torch.nn.Sequential):
        tv.classifier[-1] = torch.nn.Linear(tv.classifier[-1].in_features,
                                            args.num_classes)
    missing, unexpected = tv.load_state_dict(new_sd, strict=False)
    log("")
    log(f"  回载自检：missing={list(missing)}  unexpected={list(unexpected) or '无'}")
    bone_missing = [m for m in missing if not m.startswith("classifier")]
    if bone_missing:
        log(f"  [FAIL] 骨干仍有未覆盖参数 {bone_missing[:5]} —— 转换不完整")
        return 4
    if len(tv_names) < 50:
        log(f"  [FAIL] 只映射了 {len(tv_names)} 个张量，明显不对")
        return 4

    payload = {"model": new_sd, "timm_name": args.timm_name,
               "source": _endpoints()[0] + HF_PATH.format(name=args.timm_name),
               "raw_sha256": sha256_file(raw),
               "n_tensors": len(new_sd),
               "note": "由 scripts/convert_timm_to_tv.py 转换；分类头未包含，"
                       "训练时随机初始化 10 类"}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    log("")
    log(f"  -> {out}  ({out.stat().st_size/2**20:.1f} MB)")
    log(f"     转换后 sha256 = {sha256_file(out)}")
    log(f"     共 {len(new_sd)} 个张量，骨干全覆盖，分类头留空")
    if not args.keep_raw:
        raw.unlink(missing_ok=True)
        log(f"     已删除原始下载 {raw}")
    log("")
    log("下一步：config 里加一行")
    log(f"    init_from: {out}")
    log("  然后照常训练。train.py 会把它写进 provenance 的 init_weights.sha256。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc()
        log(f"[INTERNAL] convert_timm_to_tv.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(5)
