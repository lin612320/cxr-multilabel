#!/usr/bin/env python3
"""src/train.py — 训练入口。

严格遵守 ops/README.md 里定义的契约：

    python src/train.py --config <yaml> --out <dir> --run-id <id> --data-split <path>

    必须产出：
        <out>/train.log      每个 epoch 至少一行 "[epoch N/M] ..."
        <out>/metrics.json   含 run_id, git_commit, config_md5, data_split_md5,
                             macro_auc, macro_f1, per_class_auc, epochs, minutes
        <out>/best.pth       最优权重
    退出码 0 = 成功

审计员（ops/scripts/audit.py）靠 "[epoch N/M]" 这行核对日志与 metrics 是否
自洽，格式不能改。

设计取舍
--------
- 灰度图在 forward 前复制成 3 通道，而不是改第一层卷积。这样 ImageNet 预训练
  权重可以原样使用，不破坏第一层的统计。
- 评测在 **study 级**做：先图级预测，再按 study_idx 聚合。提交是 study 级，
  训练和评测的粒度必须对齐，否则本地分数和线上不是一回事。
- 预处理（裁黑边、缩放）已在 make_cache.py 完成，这里只做增强与归一化。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset import CXRDataset, build_datasets  # noqa: E402

NUM_CLASSES = 10
MB_LIMIT = 500          # 官方「模型文件压缩前总大小」上限


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------

def log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "utf-8"
        print(msg.encode(enc, "replace").decode(enc, "replace"), flush=True)


def md5_file(p: str | Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                           text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else "0" * 40
    except Exception:
        return "0" * 40


# --------------------------------------------------------------------------
# 备查材料留存（2026-10-23 依赛项要求加的）
# --------------------------------------------------------------------------
# 官方要求「区域赛/省赛结束前完整留存」：
#   1) 训练代码（含依赖声明及版本信息）
#   2) 固定随机种子
#   3) 完整训练日志
#   4) **初始化声明（须具体到所使用的权重文件及其 SHA-256 值）**
#   5) **每轮 checkpoint 的时间戳及文件哈希**
#
# 并且写明「训练日志与提交结果不一致」「成绩突增缺乏合理解释」会被要求举证，
# 举证不能则取消晋级资格。所以我们把这些东西**在训练时就落到磁盘上**，
# 而不是事后补 —— 事后补的东西经不起一致性审计。

def sha256_file(p: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def file_fingerprint(p: str | Path) -> dict:
    """文件指纹：sha256 + 字节数 + mtime（ISO8601，带时区）。"""
    import datetime as _dt

    path = Path(p)
    st = path.stat()
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": int(st.st_size),
        "mtime": _dt.datetime.fromtimestamp(st.st_mtime, _dt.timezone.utc)
                   .isoformat().replace("+00:00", "Z"),
    }


def env_manifest() -> dict:
    """依赖声明及版本信息（官方备查材料第 1 条）。"""
    import platform as _pf

    m = {
        "python": sys.version.split()[0],
        "platform": _pf.platform(),
        "torch": torch.__version__,
    }
    try:
        import torchvision as _tv
        m["torchvision"] = _tv.__version__
    except Exception:
        m["torchvision"] = None
    for mod in ("numpy", "pandas", "pyyaml", "scikit-learn", "PIL"):
        try:
            m[mod] = getattr(__import__(mod), "__version__", None)
        except Exception:
            m[mod] = None
    try:
        if torch.cuda.is_available():
            m["cuda_runtime"] = torch.version.cuda
            m["gpu_name"] = torch.cuda.get_device_name(0)
            m["gpu_count"] = torch.cuda.device_count()
        else:
            m["cuda_runtime"] = None
            m["gpu_name"] = None
    except Exception:
        pass
    return m


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def json_safe(obj):
    """把 NaN / Inf 换成 null。

    NaN 不是合法 JSON —— Python 的 json 默认会写出裸 `NaN`，严格解析器会报错，
    审计脚本和其他语言的消费方都可能挂掉。写盘前必须清干净。
    """
    if isinstance(obj, float):
        return None if (obj != obj or obj in (float("inf"), float("-inf"))) else obj
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


# --------------------------------------------------------------------------
# 模型
# --------------------------------------------------------------------------

def _head_in_features(model: nn.Module, name: str) -> int:
    """取分类头的输入维度。只依赖 torchvision 的结构名，不引额外库。"""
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
    if name.startswith("maxvit"):
        # torchvision 的 MaxVit 不是 ViT 结构：头是
        # classifier = Sequential(AdaptiveAvgPool2d, Flatten, LayerNorm, Linear, Tanh, Linear(bias=False))
        # 所以最终层是 classifier[-1]，不存在 heads.head（老代码把它当 ViT，一用就 AttributeError）
        return int(model.classifier[-1].in_features)
    if name.startswith("vit"):
        return int(model.heads.head.in_features)
    raise ValueError(f"不认识的 backbone: {name}")


def _strip_head(model: nn.Module, name: str) -> nn.Module:
    """把分类头换成 Identity，让 forward 直接吐**池化后的特征向量** (B, D)。

    只用于「体位条件头」这条线：我们需要在 head 之前拼上体位 one-hot。
    """
    if name.startswith("densenet"):
        model.classifier = nn.Identity()
    elif name.startswith(("resnet", "resnext", "wide_resnet")):
        model.fc = nn.Identity()
    elif name.startswith("convnext"):
        # Sequential(LayerNorm2d, Flatten, Linear) → 换成 (..., Flatten, Identity)
        model.classifier[-1] = nn.Identity()
    elif name.startswith("swin"):
        model.head = nn.Identity()
    elif name.startswith(("efficientnet", "regnet", "mobilenet")):
        model.classifier[-1] = nn.Identity()
    else:
        raise ValueError(f"体位条件头暂不支持 backbone: {name}")
    return model


class ViewFusedModel(nn.Module):
    """主干特征 ⊕ 体位 one-hot → 线性头。

    为什么需要它（老师方向 2 的核心）：现在模型**完全不知道手里的片子是 AP 还是 PA**。
    但这两者的影像本身就系统性不同——AP 是便携位、心影放大、肺野因吸气不足更糊。
    同一个「心影增大」在 AP 和 PA 上的形态差别，比很多正负例之间的差别还大。
    把体位喂进去，是消除一个**确定性混杂**，比任何正则都直接。

    test 里 59.3% 的 study 是纯 AP（本地 fold-0 只有 51.9%），而 AP 子组的宏 AUC
    只有 0.7491（含 PA 组 0.8438）。这个混杂不消除，AP 那半分永远补不上来。

    接口：forward(x, view) —— view 是 (B, view_dim) 的 float 张量。
    为了不破坏既有的 model(x) 调用，view=None 时明确报错而不是静默当成全零
    （静默降级会让"开了体位"和"没开"跑出一样的数，是最难查的一类错）。
    """

    def __init__(self, backbone: nn.Module, head: nn.Module, view_dim: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.view_dim = int(view_dim)

    def forward(self, x: torch.Tensor, view: torch.Tensor | None = None) -> torch.Tensor:
        feat = self.backbone(x)
        if feat.dim() > 2:
            feat = torch.flatten(feat, 1)
        if view is None:
            raise ValueError("ViewFusedModel 需要 view 张量；"
                             "调用方必须把体位 one-hot 传进来")
        if view.shape[-1] != self.view_dim:
            raise ValueError(f"view 维度 {view.shape[-1]} != {self.view_dim}")
        return self.head(torch.cat([feat, view.float()], dim=1))


def _replace_head(model: nn.Module, name: str, num_classes: int,
                  extra_dim: int = 0) -> nn.Module:
    """按 backbone 类型换掉分类头。只依赖 torchvision 的结构名，不引额外库。

    extra_dim > 0 时返回 ViewFusedModel（主干 + 拼体位后的线性头）；
    extra_dim == 0 时行为与历史完全一致，返回原模型对象。
    """
    in_f = _head_in_features(model, name)
    if extra_dim > 0:
        _strip_head(model, name)
        return ViewFusedModel(model, nn.Linear(in_f + int(extra_dim), num_classes),
                              int(extra_dim))
    if name.startswith("densenet"):
        model.classifier = nn.Linear(in_f, num_classes)
    elif name.startswith("resnet") or name.startswith("resnext") or name.startswith("wide_resnet"):
        model.fc = nn.Linear(in_f, num_classes)
    elif name.startswith("convnext"):
        # Sequential(LayerNorm2d, Flatten, Linear)
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif name.startswith("swin"):
        model.head = nn.Linear(in_f, num_classes)
    elif name.startswith("efficientnet") or name.startswith("regnet") or name.startswith("mobilenet"):
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif name.startswith("maxvit"):
        # 原头是 bias=False 的 Linear；新头用 bias=True，因为 10 类严重不平衡，
        # 各类先验需要偏移量（ImageNet-1k 那种均衡场景才可以省掉）
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif name.startswith("vit"):
        model.heads.head = nn.Linear(in_f, num_classes)
    else:
        raise ValueError(f"不认识的 backbone: {name}")
    return model


# init_from 加载时**允许**缺席的参数前缀：分类头本来就要重新随机初始化
# （densenet=classifier / resnet=fc / swin=maxvit 中是 head / vit=heads.head）。
_INIT_HEAD_PREFIX = ("classifier.", "fc.", "head.", "heads.", "proj.")


def init_missing_backbone_keys(missing: list[str]) -> list[str]:
    """从 load_state_dict(strict=False) 的 missing 里挑出「不该缺席」的骨干参数。

    分类头缺席属预期；`num_batches_tracked` 是 BN 的统计计数 buffer，缺席不影响
    前向结果。除此之外任何参数缺席都说明权重文件与 backbone 不匹配 —— 也就是
    「权重加载了但没生效、训练实际从零开始」，必须让调用方中止。
    """
    return [k for k in missing
            if not str(k).startswith(_INIT_HEAD_PREFIX)
            and not str(k).endswith("num_batches_tracked")]


def apply_init_from(model: nn.Module, init_from, name: str,
                    provenance: dict, llog) -> list[str]:
    """把本地权重文件的**骨干**装进 model；骨干参数有缺口就当场抛错。

    为什么必须是异常而不是一行 ⚠️（2026-11-25 的教训）：
    `load_state_dict(strict=False)` 对「键名完全不匹配」是**静默成功**的——
    返回一堆 missing、模型还是随机初始化，日志里只有一行警告，然后白跑 6 小时。
    这类错误在训练曲线上看不出来（曲线依旧会缓升），只能靠开跑前硬失败拦住。

    允许缺席的只有：分类头（本来就重新随机初始化）和 BN 的
    num_batches_tracked（统计计数 buffer，缺席不影响前向）。见
    init_missing_backbone_keys。
    """
    from pathlib import Path as _P
    init_path = _P(os.path.expandvars(str(init_from)))
    if not init_path.exists():
        raise FileNotFoundError(f"init_from 指向的权重不存在: {init_path}")
    # 官方备查材料第 4 条：初始化声明须具体到权重文件及其 SHA-256
    provenance["init_weights"] = file_fingerprint(init_path)
    llog(f"    权重文件 sha256 = {provenance['init_weights']['sha256']}")
    llog(f"    权重文件 字节数 = {provenance['init_weights']['bytes']:,}")
    _st = torch.load(init_path, map_location="cpu", weights_only=False)
    # 兼容三种封装：{"model": ...}（本仓库 checkpoint / timm 转换器输出）、
    # {"state_dict": ...}（torchvision / Lightning 习惯）、裸 state_dict。
    _sd = _st
    if isinstance(_st, dict):
        for _k in ("model", "state_dict"):
            if isinstance(_st.get(_k), dict):
                _sd = _st[_k]
                llog(f"    权重封装键 = {_k}（{len(_sd)} 个张量）")
                break
    # 体位条件头（ViewFusedModel）的骨干键带 "backbone." 前缀，而权重文件通常是
    # 裸骨干键。init_from 的语义就是「只装骨干、头一律重训」，所以两侧对齐一次是
    # 正当的，不是掩盖错误：对齐后若还缺键，下面照样硬失败。
    if isinstance(_sd, dict) and not any(str(k).startswith("backbone.") for k in _sd) \
            and any(str(k).startswith("backbone.") for k in model.state_dict()):
        _sd = {f"backbone.{k}": v for k, v in _sd.items()
               if not str(k).startswith(("head.", "proj."))}
        llog(f"    权重键自动加 backbone. 前缀（{len(_sd)} 个张量）")
    _missing, _unexpected = model.load_state_dict(_sd, strict=False)
    _src = _st.get("xrv_weights") if isinstance(_st, dict) else None
    if _src:
        llog(f"    来源：torchxrayvision / {_src}（胸片预训练）")
    _bone_missing = init_missing_backbone_keys(_missing)
    llog(f"    missing(骨干) = {_bone_missing or '无'}")
    llog(f"    missing(全部) = {list(_missing)}")
    llog(f"    unexpected    = {list(_unexpected) or '无'}")
    if _bone_missing:
        raise RuntimeError(
            f"init_from 的骨干参数有 {len(_bone_missing)} 个未加载（例："
            f"{_bone_missing[:5]}）。权重文件与 backbone={name} 不匹配，"
            f"继续训练等于从零训练，已中止。请检查转换脚本/路径；"
            f"若确实只想换分类头，把 config 里的 init_from 删掉。")
    return _bone_missing


def _head_module(model: nn.Module, name: str) -> tuple[nn.Module, int]:
    """返回分类头**模块本身**和它的输入维度。

    和 _head_in_features 的区别：那个只要维度，这个要拿到模块对象，
    才能在上面挂 forward_pre_hook 抄特征（SupCon 用）。
    """
    if isinstance(model, ViewFusedModel):
        return model.head, int(model.head.in_features)
    if name.startswith("densenet"):
        return model.classifier, int(model.classifier.in_features)
    if name.startswith(("resnet", "resnext", "wide_resnet")):
        return model.fc, int(model.fc.in_features)
    if name.startswith("convnext"):
        return model.classifier[-1], int(model.classifier[-1].in_features)
    if name.startswith("swin"):
        return model.head, int(model.head.in_features)
    if name.startswith(("efficientnet", "regnet", "mobilenet")):
        return model.classifier[-1], int(model.classifier[-1].in_features)
    if name.startswith("maxvit"):
        return model.classifier[-1], int(model.classifier[-1].in_features)
    if name.startswith("vit"):
        return model.heads.head, int(model.heads.head.in_features)
    raise ValueError(f"不认识的 backbone: {name}")


class _FeatTap:
    """在分类头跑之前抄一份输入特征 (B, D)。

    用法：head.register_forward_pre_hook(tap)，之后读 tap.feat。
    """

    def __init__(self) -> None:
        self.feat: torch.Tensor | None = None

    def __call__(self, module, args):
        self.feat = args[0] if args else None
        return None


def attach_supcon(model: nn.Module, name: str, dim: int = 128) -> tuple[_FeatTap, int]:
    """给模型加一个训练期专用的投影头 proj，并挂上特征抄写钩子。

    为什么**不**包一层 wrapper：包了会让 state_dict 的键多出 `backbone.` 前缀，
    而 make_submission.py / collect_member_probs.py 都是按老键名 strict=True 加载的，
    一改就是整批推理白跑。挂 hook 的代价为零，键名完全不变。

    返回 (tap, proj 输入维度)。proj.* 在保存权重时必须剔掉（见 _sd_for_save）。
    """
    head, in_f = _head_module(model, name)
    tap = _FeatTap()
    head.register_forward_pre_hook(tap)
    model.proj = nn.Sequential(
        nn.Linear(int(in_f), int(dim)),
        nn.ReLU(inplace=True),
        nn.Linear(int(dim), int(dim)),
    )
    return tap, int(in_f)


def supcon_loss(feat: torch.Tensor, labels: torch.Tensor, temp: float = 0.07,
                min_overlap: float = 0.0,
                hard: torch.Tensor | None = None) -> torch.Tensor | None:
    """监督对比损失（Khosla et al. 2020, SupCon），多标签版。

    正样本对的定义（老师方向 1 的落地口径）：两个样本的标签集有交集即为正对。
      min_overlap=0    → 只要共享任意 1 个标签就是正对（最宽松）
      min_overlap=0.5  → Jaccard(交/并) ≥ 0.5 才算正对（更严格，逼近「同病」）

    和 SimCLR 的区别就在这一点上：SimCLR 只有「自己的另一个增强视角」是正样本，
    SupCon 把「同类的其他样本」也算进来，负样本池因此从 1:1 变成 1:几十。

    返回 None 表示这个 batch 没有任何正对（比如整批都是罕见组合），
    调用方直接跳过这一项，不要当成 0 损失 —— 当成 0 会让权重悄悄失效。
    """
    eps = 1e-8
    f = F.normalize(feat.float(), dim=1, eps=eps)
    b = int(f.shape[0])
    if b < 2:
        return None
    sim = (f @ f.t()) / max(float(temp), 1e-6)
    # 数值稳定：先减行最大（归一化后对角就是最大），fp16 上算必须先转 fp32
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()

    y = labels.float()
    inter = y @ y.t()
    if float(min_overlap) <= 0.0:
        pos = inter > 0
    else:
        tot = y.sum(1, keepdim=True)
        union = tot + tot.t() - inter
        pos = (inter / union.clamp_min(eps)) >= float(min_overlap)

    eye = torch.eye(b, dtype=torch.bool, device=y.device)
    pos = pos & ~eye                       # 自己不算自己的正样本
    valid = pos.any(dim=1)                 # 没有正对的锚点不参与
    if not bool(valid.any()):
        return None

    logits = sim.masked_fill(eye, float("-inf"))
    lse = torch.logsumexp(logits, dim=1, keepdim=True)
    # 对角是 -inf，直接写 sim - lse 会在对角得到 -inf，再乘 0（对角不是正样本）
    # 就变成 NaN —— 整个 loss 报废。所以对角显式抹成 0。
    logp = torch.where(eye, torch.zeros_like(sim), sim - lse)
    cnt = pos.float().sum(1).clamp_min(1.0)
    per = -(logp * pos.float()).sum(1) / cnt

    if hard is None:
        return per[valid].mean()
    w = hard.float().clamp_min(0.0) * valid.float()
    if float(w.sum()) <= eps:
        return per[valid].mean()
    return (per * w).sum() / w.sum()


def _sd_for_save(model: nn.Module) -> dict:
    """存权重时剔掉 SupCon 的投影头 proj.*。

    为什么必须剔：proj 只服务训练期的对比损失，推理路径根本不碰它。
    留着会让 make_submission.py / collect_member_probs.py 里
    load_state_dict(..., strict=True) 报「Unexpected key(s)」，
    而那一步在提交前的 5 分钟自查脚本里，错一次就是一整批白跑。
    """
    return {k: v for k, v in model.state_dict().items()
            if not k.startswith("proj.")}


def _load_ckpt(model: nn.Module, sd: dict) -> None:
    """把 checkpoint 灌回模型，容忍 proj.* 缺失，但其它一个键都不许错。

    为什么不能直接 strict=True：best.pth 里被 _sd_for_save 剔掉了 proj.*，
    而内存里的模型开着 proj，strict=True 会报 Missing key。
    为什么也不能直接 strict=False：那样真丢骨干权重也会静默通过。
    所以这里只对 proj.* 开绿灯，其余 missing / 任何 unexpected 一律报错。
    """
    miss, unexp = model.load_state_dict(sd, strict=False)
    bad = [k for k in miss if not k.startswith("proj.")]
    if bad or unexp:
        raise RuntimeError(f"权重加载不匹配：missing={bad} unexpected={list(unexp)}")


def _resize_vit_pos_embed(model: nn.Module, new_size: int) -> nn.Module:
    """把 ViT 固定尺寸的位置编码插值到 new_size，使它接受非 224 的输入。

    torchvision 的 VisionTransformer 有两个限制：
      1. _process_input 里有 `torch._assert(h == self.image_size)`，直接送 320 会 AssertionError
      2. 没有 timm 那样的 interpolate_pos_encoding，只把 image_size 改成 320 会因为
         pos_embedding 是 197（196 patch + 1 class token）而输入产生 401 个 token 而报形状错误

    这里按 timm 的标准做法，把 patch 部分双三次插值到新网格，class token 保持原样，
    然后把结果写回 encoder.pos_embedding 并把 image_size 一起改成 new_size。
    这样后续 forward 走原生实现，不需要重写前向。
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

    with torch.no_grad():
        new_pe = torch.cat([cls_pe, patch_pe], dim=1)
        model.encoder.pos_embedding = nn.Parameter(new_pe.clone())
    model.image_size = new_size
    return model


def build_model(name: str, num_classes: int, pretrained: bool,
                size: int | None = None, extra_dim: int = 0) -> nn.Module:
    """构造模型。extra_dim > 0 ⇒ 体位条件头（ViewFusedModel）。"""
    import torchvision.models as tvm

    if not hasattr(tvm, name):
        raise ValueError(f"torchvision 没有模型 {name}")
    weights = "DEFAULT" if pretrained else None
    model = getattr(tvm, name)(weights=weights)
    model = _replace_head(model, name, num_classes, extra_dim)
    # 只有 ViT 的位置编码是**绝对**且固定尺寸的（197 个 token 绑死 224），
    # 必须插值到实际输入分辨率。
    # MaxViT 用的是**相对**位置偏置（按网格偏移索引），任意尺寸自适应，
    # 而且它没有 image_size 属性 —— 之前把它和 ViT 归在一条分支里，
    # 一用 maxvit 就 AttributeError。
    if size is not None and name.startswith("vit"):
        model = _resize_vit_pos_embed(model, int(size))
        log(f"    ViT 位置编码已插值：{int(size)}x{int(size)} → "
            f"{((int(size) // int(model.patch_size)) ** 2) + 1} tokens")
    return model


def _swa_accumulate(acc: dict | None, n: int, model: nn.Module):
    """把当前权重按 float32 累加到 CPU，返回 (acc, n+1)。

    SWA（Stochastic Weight Averaging）的廉价版本：末 N 个 epoch 的权重逐元素平均。
    只累加浮点张量 —— num_batches_tracked 是 int64，直接相加会把 dtype 弄坏。
    累加放 CPU，避免在 GPU 上多占一份 106MB 以上的显存。
    """
    sd = model.state_dict()
    with torch.no_grad():
        if acc is None:
            acc = {k: v.detach().float().cpu().clone()
                   for k, v in sd.items() if v.is_floating_point()}
        else:
            for k, v in sd.items():
                if k in acc:
                    acc[k] += v.detach().float().cpu()
    return acc, n + 1


def _swa_average(acc: dict | None, n: int, model: nn.Module) -> nn.Module:
    """把累积平均原地写回模型。非浮点 buffer（如 num_batches_tracked）保持原值。"""
    if acc is None or n <= 0:
        return model
    new = {}
    for k, v in model.state_dict().items():
        if k in acc and v.is_floating_point():
            new[k] = (acc[k] / n).to(dtype=v.dtype, device=v.device)
        else:
            new[k] = v
    model.load_state_dict(new)
    return model


class EMA:
    """权重指数滑动平均（EMA）。

    为什么加它（2026-10-23，批次 F）：

    1. **对症曲线形状。** 我们的训练曲线在 epoch 4~7 见顶后单调下滑（0.79→0.75），
       同配方拉到 25 轮也不回升。这是"权重在训练末期持续往错误方向漂"的形态，
       而 EMA 正是这个症状的标准解：它把最后几百步的高频抖动平均掉。
    2. **顺带消灭一个噪声源。** 现在 best.pth 是「每个 epoch 在 859 条验证集上
       做 argmax」，而该集合的测量噪声约 ±0.007（类 1 只有 24 个正例）。
       在噪声里取 argmax 会带 +0.005~0.015 的乐观偏差。EMA 权重是"末段平均"，
       不依赖挑哪一个 epoch——虽然我们仍然会拿它跟 best 比一次。

    实现要点：
    - **只平均浮点张量**。`num_batches_tracked` 是 int64，混进去会把 dtype 弄坏。
    - 非浮点 buffer（BN 的 running_mean/var 是浮点，会一起平均；这没问题）
      在回写时保持模型当前值。
    - 存在 CPU 上，不额外占显存。
    - 每个**有效的** optimizer step 更新一次（不是每个 epoch），
      所以 decay=0.999 的记忆尺度约 1000 步 ≈ 1.3 个 epoch（758 步/epoch）。
    - 前 `warmup_steps` 不做 debias 折算，直接用衰减平均：
      `shadow = d*shadow + (1-d)*p`。初期 shadow 偏向初始权重，
      但 1000 步后就无关了，而我们有 7580 步。
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"ema_decay 必须 ∈(0,1)，收到 {decay}")
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().cpu().clone()
            for k, v in model.state_dict().items() if v.is_floating_point()}
        self.n_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float().cpu(), alpha=1.0 - d)
        self.n_updates += 1

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> nn.Module:
        """把平均权重原地写回模型。非浮点 buffer 保持模型当前值。"""
        new = {}
        for k, v in model.state_dict().items():
            if k in self.shadow and v.is_floating_point():
                new[k] = self.shadow[k].to(dtype=v.dtype, device=v.device)
            else:
                new[k] = v
        model.load_state_dict(new)
        return model


def model_report(model: nn.Module) -> tuple[int, float]:
    n = sum(p.numel() for p in model.parameters())
    mb = n * 4 / 2**20      # fp32
    return n, mb


def load_teachers(paths: list[str], device: torch.device,
                  input_size: int) -> tuple[list[nn.Module], list[str]]:
    """加载一组 teacher 用于蒸馏。全部冻结、eval 模式。

    关键前提：500MB 限制的是**提交的模型**，不是训练时用的模型。
    所以 teacher 可以是多个模型的集成（哪怕合计超过 500MB），
    student 只需要满足体积约束即可。

    返回 (teacher 列表, 每个的简述)。任何一个加载失败都直接抛错 ——
    蒸馏时静默少一个 teacher 会让 experiment 结论变得无法解释。
    """
    teachers, notes = [], []
    for p in paths:
        p = os.path.expandvars(str(p))
        if not Path(p).exists():
            raise FileNotFoundError(f"distill_from 指向的权重不存在: {p}")
        st = torch.load(p, map_location="cpu", weights_only=False)
        nm = st.get("model_name") or st.get("config", {}).get("model")
        if not nm:
            raise ValueError(f"{p} 里没有 model_name，无法重建 teacher")
        sz = int(st.get("size") or input_size)
        t = build_model(nm, NUM_CLASSES, pretrained=False).to(device)
        if sz != input_size:
            log(f"    ⚠️ teacher {Path(p).name} 的 size={sz} 与当前输入 {input_size} 不同")
        t.load_state_dict(st["model"])
        t.eval()
        for prm in t.parameters():
            prm.requires_grad_(False)
        teachers.append(t)
        notes.append(f"{nm}@{sz} e{st.get('epoch')} val={st.get('macro_auc')}")
    return teachers, notes


@torch.no_grad()
def teacher_soft_targets(teachers: list[nn.Module], x: torch.Tensor,
                         temperature: float) -> torch.Tensor:
    """一组 teacher 的平均软目标。返回 sigmoid(mean_logits / T)。

    用 logits 平均再 sigmoid，而不是 sigmoid 后平均 —— 前者等价于
    「先在 logit 空间集成，再给软标签」，与推理时概率平均略有不同，
    但对蒸馏更稳（避免多个 teacher 都极自信时软标签饱和在 0/1）。
    """
    acc = None
    for t in teachers:
        lg = t(x)
        acc = lg if acc is None else acc + lg
    return torch.sigmoid(acc / len(teachers) / temperature)


class StudyBatchSampler(torch.utils.data.Sampler):
    """按 study 成组采样的 batch sampler，供 study-level MIL 训练用。

    普通 DataLoader 是「一个 batch = B 张图」，图级监督。
    但标签本身是 study 级的：一个 study 可能有 1~2 张不同体位的片子，
    把 study 标签复制给每张图，等于强迫模型从证据弱的视图也学正标签。

    MIL 改成「一个 batch = S 个 study 的全部图」，这样训练时就能先按 study
    聚合 logits、再算 study 级损失 —— 训练目标和评价口径一致。

    每个 batch 的图数不固定（S 个 study × 1~2 图），这是预期的。
    """

    def __init__(self, study_idx: np.ndarray, studies_per_batch: int = 16,
                 shuffle: bool = True, seed: int = 0) -> None:
        self.studies_per_batch = max(1, int(studies_per_batch))
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        buckets: dict[int, list[int]] = {}
        for i, s in enumerate(np.asarray(study_idx)):
            buckets.setdefault(int(s), []).append(i)
        self.study_keys = sorted(buckets)
        self.buckets = [buckets[k] for k in self.study_keys]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        order = np.arange(len(self.buckets))
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch)
            rng.shuffle(order)
        S = self.studies_per_batch
        for start in range(0, len(order), S):
            idx: list[int] = []
            for j in order[start:start + S]:
                idx.extend(self.buckets[j])
            if idx:
                yield idx

    def __len__(self) -> int:
        return int(np.ceil(len(self.buckets) / self.studies_per_batch))


def study_level_aggregate(logits: torch.Tensor, sidx: torch.Tensor,
                          agg: str = "mean"
                          ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把 batch 内的图片级 logits 按 study 聚合成 study 级。

    返回 (study_logits, uniq_study_ids, inv)。
      uniq_study_ids[k] 是第 k 行对应的全局 study 序号
      inv[i] 是第 i 张图属于第几个 study（batch 内局部序号）

    用 scatter_reduce 做聚合；"mean" 时先求和再除以计数。
    注意：对 logits 直接聚合（而不是先 sigmoid 再聚合再取 logit），
    这样保持可微且与 criterion 的 logits 输入一致；
    sigmoid 单调，max 聚合下与「概率取 max」等价。
    """
    uniq, inv = torch.unique(sidx, return_inverse=True)
    n_st, n_cls = len(uniq), logits.shape[1]
    idx = inv[:, None].expand(-1, n_cls)
    if agg == "max":
        out = torch.full((n_st, n_cls), -1e9, dtype=logits.dtype, device=logits.device)
        out = out.scatter_reduce(0, idx, logits, reduce="amax", include_self=True)
    elif agg == "mean":
        summ = torch.zeros((n_st, n_cls), dtype=logits.dtype, device=logits.device)
        summ = summ.scatter_reduce(0, idx, logits, reduce="sum", include_self=True)
        cnt = torch.zeros(n_st, dtype=logits.dtype, device=logits.device)
        cnt = cnt.scatter_reduce(0, inv, torch.ones_like(inv, dtype=logits.dtype),
                                 reduce="sum", include_self=True)
        out = summ / cnt[:, None].clamp(min=1)
    else:
        raise ValueError(f"未知 mil_agg: {agg}")
    return out, uniq, inv


# --------------------------------------------------------------------------
# 损失
# --------------------------------------------------------------------------

class AsymmetricLoss(nn.Module):
    """ASL（Ben-Baruch et al.）——多标签长尾常用的重加权损失。

    注意：本项目实测长尾比仅 10.7:1，并不极端。ASL 是加分项而非必需，
    默认仍是 BCE；是否值得用要由对照实验回答。
    """

    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 0.0,
                 clip: float = 0.05, eps: float = 1e-8) -> None:
        super().__init__()
        self.gamma_neg, self.gamma_pos = gamma_neg, gamma_pos
        self.clip, self.eps = clip, eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x_sig = torch.sigmoid(logits)
        x_pos = x_sig
        x_neg = 1 - x_sig
        if self.clip > 0:
            x_neg = (x_neg + self.clip).clamp(max=1.0)     # 非对称概率移位
        los_pos = targets * torch.log(x_pos.clamp(min=self.eps))
        los_neg = (1 - targets) * torch.log(x_neg.clamp(min=self.eps))
        with torch.no_grad():
            w_pos = torch.pow(1 - x_pos, self.gamma_pos)
            w_neg = torch.pow(x_pos, self.gamma_neg)
        loss = los_pos * w_pos + los_neg * w_neg
        return -loss.sum(dim=1).mean()


class MultiLabelLoss(nn.Module):
    """可配置的多标签损失，支持 LDAM margin 与 DRW 类权重。

    灵感来自两篇 CXR-LT 竞赛前排方案：
      · LDAM（Cao et al., NeurIPS 2019）：给少数类更大的决策边界
        margin_j = C / n_j^(1/4)，只作用在正样本 logit 上（logit - m_j * y）
      · DRW（Deferred Re-Weighting）：前若干 epoch 用均匀权重先学表示，
        之后才切到类平衡权重纠偏

    pos_weight 与 LDAM 的 margins 相互独立：
      · pos_weight 治「正负样本不平衡」（每类正例远少于负例）
      · margins     治「类间不平衡」（稀有类的正例数远少于常见类）

    实现注意：BCE 对每个元素独立，所以先 reduction="none" 再逐类加权，与
    一次性算完全等价；margins 用 `margins * target` 保证只惩罚正样本。
    """

    def __init__(self, margins: torch.Tensor | None = None,
                 pos_weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.use_margin = margins is not None
        self.register_buffer(
            "margins",
            torch.zeros(NUM_CLASSES) if margins is None else margins.float())
        self.register_buffer(
            "pos_weight",
            torch.ones(NUM_CLASSES) if pos_weight is None else pos_weight.float())
        self.register_buffer("cls_w", torch.ones(NUM_CLASSES))
        self._reweighted = False

    def set_class_weights(self, w: torch.Tensor) -> None:
        with torch.no_grad():
            self.cls_w.copy_(w.to(self.cls_w.device).float())
        self._reweighted = True

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.use_margin:
            logits = logits - self.margins * target
        loss = F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=self.pos_weight, reduction="none")
        if self._reweighted:
            loss = loss * self.cls_w
        return loss.mean()


def compute_ldam_margins(ds: CXRDataset, max_m: float = 0.5) -> torch.Tensor:
    """LDAM 的每类 margin：1 / n^(1/4)，按最大类归一化到 max_m。

    正例越少的类 margin 越大，要求模型给它留更宽的决策边界。
    """
    counts = np.maximum(ds.labels.sum(axis=0).astype(np.float64), 1.0)
    m = 1.0 / np.power(counts, 0.25)
    m = m * (float(max_m) / m.max())
    return torch.tensor(m, dtype=torch.float32)


def compute_drw_weights(ds: CXRDataset) -> torch.Tensor:
    """DRW 的类平衡权重：与每类正例数成反比，归一化到均值 1。

    归一化到均值 1 是为了让总 loss 量级不随加权变化，学习率不用重调。
    """
    counts = np.maximum(ds.labels.sum(axis=0).astype(np.float64), 1.0)
    w = 1.0 / counts
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def mix_batch(x: torch.Tensor, y: torch.Tensor, mixup_alpha: float = 0.0,
              cutmix_alpha: float = 0.0, p: float = 0.5
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """对一批 (x, y) 做 MixUp 或 CutMix。

    返回 (x_mixed, y_a, y_b, lam)；lam=1.0 表示未混合（此时 y_b 是占位）。
    两个 alpha 都为 0、批内样本 < 2、或抛硬币未命中时原样返回。

    多标签语义：软目标为 lam*y_a + (1-lam)*y_b。因为 BCE 对标签是线性的，
    调用方按 lam 加权两个 BCE 与对软目标算一次 BCE 等价。

    注意：x 是 (B, 3, S, S)，通道维已在 batch 内复制过，这里只动空间/混值。
    """
    if (mixup_alpha <= 0 and cutmix_alpha <= 0) or y.shape[0] < 2:
        return x, y, y, 1.0
    if p < 1.0 and float(np.random.rand()) > p:
        return x, y, y, 1.0

    # 两个都开时各 50% 概率；只开一个就用那个
    use_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or np.random.rand() >= 0.5)
    alpha = cutmix_alpha if use_cutmix else mixup_alpha
    lam = float(np.random.beta(alpha, alpha))

    perm = torch.randperm(x.shape[0], device=x.device)
    y_a, y_b = y, y[perm]
    x2 = x[perm]

    if use_cutmix:
        h, w = int(x.shape[-2]), int(x.shape[-1])
        cut_ratio = float(np.sqrt(max(1.0 - lam, 0.0)))
        ch, cw = int(round(h * cut_ratio)), int(round(w * cut_ratio))
        ch = min(max(ch, 1), h)
        cw = min(max(cw, 1), w)
        cy = int(np.random.randint(0, h - ch + 1))
        cx = int(np.random.randint(0, w - cw + 1))
        x_new = x.clone()
        x_new[..., cy:cy + ch, cx:cx + cw] = x2[..., cy:cy + ch, cx:cx + cw]
        # lam 按真实粘贴面积修正（取整会让它偏离 beta 采样值）
        lam = 1.0 - (ch * cw) / float(h * w)
        return x_new, y_a, y_b, lam

    lam_t = torch.tensor(lam, dtype=x.dtype, device=x.device)
    return lam_t * x + (1.0 - lam_t) * x2, y_a, y_b, lam


def compute_pos_weight(ds: CXRDataset) -> torch.Tensor:
    """按训练集的正负比给出每类的 pos_weight。"""
    pos = torch.from_numpy(ds.labels.sum(axis=0)).double()
    neg = len(ds) - pos
    w = (neg / pos.clamp(min=1.0)).float()
    return w.clamp(max=20.0)


# --------------------------------------------------------------------------
# 评测
# --------------------------------------------------------------------------

def compute_view_resample_weights(ds: "CXRDataset", data_dir: Path,
                                  floor: float = 0.25,
                                  return_cells: bool = False):
    """按 test 的「体位 × 图数」组成，给训练样本算重采样权重。

    动机：test 里只AP/单图占 51.8%，fold-0 只有 46.0%；而同一份权重在
    只AP/单图上 0.7430、含PA/多图上 0.8439（差 10 分）。让训练分布贴近
    test 分布，是 5.87 分折扣里已被量化出的 43% 的直接对策。

    w_cell = test_share / train_share，并对过低权重设下限 floor，
    避免把某个 cell 完全采不到、丢失信息。

    return_cells=True 时额外返回每个样本所属的 cell 名（仅用于打印日志）。
    """
    import pandas as pd
    from collections import Counter

    from src.calibrate import study_view_groups

    csv_dir = Path(data_dir) / "cxr_first"
    g_train = study_view_groups(csv_dir / "train.csv")
    g_test = study_view_groups(csv_dir / "test.csv")

    n_study = len(ds.study_list)
    cnt = np.bincount(ds.study_idx, minlength=n_study)

    def _cell(view: str, n_img: int) -> str:
        return f"{view}/{'单图' if n_img == 1 else '多图'}"

    cells_by_study = [_cell(g_train.get(str(s), "未知"), cnt[i])
                      for i, s in enumerate(ds.study_list)]

    d_test = pd.read_csv(csv_dir / "test.csv", dtype=str)
    test_cnt = d_test.groupby("Study_id").size().to_dict()
    cells_test = [_cell(g_test[s], test_cnt[s]) for s in g_test]

    tr_share = Counter(cells_by_study)
    te_share = Counter(cells_test)
    n_tr, n_te = sum(tr_share.values()), max(sum(te_share.values()), 1)

    w_cell: dict[str, float] = {}
    for c, n_c in tr_share.items():
        s_tr = n_c / n_tr
        s_te = te_share.get(c, 0) / n_te
        w_cell[c] = max(s_te / s_tr, floor) if s_tr > 0 else floor

    cells_of_sample = [cells_by_study[si] for si in ds.study_idx]
    w = np.array([w_cell[c] for c in cells_of_sample], dtype=np.float64)
    if not np.isfinite(w).all() or w.sum() <= 0:
        w = np.ones(len(ds), dtype=np.float64)
    if return_cells:
        return w, cells_of_sample
    return w


class GroupedStudyBatchSampler(torch.utils.data.Sampler[list[int]]):
    """按 study 分组的 batch 采样器：**同一个 study 的所有图一定落在同一个 batch 里**。

    注意命名：与 MIL 那条线已有的 `StudyBatchSampler`（按 studies_per_batch 组织）
    是**两个东西**，不要混。这个类只负责"同 study 的图同批出现"，
    供 `view_consistency > 0` 时使用。

    为什么需要它（老师方向 2）：
      "同一次会诊不同角度的胸片，标签应该是一样的" —— 要做这个约束，
      就必须让同 study 的多张图同时出现在一个 batch 里，否则永远配不成对。
      默认随机打乱后，一个 batch 32 张图里同 study 两张同时出现的概率很低，
      同标签约束等于没加。

    做法：把 study 打乱，然后按 study 依次把它的图填进当前 batch，
    攒够 batch_size 就吐出去。最后一个 batch 允许小一点。

    副作用（要说清楚）：batch 的图数不再严格等于 batch_size。
    实测 train 里 1 图 study 占 46%，所以平均 batch 仍会接近 batch_size，
    但会有抖动。这一点在只看差值的配对 A/B 里不影响结论。
    """

    def __init__(self, study_idx, batch_size: int,
                 shuffle: bool = True, seed: int = 0) -> None:
        self.by_study: dict[int, list[int]] = {}
        for pos, s in enumerate(study_idx):
            self.by_study.setdefault(int(s), []).append(pos)
        self.studies = sorted(self.by_study)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        n_img = sum(len(v) for v in self.by_study.values())
        return max(1, (n_img + self.batch_size - 1) // self.batch_size)

    def __iter__(self):
        order = list(self.studies)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch)
            rng.shuffle(order)
        batch: list[int] = []
        for s in order:
            idxs = self.by_study[s]
            if len(idxs) > self.batch_size:      # 单个 study 超批（实际最多 7 张）
                if batch:
                    yield batch
                    batch = []
                yield list(idxs)
                continue
            if len(batch) + len(idxs) > self.batch_size:
                yield batch
                batch = []
            batch.extend(idxs)
        if batch:
            yield batch

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             study_labels: np.ndarray, agg: str = "max") -> dict:
    model.eval()
    probs_chunks: list[np.ndarray] = []
    sidx_chunks: list[np.ndarray] = []
    view_dim = int(getattr(model, "view_dim", 0) or 0)

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            if view_dim > 0:
                v = torch.nn.functional.one_hot(
                    batch["view"].to(device), view_dim).float()
                logits = model(x, view=v)
            else:
                logits = model(x)
        probs_chunks.append(torch.sigmoid(logits).float().cpu().numpy())
        sidx_chunks.append(batch["study_idx"].numpy())

    probs = np.concatenate(probs_chunks)
    sidx = np.concatenate(sidx_chunks)
    n_study = int(sidx.max()) + 1

    if agg == "mean":
        acc = np.zeros((n_study, NUM_CLASSES), dtype=np.float64)
        cnt = np.zeros(n_study, dtype=np.float64)
        np.add.at(acc, sidx, probs)
        np.add.at(cnt, sidx, 1.0)
        study_probs = (acc / np.maximum(cnt, 1)[:, None]).astype(np.float32)
    else:                                     # max
        study_probs = np.zeros((n_study, NUM_CLASSES), dtype=np.float32)
        np.maximum.at(study_probs, sidx, probs.astype(np.float32))

    per_class: dict[str, float] = {}
    for c in range(NUM_CLASSES):
        y = study_labels[:, c]
        if y.sum() == 0 or y.sum() == len(y):
            per_class[str(c + 1)] = float("nan")
            continue
        per_class[str(c + 1)] = float(roc_auc_score(y, study_probs[:, c]))

    vals = [v for v in per_class.values() if not np.isnan(v)]
    macro_auc = float(np.mean(vals)) if vals else float("nan")

    pred = (study_probs >= 0.5).astype(np.int32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        macro_f1 = float(f1_score(study_labels, pred, average="macro", zero_division=0))

    return {"macro_auc": macro_auc, "macro_f1": macro_f1, "per_class_auc": per_class,
            "n_study": n_study,
            # 原始图级概率与 study 索引一并交还：调用方可以离线复算
            # max/mean/top-k 聚合、每类阈值、多模型集成，不必重跑训练。
            "img_probs": probs, "img_sidx": sidx}


def study_labels_from(ds: CXRDataset) -> np.ndarray:
    """从图级数据集提取 study 级标签（同 study 多图标签一致，已在校验中确认）。"""
    out = np.zeros((len(ds.study_list), NUM_CLASSES), dtype=np.float32)
    for k in range(len(ds)):
        out[ds.study_idx[k]] = ds.labels[k]
    return out


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="CXR 多标签训练")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--data-split", required=True)
    ap.add_argument("--data-dir", default=None, help="覆盖 config 里的 data_dir")
    ap.add_argument("--cache-dir", default=None, help="覆盖 config 里的 cache_dir")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    log_fh = open(log_path, "w", encoding="utf-8", buffering=1)

    def llog(msg: str) -> None:
        log(msg)
        log_fh.write(msg + "\n")

    t_start = time.time()
    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    data_dir = Path(os.path.expandvars(str(args.data_dir or cfg["data_dir"])))
    cache_dir = Path(os.path.expandvars(str(args.cache_dir or cfg["cache_dir"])))
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- 备查材料：环境与依赖（第 1 条）、固定种子（第 2 条）----
    provenance: dict = {
        "run_id": args.run_id,
        "git_commit": git_commit(),
        "seed": seed,
        "env": env_manifest(),
        "config": {"path": str(cfg_path), "sha256": sha256_file(cfg_path)},
        "data_split": file_fingerprint(args.data_split),
        "config_snapshot": cfg,
        "started_at": None,
        "epoch_checkpoints": [],
    }
    import datetime as _dt
    provenance["started_at"] = _dt.datetime.now(_dt.timezone.utc) \
        .isoformat().replace("+00:00", "Z")

    llog("=" * 78)
    llog(f"RUN {args.run_id}    device={device}    seed={seed}")
    llog("=" * 78)
    _env = provenance["env"]
    llog(f"  env: python={_env.get('python')} torch={_env.get('torch')} "
         f"torchvision={_env.get('torchvision')} numpy={_env.get('numpy')}")
    llog(f"       cuda={_env.get('cuda_runtime')} gpu={_env.get('gpu_name')}")
    llog(f"  config sha256 = {provenance['config']['sha256']}")
    llog(f"  split  sha256 = {provenance['data_split']['sha256']}")
    for k in sorted(cfg):
        llog(f"  cfg.{k} = {cfg[k]}")

    # ---- 数据 ----
    ds_kwargs = {"fold": int(cfg.get("fold", 0))} if not cfg.get("valid_official") else {}
    # 归一化覆盖：外部预训练模型可能要求自己的输入口径
    # （典型：torchxrayvision 期望 [-1024,1024]，即 mean=0.5 / std=1/2048）
    if cfg.get("norm_mean") is not None:
        ds_kwargs["mean_override"] = float(cfg["norm_mean"])
    if cfg.get("norm_std") is not None:
        ds_kwargs["std_override"] = float(cfg["norm_std"])
    if ds_kwargs.get("mean_override") is not None:
        llog(f"⚠️  归一化被覆盖：mean={ds_kwargs['mean_override']} "
             f"std={ds_kwargs.get('std_override')}（不覆盖则用缓存统计值）")

    # ---- 训练期增广（批次 F 新增）----
    # 不写这些键 = 历史行为（无翻转、无 RRC、无 cutout），旧配置逐位可复现。
    AUG_KEYS = ("hflip", "scale_min", "scale_max", "degrees", "translate",
                "rrc_min", "rrc_max", "cutout", "cutout_scale")
    aug = {k: float(cfg[k]) for k in AUG_KEYS if cfg.get(k) is not None}
    if aug:
        ds_kwargs["aug"] = aug
        llog("训练增广: " + "  ".join(f"{k}={v}" for k, v in aug.items()))
        # 把"哪些还是默认值"也打出来，免得看到 hflip=0.5 就以为别的也动了
        defaults = dict(scale_min=0.9, scale_max=1.1, degrees=10.0, translate=0.05,
                        rrc_min=0.0, cutout=0.0, cutout_scale=0.10)
        rest = {k: v for k, v in defaults.items() if k not in aug}
        if rest:
            llog("        其余取默认: " + "  ".join(f"{k}={v}" for k, v in rest.items()))
    ds = build_datasets(cache_dir, data_dir, args.data_split,
                        valid_official=bool(cfg.get("valid_official", False)),
                        merge_official_valid=bool(cfg.get("merge_official_valid", False)),
                        **ds_kwargs)
    tr, va = ds["train"], ds["valid"]
    if ds.get("merged_official_valid"):
        # 规则第 3 条：并入后官方 valid 不能再用于早停/选模型/调阈值。
        # 这里把「监控口径」和「并入了多少」同时打出来，避免以后拿这一折的分数
        # 去和官方 valid 0.82208 对比（分母不同，比了也没意义）。
        llog(f"  ⚠️ 官方 valid 已并入训练：+{ds['n_extra_study']} study / "
             f"+{ds['n_extra_img']} 图 —— 训练集 study {len(tr.study_list):,} / "
             f"图 {len(tr):,}")
        llog(f"  ⚠️ 监控口径 = cv5 fold{ds['fold']} 的 val_studies（train 的子集），"
             f"分数不可与官方 valid 直接比较；涨没涨只能靠线上提交")
    else:
        llog(f"  train study {len(tr.study_list):,} / 图 {len(tr):,}；"
             f"valid study {len(va.study_list):,} / 图 {len(va):,}")

    # ---- 备查材料：数据集指纹 ----
    # 全部 npy 有 3.4GB，逐字节哈希太贵；缓存的内容映射由 index.json / meta.json
    # 决定（哪一行是哪张图、什么尺寸、什么 split），所以对这两个文件做哈希即可，
    # 并在 provenance 里写明这个口径，避免审查时被误认为"哈希不全"。
    _cache_dir = Path(cache_dir)
    provenance["cache"] = {
        "dir": str(_cache_dir),
        "size": int(ds["cache"].meta.get("size", 0)),
        "n": int(ds["cache"].meta.get("n", 0)),
        "index": file_fingerprint(_cache_dir / "index.json"),
        "meta": file_fingerprint(_cache_dir / "meta.json"),
        "note": "images.npy 未逐字节哈希（3~5GB）；其内容映射由 index.json 决定",
    }
    llog(f"  cache index sha256 = {provenance['cache']['index']['sha256']}")

    if cfg.get("max_train_images"):
        n = int(cfg["max_train_images"])
        tr.indices, tr.labels = tr.indices[:n], tr.labels[:n]
        tr.study_idx = tr.study_idx[:n]
        tr.study_list = sorted({ds["cache"].study_of[i] for i in tr.indices})
        llog(f"[smoke] 训练集截断到 {n} 图")
    if cfg.get("max_val_images"):
        n = int(cfg["max_val_images"])
        va.indices, va.labels = va.indices[:n], va.labels[:n]
        va.study_idx = va.study_idx[:n]
        va.study_list = sorted({ds["cache"].study_of[i] for i in va.indices})
        llog(f"[smoke] 验证集截断到 {n} 图")

    llog(f"train {len(tr):,} 图 / {len(tr.study_list):,} study")
    llog(f"valid {len(va):,} 图 / {len(va.study_list):,} study")

    workers = int(cfg.get("workers", 8))
    bs = int(cfg.get("batch_size", 32))
    resample = str(cfg.get("resample") or "").strip()
    # pos_balanced 的强度旋钮：boost=1.0 是「按稀有度线性加权」，>1 更激进
    resample_boost = float(cfg.get("resample_boost", 1.0) or 1.0)

    # ---- 合规硬闸：test_matched 用测试集分布加权训练样本 ----
    # 官方答疑 #14：「测试集数据不允许以任何方式参与训练」。
    # compute_view_resample_weights 读 test.csv 算「体位×图数」构成，再用
    # w = test_share / train_share 改训练采样权重 —— 这就是用测试集信息改训练目标。
    # 不是灰区，是明确违规，所以默认报错。
    if resample == "test_matched" and not bool(cfg.get("allow_test_peek", False)):
        raise ValueError(
            "[合规] resample=test_matched 读 test.csv 的「体位×图数」构成来给训练样本加权，\n"
            "  官方答疑 #14 明确说「测试集数据不允许以任何方式参与训练」。\n"
            "  如果只是想补偿体位分布差异，请用 train 内部统计（如按 fold 自身的体位构成），\n"
            "  不要碰 test.csv。\n"
            "  确实要跑（仅研究对照、绝不进提交）才写 allow_test_peek: true。")
    if resample == "test_matched":
        llog("")
        llog("⚠️⚠️  resample=test_matched：用测试集分布加权训练 —— **不可用于提交**")
    # ---- study-level MIL ----
    # 普通训练：一个 batch = B 张图，图级监督
    # MIL 训练：一个 batch = S 个 study 的全部图，先按 study 聚合再算损失
    mil_on = bool(cfg.get("mil", False))
    mil_spb = int(cfg.get("mil_studies_per_batch", 16))
    mil_aux = float(cfg.get("mil_aux_weight", 0.5))
    mil_agg = str(cfg.get("mil_agg", "mean")).lower()

    # ---- 老师方向 2：同一次会诊多视角（批次 G 新增）----
    # 三个开关互相独立，但 study_equal 必须配 grouped_batch 才有意义，
    # 所以这里显式互锁，免得"开了但没生效"这种最难查的错。
    grouped_batch = bool(cfg.get("grouped_batch", False))
    study_equal = bool(cfg.get("study_equal", False))
    view_consistency = float(cfg.get("view_consistency", 0.0) or 0.0)
    view_dim = int(cfg.get("view_dim", 0) or 0)
    if study_equal and not grouped_batch:
        raise ValueError(
            "study_equal=true 必须同时设 grouped_batch=true：\n"
            "  要「每个 study 一票」，得先把同一 study 的图放进同一 batch，\n"
            "  否则只能在图级上近似加权，不是真的等权。")
    if view_consistency > 0 and not grouped_batch:
        raise ValueError(
            "view_consistency>0 必须同时设 grouped_batch=true：\n"
            "  随机打乱时同一 study 的两张图几乎不会同批出现，约束等于没加。")
    if view_consistency > 0 and view_dim > 0:
        llog("⚠️  同时开了 view_consistency 和 view_dim："
             "前者约束同 study 各图一致，后者把体位作为输入喂进去。"
             "两者不冲突，但同时开会分不清各自贡献——A/B 时建议分开。")
    # ---- 老师方向 1：监督对比学习 SupCon（batch_20261106_a 新增）----
    # 老师说「某些特定类总是出错」，对比学习的直接作用就是把这些类的特征
    # 从别的类里推开 —— 它改的不是标签利用率，是特征空间本身。
    supcon_weight = float(cfg.get("supcon_weight", 0.0) or 0.0)
    supcon_temp = float(cfg.get("supcon_temp", 0.07))
    supcon_min_overlap = float(cfg.get("supcon_min_overlap", 0.0) or 0.0)
    supcon_dim = int(cfg.get("supcon_dim", 128) or 128)
    supcon_hard = bool(cfg.get("supcon_hard", False))
    # ---- 两阶段 SupCon（2026-10-24 反思后的正确做法）----
    # 上一版把 SupCon 和 BCE 从第 1 轮就混在一起、只给 6 轮，等于让两个目标互相拉扯，
    # 而且 batch=32 时「同病不同人」的正对少得可怜。标准用法是先只开 SupCon 塑形、
    # 再关掉它做正常微调，所以这里给两个开关：
    #   supcon_ce_off: true  → 这一段**完全不计算 BCE**，只用 SupCon（第 1 阶段）
    #   save_final_encoder   → 训练结束把权重存成 encoder，供第 2 阶段 init_from 用
    supcon_ce_off = bool(cfg.get("supcon_ce_off", False))
    save_final_encoder = cfg.get("save_final_encoder")
    if supcon_weight < 0 or supcon_temp <= 0:
        raise ValueError(f"supcon 参数非法：weight={supcon_weight} "
                         f"temp={supcon_temp}（temp 必须 > 0）")
    if supcon_ce_off and supcon_weight <= 0:
        raise ValueError(
            "supcon_ce_off: true 但 supcon_weight <= 0 —— 这样总损失是 0，训练会静默空转。"
            "第 1 阶段必须给 supcon_weight > 0。")
    if supcon_ce_off and save_final_encoder is None:
        llog("⚠️  supcon_ce_off 却没写 save_final_encoder：这一段的权重不会被单独存出来，"
             "第 2 阶段就没东西可初始化")
    if not (0.0 <= supcon_min_overlap < 1.0):
        raise ValueError(f"supcon_min_overlap={supcon_min_overlap} 非法："
                         f"取 0（共享任一标签即为正对）到 <1 之间；"
                         f">=1 意味着永远没有正对，损失会静默失效")
    if supcon_weight > 0 and (float(cfg.get("mixup", 0.0) or 0.0) > 0
                              or float(cfg.get("cutmix", 0.0) or 0.0) > 0):
        raise ValueError("supcon 与 mixup/cutmix 不能同时用："
                         "混过之后样本标签是两个类的线性插值，"
                         "「哪些样本互为同类」这件事本身就不成立了")
    if mil_on and resample == "test_matched":
        raise ValueError("mil 与 resample=test_matched 不能同时用："
                         "重采样的样本权重是按图算的，MIL 需要成组采样，两者冲突")
    if mil_on and (float(cfg.get("mixup", 0.0) or 0.0) > 0
                   or float(cfg.get("cutmix", 0.0) or 0.0) > 0):
        # 注意：这里必须从 cfg 重新取，不能用后面的 mixup_alpha / cutmix_alpha 变量 ——
        # 它们在「混合增强」段才赋值，提前引用会 UnboundLocalError
        # （2026-10-20 批次30 就是这样让 c01/c02 两个 run 秒退的）
        raise ValueError("mil 与 mixup/cutmix 不能同时用："
                         "混合图像会破坏 study 结构，聚合出来的 study 没有意义")
    if mil_on:
        mil_sampler = StudyBatchSampler(tr.study_idx, studies_per_batch=mil_spb,
                                        shuffle=True, seed=seed)
        tr_loader = DataLoader(tr, batch_sampler=mil_sampler, num_workers=workers,
                               pin_memory=(device.type == "cuda"),
                               persistent_workers=workers > 0)
        llog("")
        llog(f"⚠️  study-level MIL：每 batch 采 {mil_spb} 个 study（约 "
             f"{len(tr) / max(len(tr.study_list), 1) * mil_spb:.0f} 图）")
        llog(f"    聚合方式={mil_agg}   图像级辅助损失权重={mil_aux}")
        llog(f"    loss = BCE(study级聚合) + {mil_aux}·BCE(图像级)")
        llog(f"    batch 数={len(mil_sampler)}（图数不固定，是预期的）")
    elif grouped_batch:
        if mil_on:
            raise ValueError("grouped_batch 与 mil 不能同时用")
        grp_sampler = GroupedStudyBatchSampler(tr.study_idx, bs,
                                               shuffle=True, seed=seed)
        tr_loader = DataLoader(tr, batch_sampler=grp_sampler, num_workers=workers,
                               pin_memory=(device.type == "cuda"),
                               persistent_workers=workers > 0)
        llog("")
        llog(f"⚠️  grouped_batch：同一个 study 的所有图落在同一个 batch 里")
        llog(f"    batch 数={len(grp_sampler)}（图数不固定，是预期的）")
        if view_consistency > 0:
            llog(f"    配合 view_consistency={view_consistency}："
                 f"同 study 各图预测互拉（标签相同，天然监督）")
        if study_equal:
            llog(f"    study_equal：loss 先按 study 内平均，再按 study 平均"
                 f"（每个 study 一票，与评测口径一致）")
    elif resample == "pos_balanced":
        # 2026-11-11 新增：**正例过采样**（按类稀有度给样本加权）。
        #
        # 为什么这条在理论上成立，而 pos_weight 不成立：
        #   评价指标是 macro-AUC，AUC 是**逐类排序指标**，对任何「逐类单调变换」免疫
        #   ⇒ pos_weight / logit adjustment / 阈值校准 全都改不动 AUC（数学上不可能）。
        #   但**改训练时的数据分布**会真的改变模型参数，AUC 会动。这是唯一还没试过的
        #   合法杠杆（规则第 4 条明文允许过采样）。
        #
        # 动机：c1（心影增大）在 valid 上只有 24 个正例，训练集也就几百；
        #   batch=32 时平均摊不到 1 个正例，模型对它几乎没有梯度信号。
        #   把弱类正例在 batch 里的占比拉起来，是直接对症的做法。
        from torch.utils.data import WeightedRandomSampler
        _Y = tr.labels.astype("float64")                 # (N, 10)
        _freq = _Y.sum(axis=0)
        _freq[_freq <= 0] = 1.0
        _w = (_Y / _freq).max(axis=1)                    # 正类越稀有，该样本权重越大
        _zero = _w <= 0
        if _zero.any():
            _w[_zero] = float(np.median(_w[~_zero])) if (~_zero).any() else 1.0
        _w = _w / _w.mean()
        if resample_boost != 1.0:
            _w = np.power(_w, resample_boost)
            _w = _w / _w.mean()
        sampler = WeightedRandomSampler(
            torch.as_tensor(_w, dtype=torch.double),
            num_samples=len(tr), replacement=True)
        tr_loader = DataLoader(tr, batch_size=bs, sampler=sampler,
                               num_workers=workers,
                               pin_memory=(device.type == "cuda"), drop_last=True,
                               persistent_workers=workers > 0)
        llog("")
        llog(f"⚠️  resample=pos_balanced（正例过采样，boost={resample_boost}）")
        llog(f"    每类正例数：" + " ".join(
            f"c{i+1}={int(_Y[:, i].sum())}" for i in range(_Y.shape[1])))
        llog(f"    样本权重 {_w.min():.3f} .. {_w.max():.3f}（均值归一化到 1）")
        llog("    注意：改的是训练数据分布，不是逐类单调变换 —— 所以 AUC 会真的变")
    elif resample == "test_matched":
        from torch.utils.data import WeightedRandomSampler
        w_rs, cell_of_sample = compute_view_resample_weights(
            tr, data_dir, return_cells=True)
        sampler = WeightedRandomSampler(
            torch.as_tensor(w_rs, dtype=torch.double),
            num_samples=len(tr), replacement=True)
        tr_loader = DataLoader(tr, batch_size=bs, sampler=sampler,
                               num_workers=workers,
                               pin_memory=(device.type == "cuda"), drop_last=True,
                               persistent_workers=workers > 0)
        llog("")
        llog("⚠️  resample=test_matched：按 test 的体位×图数组成重采样训练集")
        llog(f"    样本权重范围 {w_rs.min():.3f} .. {w_rs.max():.3f}")
        for c in sorted(set(cell_of_sample)):
            i = cell_of_sample.index(c)
            llog(f"    {c:<14} 权重 {w_rs[i]:.3f}")
    else:
        tr_loader = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=workers,
                               pin_memory=(device.type == "cuda"), drop_last=True,
                               persistent_workers=workers > 0)
    va_loader = DataLoader(va, batch_size=bs, shuffle=False, num_workers=workers,
                           pin_memory=(device.type == "cuda"),
                           persistent_workers=workers > 0)
    va_labels = study_labels_from(va)

    # ---- 模型 ----
    name = str(cfg.get("model", "densenet121"))
    if "pretrained" not in cfg:
        raise ValueError(
            "config 必须显式声明 pretrained: true/false —— "
            "官网是否允许 ImageNet 预训练权重尚未确认（PROJECT.md Q1），"
            "不能替你默认。")
    pretrained = bool(cfg["pretrained"])
    init_from = cfg.get("init_from")

    # ---- 合规硬闸（2026-10-23 依官方答疑表加的）----
    # 答疑 #15/#16/#17/#18/#22/#25/#26 六次措辞一致：
    #   「可以用外部**非医学类**开源的预训练模型权重」
    # 所以 BioViL-T / torchxrayvision / MoCo-CXR 这类医学数据集训出来的权重不能用。
    # 赛项说明写着「一经查实，全部结果作废，不接受任何申辩」，所以做成默认报错，
    # 要跑必须显式写 allow_medical_pretrained: true（并自己承担后果）。
    _MEDICAL_WEIGHTS = ("biovil", "xrv", "mocoxr", "torchxray", "biomedvlp")
    if init_from:
        _low = str(init_from).lower()
        _hit = next((m for m in _MEDICAL_WEIGHTS if m in _low), None)
        if _hit and not bool(cfg.get("allow_medical_pretrained", False)):
            raise ValueError(
                f"[合规] init_from 指向医学预训练权重：{init_from}\n"
                f"  官方答疑 #15-18/#22/#25-#26 反复写明只允许「外部**非医学类**」权重。\n"
                f"  这类权重是在有标注的医学数据上训练的（{_hit}），属于外部标注数据。\n"
                f"  如确实要跑（例如只做研究对照，不进提交），"
                f"在配置里显式写 allow_medical_pretrained: true。")
        if _hit:
            llog("")
            llog(f"⚠️⚠️  init_from = {init_from} 是医学预训练权重，"
                 f"**不可用于提交**（配置里显式开了 allow_medical_pretrained）")
    if pretrained:
        llog("")
        llog("⚠️  pretrained=true：使用 ImageNet 预训练权重。")
        llog("    官方 FAQ 已确认允许：『可以用外部开源的预训练模型权重，不限制』。")
    if init_from:
        llog("")
        llog(f"⚠️  init_from = {init_from}（本地骨干权重，会覆盖上面的初始化）")

    model = build_model(name, NUM_CLASSES, pretrained,
                        size=int(ds["cache"].size), extra_dim=view_dim).to(device)
    if view_dim > 0:
        from src.dataset import VIEW_DIM, VIEW_NAMES  # noqa: E402
        if view_dim != VIEW_DIM:
            raise ValueError(f"view_dim={view_dim} 与 dataset.VIEW_DIM={VIEW_DIM} 不符")
        llog("")
        llog(f"⚠️  体位条件头：主干特征 ⊕ {view_dim} 维体位 one-hot → 线性头")
        llog(f"    体位取值: {', '.join(VIEW_NAMES)}")
        llog(f"    训练集体位缺失（归 OTHER）: {tr.n_view_missing}/{len(tr)} 张")

    # ---- 可选：从本地权重初始化骨干（如 torchxrayvision 胸片预训练）
    # config 里写 init_from: weights/xrv_densenet121_all.pth
    # 官方 FAQ：『可以用外部开源的预训练模型权重，不限制』，并点名 torchxrayvision。
    # 这里只换骨干，分类头仍是随机初始化的 10 类。
    if init_from:
        apply_init_from(model, init_from, name, provenance, llog)

    # ---- 老师方向 1：挂 SupCon 投影头（必须在优化器建之前，否则 proj 不被训练）----
    supcon_tap = None
    if supcon_weight > 0:
        supcon_tap, _sup_in = attach_supcon(model, name, supcon_dim)
        llog("")
        llog(f"⚠️  SupCon 已开启：proj = Linear({_sup_in}→{supcon_dim})→ReLU→"
             f"Linear({supcon_dim}→{supcon_dim})")
        llog(f"    loss = BCE + {supcon_weight}·SupCon(temp={supcon_temp}, "
             f"min_overlap={supcon_min_overlap}, "
             f"hard={'on' if supcon_hard else 'off'})")
        llog("    正样本对口径：" + ("共享任一标签即为正对"
                                    if supcon_min_overlap <= 0
                                    else f"Jaccard≥{supcon_min_overlap} 才算正对"))
        if grouped_batch:
            llog("    注意：grouped_batch 下同一 study 的多张图必同批，"
                 "它们标签相同 ⇒ 天然正对。这条损失因此也含「多视角不变性」，"
                 "效果会和 view_consistency 部分重叠，归因时记住这点")
        llog("    proj.* 不进 best.pth / epoch_*.pth（推理不需要，"
             "留着会打断 strict=True 加载）")
    n_par, mb = model_report(model)
    llog(f"model {name}: {n_par / 1e6:.2f}M 参数，fp32 约 {mb:.0f} MB "
         f"（上限 {MB_LIMIT} MB）")
    if mb > MB_LIMIT:
        llog(f"⚠️  模型 fp32 体积 {mb:.0f} MB 已超 {MB_LIMIT} MB 上限，"
             f"复赛提交前必须处理（fp16 保存 / 换小模型）")

    # ---- 损失与优化器 ----
    loss_name = str(cfg.get("loss", "bce")).lower()
    pos_weight = None
    pw_cfg = cfg.get("pos_weight", "auto")
    if loss_name == "bce":
        if pw_cfg == "auto":
            pos_weight = compute_pos_weight(tr).to(device)
            llog("pos_weight(auto): " + " ".join(f"c{i+1}={v:.1f}"
                                                 for i, v in enumerate(pos_weight.cpu())))
        elif isinstance(pw_cfg, (int, float)):
            pos_weight = torch.full((NUM_CLASSES,), float(pw_cfg), device=device)
        criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif loss_name == "asl":
        criterion = AsymmetricLoss(gamma_neg=float(cfg.get("asl_gamma_neg", 4.0)),
                                   gamma_pos=float(cfg.get("asl_gamma_pos", 0.0)),
                                   clip=float(cfg.get("asl_clip", 0.05)))
    elif loss_name in ("ldam", "bce_w"):
        # pos_weight 与 bce 分支同源，保证「只换 loss 不换其他」的对照干净
        if pw_cfg == "auto":
            pos_weight = compute_pos_weight(tr).to(device)
        else:
            pos_weight = torch.full((NUM_CLASSES,), float(pw_cfg), device=device)
        if loss_name == "ldam":
            max_m = float(cfg.get("ldam_max_m", 0.5))
            margins = compute_ldam_margins(tr, max_m).to(device)
            # ⚠️ 必须 .to(device)：cls_w 是 register_buffer，默认建在 CPU，
            #    不加这行会在 DRW 第一次 set_class_weights 后崩在
            #    `loss * self.cls_w`（cuda:0 与 cpu 混算）
            criterion = MultiLabelLoss(margins=margins,
                                       pos_weight=pos_weight).to(device)
            llog("")
            llog(f"⚠️  loss=ldam：每类 margin = {max_m} * (n_max/n)^0.25，只作用在正样本")
            _cnt = tr.labels.sum(axis=0).astype(int)
            for i in range(NUM_CLASSES):
                llog(f"    c{i+1}: n={_cnt[i]:>5}  margin={float(margins[i]):.4f}")
        else:
            criterion = MultiLabelLoss(pos_weight=pos_weight).to(device)
            llog("")
            llog("⚠️  loss=bce_w：BCE + 可选的 DRW 类平衡权重")
    else:
        raise ValueError(f"未知 loss: {loss_name}")

    epochs = int(cfg.get("epochs", 30))
    lr = float(cfg.get("lr", 1e-4))
    wd = float(cfg.get("weight_decay", 1e-4))
    warmup = int(cfg.get("warmup_epochs", 2))
    # 备查材料第 5 条要求「每轮 checkpoint 的时间戳及文件哈希」，默认开。
    # 只有明确知道自己在做什么才关（关了就补不出合规材料）。
    save_all_epochs = bool(cfg.get("save_all_epochs", True))
    if not save_all_epochs:
        llog("⚠️  save_all_epochs=false：不会留每轮 checkpoint，"
             "官方备查材料要求第 5 条将无法提供")
    best_metric = -1.0
    # SWA：默认关闭（swa_last_n=0），只有配置里显式写了才启用，
    # 保证不改变任何历史配置的行为。
    swa_last_n = int(cfg.get("swa_last_n", 0) or 0)
    swa_acc, swa_n = None, 0
    if swa_last_n > 0:
        llog(f"SWA 已开启：对末 {swa_last_n} 个 epoch 的权重做逐元素平均")

    # ---- EMA（批次 F）----
    # ema_decay=0 表示关闭，旧配置逐位可复现。
    ema_decay = float(cfg.get("ema_decay", 0.0) or 0.0)
    ema = None
    if ema_decay > 0:
        ema = EMA(model, ema_decay)
        if swa_last_n > 0:
            llog("⚠️  同时开了 EMA 和 SWA：两者都会改写 best.pth 的竞争，"
                 "结论会无法归因。建议只开一个。")
        llog(f"EMA 已开启：decay={ema_decay}，"
             f"每个有效 step 更新一次（记忆尺度 ≈{1/(1-ema_decay):.0f} 步）")

    # ---- DRW：前若干 epoch 均匀权重，之后切类平衡权重 ----
    drw_w = None
    drw_start = 0
    drw_frac = float(cfg.get("drw_epoch", 0.0) or 0.0)
    if drw_frac > 0:
        if isinstance(criterion, MultiLabelLoss):
            drw_start = int(round(epochs * drw_frac))
            drw_w = compute_drw_weights(tr).to(device)
            llog("")
            llog(f"⚠️  DRW 启用：前 {drw_start} 个 epoch 均匀权重，"
                 f"第 {drw_start + 1} 个 epoch 起切类平衡权重")
            _cnt = tr.labels.sum(axis=0).astype(int)
            llog("    类平衡权重（均值归一化到 1）: " + " ".join(
                f"c{i+1}={float(drw_w[i]):.3f}(n={_cnt[i]})" for i in range(NUM_CLASSES)))
        else:
            llog(f"⚠️  配置里 drw_epoch={drw_frac}，但 loss={loss_name} 不支持 DRW，已忽略")

    # proj 也归 head 组：它是新初始化的层，需要 head_lr_mult 倍的学习率才跟得上
    head_prefix = ("head", "classifier", "fc", "proj")
    head_params, base_params = [], []
    for pname, p in model.named_parameters():
        (head_params if any(pname.startswith(h) for h in head_prefix) else base_params).append(p)

    opt = torch.optim.AdamW([
        {"params": base_params, "lr": lr},
        {"params": head_params, "lr": lr * float(cfg.get("head_lr_mult", 10.0))},
    ], weight_decay=wd)

    steps_per_epoch = max(len(tr_loader), 1)
    total_steps = steps_per_epoch * epochs
    warm_steps = steps_per_epoch * warmup

    def lr_lambda(step: int) -> float:
        if step < warm_steps:
            return (step + 1) / max(warm_steps, 1)
        prog = (step - warm_steps) / max(total_steps - warm_steps, 1)
        return 0.5 * (1 + np.cos(np.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"

    # ---- 混合增强（MixUp / CutMix）----
    mixup_alpha = float(cfg.get("mixup", 0.0) or 0.0)
    cutmix_alpha = float(cfg.get("cutmix", 0.0) or 0.0)
    mix_p = float(cfg.get("mix_prob", 0.5))
    use_mix = (mixup_alpha > 0 or cutmix_alpha > 0)
    if use_mix:
        llog(f"混合增强: mixup_alpha={mixup_alpha} cutmix_alpha={cutmix_alpha} "
             f"p={mix_p}（仅训练期生效，评测不受影响）")

    # ---- 知识蒸馏 ----
    # 配置：distill_from: [路径, ...]、distill_alpha、distill_T
    # 前提：500MB 限制的是提交的模型，不是训练时用的模型，所以 teacher 可以任意大。
    distill_paths = cfg.get("distill_from") or []
    if isinstance(distill_paths, str):
        distill_paths = [distill_paths]
    distill_alpha = float(cfg.get("distill_alpha", 0.5))
    distill_T = float(cfg.get("distill_T", 2.0))
    teachers: list[nn.Module] = []
    if distill_paths:
        llog("")
        llog(f"⚠️  知识蒸馏：{len(distill_paths)} 个 teacher，"
             f"alpha={distill_alpha} T={distill_T}")
        teachers, tnotes = load_teachers(list(distill_paths), device,
                                         int(ds["cache"].size))
        for nt in tnotes:
            llog(f"    teacher: {nt}")
        if not (0.0 <= distill_alpha <= 1.0):
            raise ValueError(f"distill_alpha 必须 ∈[0,1]，收到 {distill_alpha}")
        if distill_T <= 0:
            raise ValueError(f"distill_T 必须 >0，收到 {distill_T}")
        llog(f"    loss = {1 - distill_alpha:.2f}·BCE(gt) + "
             f"{distill_alpha:.2f}·{distill_T}²·BCE(student/T, teacher_soft)")
        llog("    ⚠️ teacher 吃的是和 student 同一个 batch（含增强后的图像），"
             "不是缓存的原图软标签")

    # ---- 训练 ----
    gstep = 0
    for epoch in range(1, epochs + 1):
        # DRW：到点后切类平衡权重（只在第 drw_start+1 个 epoch 触发一次）
        if drw_w is not None and epoch == drw_start + 1:
            criterion.set_class_weights(drw_w)
            llog(f"[DRW] epoch {epoch}: 已切换到类平衡权重")
        if mil_on:
            mil_sampler.set_epoch(epoch)      # 每个 epoch 重新按 study 洗牌
        if grouped_batch:
            grp_sampler.set_epoch(epoch)      # 同上，grouped 采样也要每轮重洗
        model.train()
        t_ep = time.time()
        run_loss = 0.0
        n_seen = 0

        for batch in tr_loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            sidx_b = batch["study_idx"].to(device, non_blocking=True)
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)

            if use_mix:
                x, y_a, y_b, lam = mix_batch(x, y, mixup_alpha, cutmix_alpha, mix_p)
            else:
                y_a, y_b, lam = y, y, 1.0

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if view_dim > 0:
                    v_b = F.one_hot(batch["view"].to(device), view_dim).float()
                    logits = model(x, view=v_b)
                else:
                    logits = model(x)
                if mil_on:
                    # 先按 study 聚合，再算 study 级损失；图像级损失作为辅助
                    st_logits, st_uniq, st_inv = study_level_aggregate(
                        logits.float(), sidx_b, mil_agg)
                    first = torch.full((len(st_uniq),), 10 ** 9, dtype=torch.long,
                                       device=logits.device)
                    first = first.scatter_reduce(
                        0, st_inv,
                        torch.arange(len(st_inv), device=logits.device),
                        reduce="amin", include_self=True)
                    st_y = y_a[first]           # 同一 study 内各图标签相同
                    loss_gt = (criterion(st_logits, st_y)
                               + mil_aux * criterion(logits, y_a))
                elif study_equal:
                    # ---- study 等权：先 study 内平均，再跨 study 平均 ----
                    # 与「图级平均」的差别是真实的：train 里 54% 的 study 是 2 图以上，
                    # 图级平均等于让它们吃掉 2 倍梯度，而评测是「每个 study 一票」。
                    uniq = torch.unique(sidx_b)
                    per_study = []
                    for s in uniq:
                        m = sidx_b == s
                        if lam >= 1.0:
                            per_study.append(criterion(logits[m], y_a[m]))
                        else:
                            per_study.append(lam * criterion(logits[m], y_a[m]) +
                                             (1.0 - lam) * criterion(logits[m], y_b[m]))
                    loss_gt = torch.stack(per_study).mean()
                elif lam >= 1.0:
                    loss_gt = criterion(logits, y_a)
                else:
                    loss_gt = (lam * criterion(logits, y_a) +
                               (1.0 - lam) * criterion(logits, y_b))

                # ---- 同 study 多视角一致性（老师方向 2 的核心）----
                # 先算成 cons_term，最后再并进 loss —— 不能在这里直接改 loss，
                # 因为 loss 要到下面才被赋值。
                cons_term = None
                if view_consistency > 0:
                    acc = torch.zeros((), device=logits.device, dtype=torch.float32)
                    npair = 0
                    for s in torch.unique(sidx_b):
                        m = sidx_b == s
                        if int(m.sum()) < 2:
                            continue
                        # 同一 study 标签相同 ⇒ 各图预测应当一致。
                        # 用概率的均方差而非 logit 的：logit 尺度会随温度/校准漂移。
                        p = torch.sigmoid(logits[m].float())
                        acc = acc + (p - p.mean(0, keepdim=True)).pow(2).mean()
                        npair += 1
                    if npair > 0:
                        cons_term = acc / npair

                if teachers:
                    # teacher 吃同一个 x（含 mixup 之后的图像），
                    # 避免「缓存原图软标签」与实际输入不匹配
                    soft = teacher_soft_targets(teachers, x, distill_T)
                    loss_kd = F.binary_cross_entropy_with_logits(
                        logits / distill_T, soft) * (distill_T ** 2)
                    loss = (1.0 - distill_alpha) * loss_gt + distill_alpha * loss_kd
                else:
                    loss = loss_gt

                # ---- 老师方向 1：监督对比损失 ----
                # 必须在 autocast=False 下算：余弦相似度矩阵在 fp16 里
                # 1/0.07≈14.3 这个量级减完行最大之后精度就没了
                sup_term = None
                if supcon_weight > 0 and supcon_tap is not None \
                        and supcon_tap.feat is not None:
                    with torch.autocast("cuda", enabled=False):
                        hard_w = None
                        if supcon_hard:
                            with torch.no_grad():
                                _per = F.binary_cross_entropy_with_logits(
                                    logits.detach().float(), y,
                                    reduction="none").mean(1)
                                # 相对错误程度：比本批平均错得多 → 权重大
                                # 老师说「按错误样本构正负对」，这是它的最直白实现
                                hard_w = (_per / _per.mean().clamp_min(1e-6)
                                          ).clamp(0.5, 3.0)
                        sup_term = supcon_loss(
                            supcon_tap.feat, y, temp=supcon_temp,
                            min_overlap=supcon_min_overlap, hard=hard_w)
                    supcon_tap.feat = None      # 别让上一轮的图留在钩子里
                    if sup_term is not None:
                        loss = loss + supcon_weight * sup_term
                        if gstep % 200 == 0:
                            llog(f"        [supcon] term={float(sup_term.detach()):.4f}"
                                 f"（λ={supcon_weight}）")
                    elif gstep % 200 == 0:
                        llog("        [supcon] 本 batch 无正对，跳过（不是 0 损失）")

                # ---- 第 1 阶段：只用 SupCon，完全不看分类损失 ----
                if supcon_ce_off:
                    if sup_term is None:
                        raise RuntimeError(
                            "supcon_ce_off=true 但本 batch 没有任何正对 → 总损失会是 0，"
                            "训练会静默空转。检查 batch_size / min_overlap / 标签是否正常。")
                    loss = supcon_weight * sup_term
                    if gstep % 200 == 0:
                        llog(f"        [supcon-only] loss={float(loss.detach()):.4f}"
                             f"（λ={supcon_weight}，CE 已关闭）")

                if cons_term is not None:
                    loss = loss + view_consistency * cons_term
                    if gstep % 200 == 0:
                        llog(f"        [view-consistency] term={float(cons_term.detach()):.5f}"
                             f"（λ={view_consistency}）")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(model)
            gstep += 1

            run_loss += float(loss.detach()) * x.shape[0]
            n_seen += x.shape[0]

        tr_loss = run_loss / max(n_seen, 1)

        ev = evaluate(model, va_loader, device, va_labels, str(cfg.get("agg", "max")))
        dt = time.time() - t_ep
        llog(f"[epoch {epoch}/{epochs}] train_loss={tr_loss:.4f} "
             f"val_macro_auc={ev['macro_auc']:.4f} val_macro_f1={ev['macro_f1']:.4f} "
             f"lr={sched.get_last_lr()[0]:.2e} time={dt:.0f}s")

        if not np.isnan(ev["macro_auc"]) and ev["macro_auc"] > best_metric:
            best_metric = ev["macro_auc"]
            torch.save({
                "model": _sd_for_save(model),
                "epoch": epoch,
                "macro_auc": best_metric,
                "run_id": args.run_id,
                "model_name": name,
                "size": int(ds["cache"].size),
                "pretrained": pretrained,
                "config": cfg,
            }, out_dir / "best.pth")
            llog(f"         └─ 新的最佳，已保存 best.pth（macro_auc={best_metric:.4f}）")

        if swa_last_n > 0 and epoch > epochs - swa_last_n:
            swa_acc, swa_n = _swa_accumulate(swa_acc, swa_n, model)
            llog(f"        └─ SWA 累积 {swa_n}/{swa_last_n}（epoch {epoch}）")

        # ---- 备查材料第 5 条：每轮 checkpoint 的时间戳及文件哈希 ----
        # 官方原话：「每轮 checkpoint 的时间戳及文件哈希」。
        # 只存 best.pth 是不够的 —— 那证明不了"第 5 轮到底长什么样"，
        # 而"训练日志与提交结果不一致"正是他们点名的可疑项。
        if save_all_epochs:
            ep_path = out_dir / f"epoch_{epoch:02d}.pth"
            torch.save({
                "model": _sd_for_save(model),
                "epoch": epoch,
                "macro_auc": ev["macro_auc"],
                "run_id": args.run_id,
                "model_name": name,
                "size": int(ds["cache"].size),
                "pretrained": pretrained,
                "config": cfg,
            }, ep_path)
            fp = file_fingerprint(ep_path)
            fp.update({"epoch": epoch, "val_macro_auc": float(ev["macro_auc"]),
                       "val_macro_f1": float(ev["macro_f1"]),
                       "train_loss": float(tr_loss),
                       "lr": float(sched.get_last_lr()[0])})
            provenance["epoch_checkpoints"].append(fp)
            # 追加式写入，进程被杀也不会丢已完成的轮次
            with open(out_dir / "checkpoints.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(fp, ensure_ascii=False) + "\n")
            llog(f"        └─ 已存 {ep_path.name}  sha256={fp['sha256'][:16]}…")

        if np.isnan(tr_loss) or np.isnan(ev["macro_auc"]):
            llog("检测到 NaN，终止训练")
            log_fh.close()
            return 1

    # ---- SWA：末 N 个 epoch 的权重平均，比 best.pth 好才覆盖 ----
    if swa_acc is not None and swa_n > 0:
        _swa_average(swa_acc, swa_n, model)
        swa_ev = evaluate(model, va_loader, device, va_labels, str(cfg.get("agg", "max")))
        llog("")
        llog(f"SWA（末 {swa_n}/{epochs} 个 epoch 平均）"
             f"macro_auc={swa_ev['macro_auc']:.4f}  best.pth={best_metric:.4f}")
        if not np.isnan(swa_ev["macro_auc"]) and swa_ev["macro_auc"] > best_metric:
            best_metric = swa_ev["macro_auc"]
            torch.save({
                "model": _sd_for_save(model),
                "epoch": epochs,
                "macro_auc": best_metric,
                "run_id": args.run_id,
                "model_name": name,
                "size": int(ds["cache"].size),
                "pretrained": pretrained,
                "config": cfg,
                "swa": True,
                "swa_n": swa_n,
            }, out_dir / "best.pth")
            llog(f"        └─ SWA 权重更好，已覆盖 best.pth（macro_auc={best_metric:.4f}）")
        else:
            llog("        └─ SWA 未超过 best.pth，保留原权重")

    # ---- EMA：训练结束后评一次，比 best.pth 好才覆盖 ----
    # 为什么只在最后评一次：EMA 的语义就是"末段平均权重"，中途评它没有意义，
    # 而每 epoch 评一次要多花 epochs 次全量验证推理。
    if ema is not None and ema.n_updates > 0:
        ema.copy_to(model)
        ema_ev = evaluate(model, va_loader, device, va_labels, str(cfg.get("agg", "max")))
        llog("")
        llog(f"EMA（{ema.n_updates} 次更新，decay={ema_decay}）"
             f"macro_auc={ema_ev['macro_auc']:.4f}  best.pth={best_metric:.4f}")
        if not np.isnan(ema_ev["macro_auc"]) and ema_ev["macro_auc"] > best_metric:
            best_metric = ema_ev["macro_auc"]
            torch.save({
                "model": _sd_for_save(model),
                "epoch": epochs,
                "macro_auc": best_metric,
                "run_id": args.run_id,
                "model_name": name,
                "size": int(ds["cache"].size),
                "pretrained": pretrained,
                "config": cfg,
                "ema": True,
                "ema_decay": ema_decay,
                "ema_updates": ema.n_updates,
            }, out_dir / "best.pth")
            llog(f"        └─ EMA 权重更好，已覆盖 best.pth（macro_auc={best_metric:.4f}）")
        else:
            llog("        └─ EMA 未超过 best.pth，保留原权重（末段在退化，"
                 "EMA 也没能救回来 —— 这本身是个信号，说明要改的是增强不是平均）")

    # ---- 收尾：用最优权重复评一次 ----
    ckpt = out_dir / "best.pth"
    final_ev = {"macro_auc": float("nan"), "macro_f1": float("nan"), "per_class_auc": {}}
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        _load_ckpt(model, state["model"])
        final_ev = evaluate(model, va_loader, device, va_labels, str(cfg.get("agg", "max")))
        llog("")
        llog(f"最佳 epoch={state['epoch']}  macro_auc={final_ev['macro_auc']:.4f}")
        llog("per-class AUC: " + " ".join(
            f"c{k}={v:.4f}" for k, v in final_ev["per_class_auc"].items()))

        # ---- 存图级验证预测，供离线复算 ----
        # 为什么必须存：best epoch 是「25 次带噪声的验证里取最大」，
        # 859 个 study 上 AUC 的波动约 ±0.01，所以这个 max 自带乐观偏差。
        # 存下原始概率后，聚合方式（max/mean/top2）、每类阈值、
        # 多模型平均都能事后复算，不占新的训练预算。
        if "img_probs" in final_ev:
            np.savez_compressed(
                out_dir / "val_pred.npz",
                img_probs=final_ev["img_probs"].astype(np.float32),
                img_sidx=final_ev["img_sidx"].astype(np.int32),
                study_ids=np.array(list(va.study_list), dtype=str),
                labels=va_labels.astype(np.float32),
                best_epoch=np.int64(state["epoch"]),
                size=np.int64(ds["cache"].size),
            )
            llog(f"        └─ 已存 val_pred.npz（{len(final_ev['img_probs']):,} 图 / "
                 f"{len(va.study_list):,} study）")

    minutes = (time.time() - t_start) / 60
    # ---- 两阶段 SupCon 的第 1 阶段：把这一段的权重单独存出来，供第 2 阶段 init_from ----
    # 存**最后**一轮而不是 best.pth：第 1 阶段没有分类监督，验证 AUC 是噪声，
    # 拿它挑 best 等于随机挑。SupCon 预训练要的就是「训完的那个表示」。
    if save_final_encoder:
        _enc = Path(os.path.expandvars(str(save_final_encoder)))
        _enc.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": _sd_for_save(model), "encoder_only": True,
                    "run_id": args.run_id, "model_name": name,
                    "size": int(ds["cache"].size),
                    "epochs_done": epochs, "config": cfg}, _enc)
        provenance["encoder"] = file_fingerprint(_enc)
        llog("")
        llog(f"已写 encoder（第 1 阶段权重，供 init_from 用）-> {_enc}")
        llog(f"    sha256 = {provenance['encoder']['sha256']}")
    # ---- 备查材料落盘 ----
    import datetime as _dt2
    provenance["finished_at"] = _dt2.datetime.now(_dt2.timezone.utc) \
        .isoformat().replace("+00:00", "Z")
    provenance["minutes"] = round(minutes, 2)
    _best = out_dir / "best.pth"
    provenance["best"] = file_fingerprint(_best) if _best.exists() else None
    provenance["n_epoch_checkpoints"] = len(provenance["epoch_checkpoints"])
    provenance["medical_pretrained_used"] = any(
        m in str(cfg.get("init_from") or "").lower()
        for m in ("biovil", "xrv", "mocoxr"))
    provenance["test_peek_used"] = (str(cfg.get("resample") or "").strip()
                                    == "test_matched")
    (out_dir / "provenance.json").write_text(
        json.dumps(json_safe(provenance), ensure_ascii=False, indent=2),
        encoding="utf-8")
    llog("")
    llog(f"备查材料已落盘：provenance.json（环境/种子/权重sha256/"
         f"{provenance['n_epoch_checkpoints']} 个 epoch checkpoint 指纹）")

    metrics = {
        "run_id": args.run_id,
        "git_commit": git_commit(),
        "config_md5": md5_file(cfg_path),
        "config_sha256": provenance["config"]["sha256"],
        "data_split_md5": md5_file(args.data_split),
        "data_split_sha256": provenance["data_split"]["sha256"],
        "seed": seed,
        "init_weights_sha256": (provenance.get("init_weights") or {}).get("sha256"),
        "best_sha256": (provenance.get("best") or {}).get("sha256"),
        "env": provenance["env"],
        "macro_auc": final_ev["macro_auc"],
        "macro_f1": final_ev["macro_f1"],
        "per_class_auc": final_ev["per_class_auc"],
        "epochs": epochs,
        "minutes": round(minutes, 2),
        "model": name,
        "size": int(ds["cache"].size),
        "pretrained": pretrained,
        "loss": loss_name,
        "supcon_weight": supcon_weight,
        "supcon_temp": supcon_temp if supcon_weight > 0 else None,
        "supcon_min_overlap": supcon_min_overlap if supcon_weight > 0 else None,
        "supcon_hard": bool(supcon_hard) if supcon_weight > 0 else None,
        "n_params": n_par,
        "fp32_mb": round(mb, 1),
        "train_images": len(tr),
        "val_studies": len(va.study_list),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(json_safe(metrics), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8")

    llog("")
    llog(f"完成，用时 {minutes:.1f} 分钟")
    llog(f"-> {out_dir / 'metrics.json'}")
    log_fh.close()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log(f"[INTERNAL] train.py 异常: {type(exc).__name__}: {exc}")
        sys.exit(3)
