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

def _replace_head(model: nn.Module, name: str, num_classes: int) -> nn.Module:
    """按 backbone 类型换掉分类头。只依赖 torchvision 的结构名，不引额外库。"""
    if name.startswith("densenet"):
        in_f = model.classifier.in_features
        model.classifier = nn.Linear(in_f, num_classes)
    elif name.startswith("resnet") or name.startswith("resnext") or name.startswith("wide_resnet"):
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, num_classes)
    elif name.startswith("convnext"):
        # Sequential(LayerNorm2d, Flatten, Linear)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif name.startswith("swin"):
        in_f = model.head.in_features
        model.head = nn.Linear(in_f, num_classes)
    elif name.startswith("efficientnet") or name.startswith("regnet") or name.startswith("mobilenet"):
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
    elif name.startswith("vit") or name.startswith("maxvit"):
        in_f = model.heads.head.in_features
        model.heads.head = nn.Linear(in_f, num_classes)
    else:
        raise ValueError(f"不认识的 backbone: {name}")
    return model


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
                size: int | None = None) -> nn.Module:
    import torchvision.models as tvm

    if not hasattr(tvm, name):
        raise ValueError(f"torchvision 没有模型 {name}")
    weights = "DEFAULT" if pretrained else None
    model = getattr(tvm, name)(weights=weights)
    model = _replace_head(model, name, num_classes)
    # ViT / MaxViT 位置编码是固定尺寸的，必须插值到实际输入分辨率
    if size is not None and (name.startswith("vit") or name.startswith("maxvit")):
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


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             study_labels: np.ndarray, agg: str = "max") -> dict:
    model.eval()
    probs_chunks: list[np.ndarray] = []
    sidx_chunks: list[np.ndarray] = []

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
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

    llog("=" * 78)
    llog(f"RUN {args.run_id}    device={device}    seed={seed}")
    llog("=" * 78)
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
    ds = build_datasets(cache_dir, data_dir, args.data_split,
                        valid_official=bool(cfg.get("valid_official", False)), **ds_kwargs)
    tr, va = ds["train"], ds["valid"]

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
    # ---- study-level MIL ----
    # 普通训练：一个 batch = B 张图，图级监督
    # MIL 训练：一个 batch = S 个 study 的全部图，先按 study 聚合再算损失
    mil_on = bool(cfg.get("mil", False))
    mil_spb = int(cfg.get("mil_studies_per_batch", 16))
    mil_aux = float(cfg.get("mil_aux_weight", 0.5))
    mil_agg = str(cfg.get("mil_agg", "mean")).lower()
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
    if pretrained:
        llog("")
        llog("⚠️  pretrained=true：使用 ImageNet 预训练权重。")
        llog("    官方 FAQ 已确认允许：『可以用外部开源的预训练模型权重，不限制』。")
    if init_from:
        llog("")
        llog(f"⚠️  init_from = {init_from}（本地骨干权重，会覆盖上面的初始化）")

    model = build_model(name, NUM_CLASSES, pretrained,
                        size=int(ds["cache"].size)).to(device)

    # ---- 可选：从本地权重初始化骨干（如 torchxrayvision 胸片预训练）
    # config 里写 init_from: weights/xrv_densenet121_all.pth
    # 官方 FAQ：『可以用外部开源的预训练模型权重，不限制』，并点名 torchxrayvision。
    # 这里只换骨干，分类头仍是随机初始化的 10 类。
    if init_from:
        from pathlib import Path as _P
        init_path = _P(os.path.expandvars(str(init_from)))
        if not init_path.exists():
            raise FileNotFoundError(f"init_from 指向的权重不存在: {init_path}")
        _st = torch.load(init_path, map_location="cpu", weights_only=False)
        _sd = _st.get("model", _st) if isinstance(_st, dict) else _st
        _missing, _unexpected = model.load_state_dict(_sd, strict=False)
        _src = _st.get("xrv_weights") if isinstance(_st, dict) else None
        if _src:
            llog(f"    来源：torchxrayvision / {_src}（胸片预训练）")
        _bone_missing = [k for k in _missing if not k.startswith("classifier")]
        llog(f"    missing(骨干) = {_bone_missing or '无'}")
        llog(f"    missing(全部) = {list(_missing)}")
        llog(f"    unexpected    = {list(_unexpected) or '无'}")
        if _bone_missing:
            llog("    ⚠️ 骨干有未初始化参数，权重文件可能不匹配")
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
    best_metric = -1.0
    # SWA：默认关闭（swa_last_n=0），只有配置里显式写了才启用，
    # 保证不改变任何历史配置的行为。
    swa_last_n = int(cfg.get("swa_last_n", 0) or 0)
    swa_acc, swa_n = None, 0
    if swa_last_n > 0:
        llog(f"SWA 已开启：对末 {swa_last_n} 个 epoch 的权重做逐元素平均")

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

    head_prefix = ("head", "classifier", "fc")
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
                elif lam >= 1.0:
                    loss_gt = criterion(logits, y_a)
                else:
                    loss_gt = (lam * criterion(logits, y_a) +
                               (1.0 - lam) * criterion(logits, y_b))
                if teachers:
                    # teacher 吃同一个 x（含 mixup 之后的图像），
                    # 避免「缓存原图软标签」与实际输入不匹配
                    soft = teacher_soft_targets(teachers, x, distill_T)
                    loss_kd = F.binary_cross_entropy_with_logits(
                        logits / distill_T, soft) * (distill_T ** 2)
                    loss = (1.0 - distill_alpha) * loss_gt + distill_alpha * loss_kd
                else:
                    loss = loss_gt
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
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
                "model": model.state_dict(),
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
                "model": model.state_dict(),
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

    # ---- 收尾：用最优权重复评一次 ----
    ckpt = out_dir / "best.pth"
    final_ev = {"macro_auc": float("nan"), "macro_f1": float("nan"), "per_class_auc": {}}
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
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
    metrics = {
        "run_id": args.run_id,
        "git_commit": git_commit(),
        "config_md5": md5_file(cfg_path),
        "data_split_md5": md5_file(args.data_split),
        "macro_auc": final_ev["macro_auc"],
        "macro_f1": final_ev["macro_f1"],
        "per_class_auc": final_ev["per_class_auc"],
        "epochs": epochs,
        "minutes": round(minutes, 2),
        "model": name,
        "size": int(ds["cache"].size),
        "pretrained": pretrained,
        "loss": loss_name,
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
