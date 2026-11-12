"""src/dataset.py — 从 npy 缓存读图，供训练与推理使用。

设计要点
--------
1. **只读 memory-map，不解码 JPEG。** 缓存里每张 384×384 uint8 只占 147 KB，
   读一张约 0.1 ms，8 个 worker 可喂到每秒数千张，GPU 不会再等数据。

2. **水平翻转默认关闭，但可以开。** 2026-10-23 修正：原先这里写着"胸片
   左右侧别有临床意义，翻转等于教模型错误的空间先验"——**这个理由不成立**。
   只有当标签本身区分左/右时才需要担心翻转，而本任务的 10 个类别一个都不分
   左右（都是"是否存在"）。CheXNet 等主流 CXR 工作里唯一的几何增广就是随机
   水平翻转。现在由配置 `hflip` 控制，默认 0（保持历史行为，逐位可复现）。

3. **标签来自 CSV 而不是缓存。** 缓存只存像素；标签是 study 级、分号分隔的
   多标签串，解析后展开成 10 维二值向量。

4. **图级样本 + study 索引。** 训练按图；评测时先图级预测，再用 study_idx
   聚合到 study 级（提交是 study 级）。
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torchvision.transforms.v2 as T
from torch.utils.data import Dataset

NUM_CLASSES = 10


# --------------------------------------------------------------------------
# 标签
# --------------------------------------------------------------------------

def parse_labels(s: str) -> list[int]:
    """标签字段是分号分隔的多标签串，如 '7;6;9'。逗号是列分隔符，不能用。"""
    s = str(s).strip()
    if not s or s.lower() == "nan":
        return []
    return [int(p) for p in s.split(";") if p.strip().isdigit()]


def load_label_map(csv_path: str | Path) -> dict[str, np.ndarray]:
    """CSV -> {study_id: 10 维 float32 标签向量}"""
    import pandas as pd

    df = pd.read_csv(csv_path, dtype=str)
    if "Predict_class" not in df.columns:
        return {}
    out: dict[str, np.ndarray] = {}
    for study, group in df.groupby("Study_id", sort=False):
        vec = np.zeros(NUM_CLASSES, dtype=np.float32)
        for raw in group["Predict_class"]:
            for c in parse_labels(raw):
                if 1 <= c <= NUM_CLASSES:
                    vec[c - 1] = 1.0
        out[str(study)] = vec
    return out


# --------------------------------------------------------------------------
# 体位（老师方向 2：同一次会诊不同角度的融合）
# --------------------------------------------------------------------------

# 与官方 CSV 的 ViewPosition 取值一一对应。未知/缺失一律归 OTHER。
# 顺序不能随意改：它决定 one-hot 的列，改了就与历史 checkpoint 不兼容。
VIEW_NAMES = ("AP", "PA", "LATERAL", "LL", "OTHER")
VIEW_DIM = len(VIEW_NAMES)
_VIEW_INDEX = {n: i for i, n in enumerate(VIEW_NAMES)}


def load_view_map(csv_path: str | Path) -> dict[str, int]:
    """CSV -> {dicom_id: 体位索引 0..4}。

    为什么从 CSV 读而不是训练分类器猜：**test.csv 本身就带 ViewPosition 列**
    （已实测：AP / PA / LATERAL / LL）。这是官方白给的元数据，不是测试集推断，
    用它不违反任何规则，也省掉一次推断误差。
    """
    import pandas as pd

    df = pd.read_csv(csv_path, dtype=str)
    if "ViewPosition" not in df.columns or "Dicom_id" not in df.columns:
        return {}
    other = _VIEW_INDEX["OTHER"]
    return {str(d): _VIEW_INDEX.get(str(v).strip().upper(), other)
            for d, v in zip(df["Dicom_id"], df["ViewPosition"])}


# --------------------------------------------------------------------------
# 缓存
# --------------------------------------------------------------------------

class CXRCache:
    """npy 缓存 + 索引。

    ⚠️ images 是**惰性打开**的，不放在 __init__ 里。
    Windows 用 spawn 启动 DataLoader worker，Dataset（含本对象）会被 pickle
    传给子进程。np.memmap 参与序列化会直接报 `OSError: [Errno 22]`。
    改为每进程首次访问时各自 np.load，并在 __getstate__ 里丢弃句柄。
    """

    def __init__(self, cache_dir: str | Path) -> None:
        self.dir = Path(cache_dir)
        meta_p, idx_p, npy_p = (self.dir / "meta.json",
                                self.dir / "index.json",
                                self.dir / "images.npy")
        for p in (meta_p, idx_p, npy_p):
            if not p.exists():
                raise FileNotFoundError(f"缓存不完整，缺少 {p}")
        self.meta = json.loads(meta_p.read_text(encoding="utf-8"))
        self.entries: list[dict] = json.loads(idx_p.read_text(encoding="utf-8"))
        self.size = int(self.meta["size"])
        self.npy_path = str(npy_p)
        self.shape = (len(self.entries), self.size, self.size)
        self._mm = None
        if self.shape[0] != int(self.meta.get("n", self.shape[0])):
            raise ValueError("index.json 条目数与 meta.json 声明不一致")

        self.by_split: dict[str, list[int]] = defaultdict(list)
        self.study_of: dict[int, str] = {}
        self.dicom_of: dict[int, str] = {}
        for e in self.entries:
            self.by_split[e["split"]].append(e["i"])
            self.study_of[e["i"]] = e["study"]
            if e.get("dicom"):
                self.dicom_of[e["i"]] = str(e["dicom"])

    # ---- 惰性 memmap ----
    @property
    def images(self):
        if self._mm is None:
            self._mm = np.load(self.npy_path, mmap_mode="r")
        return self._mm

    def __getstate__(self):
        st = self.__dict__.copy()
        st["_mm"] = None          # 句柄不进子进程
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        self._mm = None

    def __len__(self) -> int:
        return len(self.entries)

    def image(self, i: int) -> np.ndarray:
        return np.asarray(self.images[i])


def compute_stats(cache: CXRCache, split: str = "train",
                  n_sample: int = 5000, seed: int = 0) -> tuple[float, float]:
    """在缓存上估计灰度均值/标准差。结果缓存到 cache 目录，避免重复计算。"""
    cache_p = cache.dir / f"stats_{split}.json"
    if cache_p.exists():
        d = json.loads(cache_p.read_text(encoding="utf-8"))
        return float(d["mean"]), float(d["std"])

    idxs = cache.by_split.get(split) or list(range(len(cache.entries)))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(idxs), size=min(n_sample, len(idxs)), replace=False)

    total = 0.0
    total_sq = 0.0
    count = 0
    for k in pick:
        a = cache.image(idxs[k]).astype(np.float64) / 255.0
        total += a.sum()
        total_sq += (a ** 2).sum()
        count += a.size
    mean = total / count
    var = max(total_sq / count - mean ** 2, 1e-8)
    std = float(np.sqrt(var))

    cache_p.write_text(json.dumps({"mean": round(mean, 6), "std": round(std, 6),
                                   "n_images": len(pick)}, indent=2), encoding="utf-8")
    return float(mean), float(std)


# --------------------------------------------------------------------------
# 增强
# --------------------------------------------------------------------------

def build_transform(train: bool, mean: float, std: float,
                    hflip: float = 0.0, scale_min: float = 0.9,
                    scale_max: float = 1.1, degrees: float = 10.0,
                    translate: float = 0.05,
                    rrc_min: float = 0.0, rrc_max: float = 1.0,
                    cutout: float = 0.0, cutout_scale: float = 0.10,
                    size: int | None = None) -> T.Compose:
    """训练用几何 + 亮度扰动；验证/测试只做归一化。

    2026-10-23 修订（批次 F）：**全部增广参数化，默认值 = 历史行为，逐位不变。**
    历史行为是 `hflip=0, scale 0.9~1.1, degrees=10, translate=0.05, 无 RRC, 无 cutout`，
    所以不写这些键的旧配置跑出来和以前完全一样。

    为什么开这些口子（三条外部独立评审 + 自己的曲线证据都指向同一处）：
      1. 训练曲线在 epoch 4~7 见顶后单调下滑 0.79→0.75，同配方拉到 25 轮也不回升
         —— 这是弱增强的签名：模型很快把 3 万张图（含标注噪声）记下来了。
      2. 原先这里写着「刻意不加水平翻转（左右侧别有临床意义）」。这个理由不成立：
         10 个类别没有一个区分左右，CheXNet 唯一用的几何增广就是随机水平翻转。
      3. 只有 2 个干预在我们的数据上显著超过噪声（BioViL 初始化 +0.0112、
         蒸馏 +0.010~0.014），说明同一份数据还有空间，空间在配方里。

    顺序为什么是这样：
        转 float → [翻转] → [RRC] → Affine → Blur → Normalize → [Cutout]
      · Cutout 放 Normalize 之后、且填 0：归一化后 0 就是数据集均值（中性灰），
        不会造出黑边这种训练/推理都不存在的强边缘。
      · RRC 在 Affine 之前，避免"先旋转再裁"造成的双重重采样。

    参数
    ----
    hflip        : 水平翻转概率，0 = 关（历史行为）
    scale_min/max: RandomAffine 的缩放区间
    rrc_min/max  : RandomResizedCrop 的 scale 区间；rrc_min<=0 表示不用 RRC
    cutout       : RandomErasing 概率，0 = 关
    cutout_scale : 擦除面积占全图比例的上限
    size         : 缓存边长。只有开 RRC 时必须给（RRC 需要知道目标尺寸）
    """
    if not train:
        return T.Compose([T.ToDtype(torch.float32, scale=True),
                          T.Normalize(mean=[mean], std=[std])])
    ops: list = [T.ToDtype(torch.float32, scale=True)]
    if hflip > 0:
        ops.append(T.RandomHorizontalFlip(p=float(hflip)))
    if rrc_min > 0:
        if not size:
            raise ValueError("开了 rrc_min>0 就必须给 size（缓存边长），"
                             "否则 RandomResizedCrop 不知道目标尺寸")
        # 胸片是竖幅、病灶常贴边：ratio 收窄到 0.9~1.1、scale 下限不低于 0.7，
        # 免得"补齐增强"变成"把病灶裁掉"。
        ops.append(T.RandomResizedCrop(
            size=(int(size), int(size)),
            scale=(float(rrc_min), float(rrc_max)),
            ratio=(0.9, 1.1), antialias=True))
    ops.append(T.RandomAffine(degrees=float(degrees),
                              translate=(float(translate), float(translate)),
                              scale=(float(scale_min), float(scale_max))))
    ops.append(T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.2))
    ops.append(T.Normalize(mean=[mean], std=[std]))
    if cutout > 0:
        ops.append(T.RandomErasing(p=float(cutout),
                                   scale=(0.02, float(cutout_scale)),
                                   ratio=(0.5, 2.0), value=0.0))
    return T.Compose(ops)


def random_brightness_contrast(x: torch.Tensor,
                               b: float = 0.1, c: float = 0.1) -> torch.Tensor:
    """在归一化之后做亮度/对比度扰动（单通道安全）。"""
    fb = 1.0 + (torch.rand(1).item() * 2 - 1) * b
    fc = 1.0 + (torch.rand(1).item() * 2 - 1) * c
    m = x.mean()
    return ((x - m) * fc + m) * fb


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------

class CXRDataset(Dataset):
    """图级数据集。

    返回 dict：
        image       (1, S, S) float32 已归一化
        label       (10,)     float32 多标签二值
        idx         缓存下标（便于回溯）
        study_idx   压缩后的 study 序号（评测时按此聚合）
        view        标量 int64，体位索引 0..4（见 VIEW_NAMES）
        study_w     标量 float32，study 等权系数 1/n_img（已归一化到均值 1）
    """

    def __init__(self, cache: CXRCache, split: str,
                 label_map: dict[str, np.ndarray] | None = None,
                 study_filter: Iterable[str] | None = None,
                 train: bool = False, mean: float = 0.5, std: float = 0.25,
                 aug: dict | None = None,
                 view_map: dict[str, int] | None = None) -> None:
        super().__init__()
        self.cache = cache
        self.train = train
        aug = dict(aug or {})
        # 白名单：只接受 build_transform 认识的键，拼错名字要炸而不是静默忽略
        # （历史上吃过一次「配置键写错、训练脚本当不存在、白烧 3 小时卡」）
        allowed = {"hflip", "scale_min", "scale_max", "degrees", "translate",
                   "rrc_min", "rrc_max", "cutout", "cutout_scale"}
        unknown = set(aug) - allowed
        if unknown:
            raise ValueError(f"aug 里有 build_transform 不认识的键: {sorted(unknown)}"
                             f"（允许: {sorted(allowed)}）")
        self.aug = aug
        self.tf = build_transform(train, mean, std, size=int(cache.size), **aug)

        idxs = cache.by_split.get(split, [])
        if not idxs:
            raise ValueError(f"缓存中没有 split={split} 的数据")

        if study_filter is not None:
            keep = set(study_filter)
            idxs = [i for i in idxs if cache.study_of[i] in keep]
            if not idxs:
                raise ValueError(f"study_filter 过滤后 {split} 为空")

        self.indices: list[int] = list(idxs)

        # study -> 压缩序号
        studies = sorted({cache.study_of[i] for i in self.indices})
        self.study_list = studies
        s2i = {s: k for k, s in enumerate(studies)}
        self.study_idx = [s2i[cache.study_of[i]] for i in self.indices]

        # ---- study 等权（老师方向 2 的另一半）----
        # 训练按「图」采样，而一个 2 图 study 的样本数是 1 图 study 的两倍
        # ⇒ 多图 study 拿到 2 倍梯度权重，单图 study 被系统性欠采样。
        # 实测：train 有 54.0% 的 study 是 2 图以上，这不是小数。
        # 这里给每张图一个 1/n_img 的权重（再归一化到均值 1，保持 loss 尺度不变），
        # 使每个 study 对梯度贡献相等 —— 与「每个 study 一票」的评测口径对齐。
        _sidx = np.asarray(self.study_idx, dtype=np.int64)
        _cnt = np.bincount(_sidx, minlength=len(self.study_list)).astype(np.float64)
        _w = 1.0 / _cnt[_sidx]
        self.study_w = (_w / _w.mean()).astype(np.float32)

        # ---- 体位索引 ----
        other = _VIEW_INDEX["OTHER"]
        if view_map:
            self.views = np.asarray(
                [view_map.get(cache.dicom_of.get(i, ""), other) for i in self.indices],
                dtype=np.int64)
            self.n_view_missing = int(sum(
                1 for i in self.indices if cache.dicom_of.get(i, "") not in view_map))
        else:
            self.views = np.full(len(self.indices), other, dtype=np.int64)
            self.n_view_missing = len(self.indices)

        # 标签
        if label_map:
            zeros = np.zeros(NUM_CLASSES, dtype=np.float32)
            self.labels = np.stack([
                label_map.get(cache.study_of[i], zeros) for i in self.indices])
            missing = sum(1 for i in self.indices if cache.study_of[i] not in label_map)
            if missing:
                raise ValueError(f"{missing} 个 study 在标签表里找不到")
        else:
            self.labels = np.zeros((len(self.indices), NUM_CLASSES), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int) -> dict:
        i = self.indices[k]
        # .copy()：memmap 切片是只读视图，torch.from_numpy 会告警
        # 「non-writable tensor」并带来未定义行为风险。每张 147 KB，
        # 拷贝成本远低于风险。
        img = torch.from_numpy(self.cache.image(i).copy()).unsqueeze(0)   # (1,S,S) uint8
        img = self.tf(img)
        if self.train:
            img = random_brightness_contrast(img)
        return {
            "image": img,
            "label": torch.from_numpy(self.labels[k].copy()),
            "idx": i,
            "study_idx": self.study_idx[k],
            "view": int(self.views[k]),
            "study_w": float(self.study_w[k]),
        }


# --------------------------------------------------------------------------
# 训练集合并（官方训练集 ∪ 官方验证集）
# --------------------------------------------------------------------------

class MergedDataset(Dataset):
    """把多个 CXRDataset 合成一个训练集，供「并入官方验证集」用（规则第 3 条）。

    为什么不直接用 torch.utils.data.ConcatDataset：
    训练脚本读的是 CXRDataset 自己的 `study_idx / study_w / labels / views`
    （study 等权、体位统计、正例计数都靠它们），ConcatDataset 只给 __getitem__，
    那几个属性全丢 —— 会静默训出一个 study 不等权的模型。

    合并规则：
      * indices / labels / views 直接拼；
      * study_idx 按各段 study 数**递增偏移**（前提是各段 study 集合不相交；
        官方 train 与 valid 的受试者本来就不重叠，这里仍显式断言）；
      * study_w 拼完后**重新归一化到均值 1**，否则段与段之间 study 权重尺度不一致；
      * __getitem__ 原样转发，返回结构不变。
    """

    def __init__(self, parts: list) -> None:
        super().__init__()
        if not parts:
            raise ValueError("MergedDataset 至少需要一段")
        self.parts = list(parts)
        self.cache = parts[0].cache
        self.train = parts[0].train

        seen: set[str] = set()
        for p in parts:
            dup = seen & set(p.study_list)
            if dup:
                raise ValueError(
                    f"两段数据有重复 study，合并会重复计数：{sorted(dup)[:3]}…")
            seen |= set(p.study_list)

        self.indices: list[int] = []
        self.labels = None
        self.views = None
        self.n_view_missing = 0
        self.study_list: list[str] = []
        idx_chunks = []
        offset = 0
        for p in parts:
            self.indices.extend(p.indices)
            idx_chunks.append(np.asarray(p.study_idx, dtype=np.int64) + offset)
            offset += len(p.study_list)
            self.study_list.extend(p.study_list)
            self.n_view_missing += int(p.n_view_missing)
            self.labels = (p.labels if self.labels is None
                           else np.concatenate([self.labels, p.labels]))
            self.views = (p.views if self.views is None
                          else np.concatenate([self.views, p.views]))
        self.study_idx = np.concatenate(idx_chunks).astype(np.int64).tolist()
        # study 等权权重**必须重算**，不能把各段各自归一化的 study_w 拼起来：
        # 每段内部的 study_w 都归一化到「本段均值 1」，两段尺度不一样，直接拼会让
        # 段与段之间 study 的梯度贡献不同（单测实测差 0.25，等于差 17%）——
        # 这正是这个类要修掉的静默偏差。
        _sidx = np.asarray(self.study_idx, dtype=np.int64)
        _cnt = np.bincount(_sidx, minlength=len(self.study_list)).astype(np.float64)
        _w = 1.0 / _cnt[_sidx]
        self.study_w = (_w / _w.mean()).astype(np.float32)
        self._borders = np.cumsum([0] + [len(p) for p in parts])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int) -> dict:
        j = int(np.searchsorted(self._borders, k, side="right") - 1)
        return self.parts[j][k - int(self._borders[j])]


# --------------------------------------------------------------------------
# 便捷构造
# --------------------------------------------------------------------------

def build_datasets(cache_dir: str | Path, data_dir: str | Path,
                   folds_file: str | Path | None = None, fold: int = 0,
                   valid_official: bool = False,
                   mean_override: float | None = None,
                   std_override: float | None = None,
                   aug: dict | None = None,
                   with_view: bool = True,
                   add_valid_to_train: bool = False) -> dict:
    """构造 {train, valid} 两个数据集。

    valid_official=False（默认）：用 splits/cv5.json 的第 fold 折做验证
    valid_official=True ：用官方 valid 做验证，训练集用全部 train
    add_valid_to_train=True：**训练集 = 官方 train ∪ 官方 valid**，监控集换成
        splits/cv5.json 第 fold 折（默认 fold0）在 train 内部的那一段。
        依据：《规则》第 3 条允许验证集参与训练，但一经并入不得再用于早停、
        checkpoint 选择或任何阈值/超参调整 —— 所以这里把监控集从官方 valid
        换成 train 内部的折，**训练脚本无论如何都碰不到官方 valid**。

    mean_override / std_override：覆盖缓存统计出来的归一化参数。
    为什么需要：外部预训练模型可能要求自己的输入口径。最典型的是
    torchxrayvision，它期望像素被映射到 [-1024, 1024]（等价于 mean=0.5,
    std=1/2048≈0.000488），而我们的默认口径是 mean≈0.5 / std≈0.25。
    喂错归一化会让预训练特征失效 —— 2026-10-23 复查发现，当年
    「胸部预训练只有 ±0.0025」的结论可能就是这么来的（不是权重没用，
    是输入口径不匹配）。BioViL 之所以有效（+0.0112），正因为它用标准 ImageNet 归一化。

    aug：训练期增广参数，只作用于 train，valid 永远是"只归一化"。
    键白名单见 CXRDataset.__init__。不传 = 历史行为（无翻转、无 RRC、无 cutout）。

    with_view：是否从 CSV 读 ViewPosition 并附到每个样本上（默认 True）。
    只影响 CXRDataset.views 的填充；训练是否真的用它由配置里的 view_dim 决定。
    """
    cache = CXRCache(cache_dir)
    data_dir = Path(data_dir)

    train_csv = data_dir / "cxr_first" / "train.csv"
    valid_csv = data_dir / "cxr_first" / "valid.csv"
    train_map = load_label_map(train_csv)
    valid_map = load_label_map(valid_csv)
    train_view = load_view_map(train_csv) if with_view else {}
    valid_view = load_view_map(valid_csv) if with_view else {}

    if valid_official:
        mean, std = compute_stats(cache, "train")
        if mean_override is not None:
            mean = float(mean_override)
        if std_override is not None:
            std = float(std_override)
        return {
            "train": CXRDataset(cache, "train", train_map, None, True, mean, std,
                                aug, train_view),
            "valid": CXRDataset(cache, "valid", valid_map, None, False, mean, std,
                                None, valid_view),
            "cache": cache,
        }

    if not folds_file:
        raise ValueError("非官方验证模式需要提供 folds_file")
    folds = json.loads(Path(folds_file).read_text(encoding="utf-8"))["folds"]

    if add_valid_to_train:
        mean, std = compute_stats(cache, "train")
        if mean_override is not None:
            mean = float(mean_override)
        if std_override is not None:
            std = float(std_override)
        f = next(x for x in folds if x["fold"] == fold)
        tr_main = CXRDataset(cache, "train", train_map, None, True,
                             mean, std, aug, train_view)
        tr_add = CXRDataset(cache, "valid", valid_map, None, True,
                            mean, std, aug, valid_view)
        va = CXRDataset(cache, "train", train_map, f["val_studies"], False,
                        mean, std, None, train_view)
        # ⚠️ 这里返回的 va 是 train 内部的 fold 折，而它**就在 tr_main 里**
        # （训练集用 train 全量）。所以这个 valid 是**泄漏的**，只能当日志看，
        # 绝不能用来选 best.pth / 早停 / 调参 —— 那样等于把训练集当验证集。
        # 本轮训练脚本一率取**最后一轮**的 epoch_N.pth，不取 best.pth。
        return {
            "train": MergedDataset([tr_main, tr_add]),
            "valid": va,
            "monitor_leaky": True,
            "cache": cache,
            "fold": fold,
            "add_valid_to_train": True,
            "added_studies": len(tr_add.study_list),
            "added_images": len(tr_add),
        }
    f = next(x for x in folds if x["fold"] == fold)
    mean, std = compute_stats(cache, "train")
    if mean_override is not None:
        mean = float(mean_override)
    if std_override is not None:
        std = float(std_override)
    # 注意：fold 模式下 valid 来自 train.csv，所以两张表都用 train_view
    return {
        "train": CXRDataset(cache, "train", train_map, f["train_studies"], True,
                            mean, std, aug, train_view),
        "valid": CXRDataset(cache, "train", train_map, f["val_studies"], False,
                            mean, std, None, train_view),
        "cache": cache,
        "fold": fold,
    }
