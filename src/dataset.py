"""src/dataset.py — 从 npy 缓存读图，供训练与推理使用。

设计要点
--------
1. **只读 memory-map，不解码 JPEG。** 缓存里每张 384×384 uint8 只占 147 KB，
   读一张约 0.1 ms，8 个 worker 可喂到每秒数千张，GPU 不会再等数据。

2. **不做水平翻转。** 胸片的左右侧别是有意义的——心尖朝左、主动脉弓在左、
   肝脏在右。翻转等于教模型错误的空间先验。这是医学影像与自然图像增强的
   关键区别，别照搬 ImageNet 那套。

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
        for e in self.entries:
            self.by_split[e["split"]].append(e["i"])
            self.study_of[e["i"]] = e["study"]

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

def build_transform(train: bool, mean: float, std: float) -> T.Compose:
    """训练用轻度几何 + 亮度扰动；验证/测试只做归一化。

    刻意不加：水平翻转（左右侧别有临床意义）、重度裁剪（黑边已在缓存阶段裁掉，
    再裁会切掉肺尖）、Cutout/Erasing（多标签任务里可能抹掉唯一病灶证据）。
    """
    if not train:
        return T.Compose([T.ToDtype(torch.float32, scale=True),
                          T.Normalize(mean=[mean], std=[std])])
    return T.Compose([
        T.ToDtype(torch.float32, scale=True),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.2),
        T.Normalize(mean=[mean], std=[std]),
    ])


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
    """

    def __init__(self, cache: CXRCache, split: str,
                 label_map: dict[str, np.ndarray] | None = None,
                 study_filter: Iterable[str] | None = None,
                 train: bool = False, mean: float = 0.5, std: float = 0.25) -> None:
        super().__init__()
        self.cache = cache
        self.train = train
        self.tf = build_transform(train, mean, std)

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
        }


# --------------------------------------------------------------------------
# 便捷构造
# --------------------------------------------------------------------------

def build_datasets(cache_dir: str | Path, data_dir: str | Path,
                   folds_file: str | Path | None = None, fold: int = 0,
                   valid_official: bool = False,
                   mean_override: float | None = None,
                   std_override: float | None = None) -> dict:
    """构造 {train, valid} 两个数据集。

    valid_official=False（默认）：用 splits/cv5.json 的第 fold 折做验证
    valid_official=True ：用官方 valid 做验证，训练集用全部 train

    mean_override / std_override：覆盖缓存统计出来的归一化参数。
    为什么需要：外部预训练模型可能要求自己的输入口径。最典型的是
    torchxrayvision，它期望像素被映射到 [-1024, 1024]（等价于 mean=0.5,
    std=1/2048≈0.000488），而我们的默认口径是 mean≈0.5 / std≈0.25。
    喂错归一化会让预训练特征失效 —— 2026-10-23 复查发现，当年
    「胸部预训练只有 ±0.0025」的结论可能就是这么来的（不是权重没用，
    是输入口径不匹配）。BioViL 之所以有效（+0.0112），正因为它用标准 ImageNet 归一化。
    """
    cache = CXRCache(cache_dir)
    data_dir = Path(data_dir)

    train_map = load_label_map(data_dir / "cxr_first" / "train.csv")
    valid_map = load_label_map(data_dir / "cxr_first" / "valid.csv")

    if valid_official:
        mean, std = compute_stats(cache, "train")
        if mean_override is not None:
            mean = float(mean_override)
        if std_override is not None:
            std = float(std_override)
        return {
            "train": CXRDataset(cache, "train", train_map, None, True, mean, std),
            "valid": CXRDataset(cache, "valid", valid_map, None, False, mean, std),
            "cache": cache,
        }

    if not folds_file:
        raise ValueError("非官方验证模式需要提供 folds_file")
    folds = json.loads(Path(folds_file).read_text(encoding="utf-8"))["folds"]
    f = next(x for x in folds if x["fold"] == fold)
    mean, std = compute_stats(cache, "train")
    if mean_override is not None:
        mean = float(mean_override)
    if std_override is not None:
        std = float(std_override)
    return {
        "train": CXRDataset(cache, "train", train_map, f["train_studies"], True, mean, std),
        "valid": CXRDataset(cache, "train", train_map, f["val_studies"], False, mean, std),
        "cache": cache,
        "fold": fold,
    }
