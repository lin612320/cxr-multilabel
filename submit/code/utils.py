#!/usr/bin/env python3
"""code/utils.py — 预处理、权重装载、study 聚合与 CSV 读写。

`predict.py` 和 `cost.py` **都从这里拿推理逻辑**，不存在第二条推理路径。
这是官方第 7 条的硬要求（cost.py 必须 import 并调用与 predict.py 相同的
推理/加载逻辑），所以这个文件里不允许出现「只在计费时走」的分支。

预处理为什么必须逐位复刻 make_cache.py
--------------------------------------
训练用的 npy 缓存是这样生成的（scripts/make_cache.py）：

    灰度读 JPEG → 裁四边整行/整列全黑硬补边 → LANCZOS 直接拉伸到 size×size
    → uint8 存盘；训练时再 /255 并按 train 统计量归一化

推理侧如果少一步或者换了插值方式，输入分布就会和训练时不同 —— 这类错
不会报错，只会让分数安静地掉。所以这里把常量（DARK / CROP_CAP_FRAC /
MIN_SIDE）和调用顺序全部照搬，并保留 `reducing_gap=2.0`。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

# ---- 与 scripts/make_cache.py 逐字一致的裁边常量 ----
DARK = 12              # 像素值 <= 此值视为黑
CROP_CAP_FRAC = 0.15   # 单边最多裁掉短边的 15%（保护影像自身暗边）
MIN_SIDE = 32          # 裁完小于此值就放弃裁剪

NUM_CLASSES = 10
PROB_DECIMALS = 6
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

BASE_COLUMNS = ["Subject_id", "Study_id", "Predict_class", "Probability"]

# --------------------------------------------------------------------------
# 最终集成：每类用哪几个成员
# --------------------------------------------------------------------------
# 来源：ops/perclass_x5p.json（X5P = 线上 77.32 那一件，提交记录 37766，
# submission.csv sha256 3332f14b8c9717068a6586a39ae91d72957c00241651f13309041883246d68eb）。
# 逐类独立选子集是合法的：官方 AUC 是「逐类算完再平均」，所以每一类都可以
# 有自己的一组模型；约束只有「部署并集 ≤ 500MB」这一条。
#
# 体积口径（2026-11-12 更正，规则第 8 条按**解压后实际加载的文件字节**算）：
#   5 成员 fp32 磁盘字节合计 852.66 MB —— ❌ 超 500 MB；
#   交付包内放的是 **fp16 存储副本**（每成员 tensor 转 half 后重存），
#   合计 426.33 MB ✅；加载时 load_state_dict 自动升回 fp32 计算。
#   历史上的「406.34 MiB / 479.11 MB」都是 **按参数量 × 2 折算的估算值**，
#   与磁盘真实字节不是一回事 —— 不再用那个口径自评。
#
# 分数记录（线上展示分，均为实测）：7 员 78.06（149–165 ms，认定不了）、
#   X5P 5 员 77.32（83.49 ms ✅）、X6 4 员 77.14（88.73 ms ✅）。
# 改本表必须同步 ops/perclass_x5p.json 与 tests/test_submit_perclass.py。
#
# 2026-11-12：本表已从「77.51/77.71 的 7 成员」整表换成交付件 X5P 的 5 成员。
# 旧表留着只会让「主办方不带 --per-class-json 跑一次」直接得到另一份件 —— 必须换。
PER_CLASS_MEMBERS: dict[str, list[str]] = {
    "c1": ["k01_convnext_t_320_e25_s7_full",
           "k04_convnext_s_320_e25_s42_full",
           "t02_efficientnetv2s_full_e8_grouped_hflip_s7"],
    "c2": ["k01_convnext_t_320_e25_s7_full",
           "t02_efficientnetv2s_full_e8_grouped_hflip_s7"],
    "c3": ["k01_convnext_t_320_e25_s7_full",
           "k04_convnext_s_320_e25_s42_full",
           "t02_efficientnetv2s_full_e8_grouped_hflip_s7"],
    "c4": ["k04_convnext_s_320_e25_s42_full",
           "t02_efficientnetv2s_full_e8_grouped_hflip_s7",
           "w02_convnextbase_full_e10_grouped_hflip_s7"],
    "c5": ["k04_convnext_s_320_e25_s42_full",
           "w02_convnextbase_full_e10_grouped_hflip_s7"],
    "c6": ["k04_convnext_s_320_e25_s42_full",
           "w02_convnextbase_full_e10_grouped_hflip_s7"],
    "c7": ["k04_convnext_s_320_e25_s42_full",
           "m02_convnext_t_ssl_320_e10_s42_full",
           "t02_efficientnetv2s_full_e8_grouped_hflip_s7",
           "w02_convnextbase_full_e10_grouped_hflip_s7"],
    "c8": ["m02_convnext_t_ssl_320_e10_s42_full",
           "t02_efficientnetv2s_full_e8_grouped_hflip_s7",
           "w02_convnextbase_full_e10_grouped_hflip_s7"],
    "c9": ["k04_convnext_s_320_e25_s42_full",
           "m02_convnext_t_ssl_320_e10_s42_full",
           "w02_convnextbase_full_e10_grouped_hflip_s7"],
    "c10": ["k01_convnext_t_320_e25_s7_full",
            "k04_convnext_s_320_e25_s42_full",
            "m02_convnext_t_ssl_320_e10_s42_full",
            "t02_efficientnetv2s_full_e8_grouped_hflip_s7",
            "w02_convnextbase_full_e10_grouped_hflip_s7"],
}


def union_members(per_class: dict[str, list[str]] | None = None) -> list[str]:
    """要部署的成员并集（排序后固定顺序，保证任何机器上顺序一致）。"""
    sel = per_class or PER_CLASS_MEMBERS
    out: set[str] = set()
    for v in sel.values():
        out.update(v)
    return sorted(out)


def restrict_per_class(members: list[str],
                       per_class: dict[str, list[str]] | None = None
                       ) -> dict[str, list[str]]:
    """把逐类成员表裁剪成「只用这批成员」。

    存在的意义：冒烟测试和单模型计时只想加载 1~2 个成员，但融合逻辑不能因此
    变成另一套实现。把成员表裁一裁继续走 `fuse_per_class`，融合代码就只有一份。

    某一类在这批成员里一个都不剩时**报错而不是跳过** —— 静默跳过会让那个类的
    概率变成 0，写出来的 csv 仍然格式合法，是最难发现的一类错。
    """
    sel = per_class or PER_CLASS_MEMBERS
    avail = set(members)
    out: dict[str, list[str]] = {}
    for k, v in sel.items():
        keep = [m for m in v if m in avail]
        if not keep:
            raise KeyError(f"{k} 在这批成员里一个都没有（可用: {sorted(avail)}）")
        out[k] = keep
    return out


# --------------------------------------------------------------------------
# 日志
# --------------------------------------------------------------------------

def log(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = getattr(__import__("sys").stdout, "encoding", None) or "utf-8"
        print(msg.encode(enc, "replace").decode(enc, "replace"), flush=True)


# --------------------------------------------------------------------------
# 预处理（与 make_cache.py 等价）
# --------------------------------------------------------------------------

def _run_len(mask: np.ndarray) -> int:
    """从头开始连续为 True 的长度。"""
    if not mask.any():
        return 0
    idx = int(np.argmin(mask))       # 第一个 False 的位置；全 True 时为 0
    return idx if not mask[idx] else int(mask.size)


def crop_black(arr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """裁掉四边连续全黑的边带，返回 (裁剪后图像, (top,bottom,left,right))。"""
    h, w = arr.shape
    d = arr <= DARK
    top = _run_len(d.all(axis=1))
    bottom = _run_len(d.all(axis=1)[::-1])
    left = _run_len(d.all(axis=0))
    right = _run_len(d.all(axis=0)[::-1])

    cap = int(min(h, w) * CROP_CAP_FRAC)
    top, bottom, left, right = (min(x, cap) for x in (top, bottom, left, right))

    if h - top - bottom < MIN_SIDE or w - left - right < MIN_SIDE:
        return arr, (0, 0, 0, 0)     # 安全阀：裁过头就放弃
    return arr[top:h - bottom, left:w - right], (top, bottom, left, right)


def load_gray(path: str | Path, draft_size: int | None = None) -> np.ndarray:
    """读成 uint8 单通道。官方图本就是 8-bit 单通道 SOF0，convert('L') 是恒等。

    `draft_size` 不为 None 时，先让 JPEG **按 1/4 尺度解码**（PIL 的 `draft`），再 convert('L')。
    为什么合规：这是对**每张图独立、确定性的解码参数**，不涉及任何测试集统计量、
    不跨样本自适应、也没有可学习参数 —— 规则第 6 条明确允许「对每张测试图独立、确定性的
    预处理」。它省掉的是把 2560 级长边的图全解码出来再缩到 320 的那部分无用功。

    实测（2026-11-07，官方示例包 18 张，桌面 CPU 单线程）：
        open → convert('L')          30.64 ms/张
        draft('L',(320,320)) → 转换   16.37 ms/张   ← 省 14.3 ms
    ⚠️ 代价是解码尺度不同 ⇒ 概率会有微小变化。**默认关闭**（None），
    要用必须先做「与全解码逐格比对、4 位小数一致」的验证，见 ops/run_emit_34.sh。
    """
    with Image.open(path) as im:
        if draft_size:
            im.draft("L", (int(draft_size), int(draft_size)))
        return np.asarray(im.convert("L"))


def preprocess_array(arr: np.ndarray, size: int) -> np.ndarray:
    """uint8 灰度 → 裁黑边 → LANCZOS 直接拉伸到 size×size。返回 uint8。"""
    cropped, _ = crop_black(arr)
    return np.asarray(Image.fromarray(cropped).resize(
        (int(size), int(size)), Image.LANCZOS, reducing_gap=2.0))


def to_tensor_chw(img_u8: np.ndarray, mean: float, std: float):
    """uint8 (S,S) → float32 (3,S,S)，与训练期 Transform 逐位等价。

    单通道时 repeat 成三通道（torchvision backbone 的 conv1 都是 3 通道入口）。
    """
    import torch

    # .copy()：调用方可能传进来只读视图（np.memmap 切片、frombuffer 结果），
    # torch.from_numpy 遇到不可写数组会出 UserWarning 并有未定义行为风险。
    # 一张 320×320 只 102 KB，拷贝成本远低于风险。
    x = torch.from_numpy(np.ascontiguousarray(img_u8).copy()).unsqueeze(0)  # (1,S,S) uint8
    x = x.to(torch.float32).div_(255.0)
    x = x.sub_(mean).div_(std)
    return x.repeat(3, 1, 1)


# --------------------------------------------------------------------------
# 索引 / CSV
# --------------------------------------------------------------------------

def read_meta_csv(path: str | Path) -> list[dict]:
    """读官方 test.csv（Dicom_id, Subject_id, Study_id, ViewPosition, ...）。

    只取需要的四列，其余原样保留在 dict 里 —— 主办方给的表字段可能有增减，
    硬要求列数会因为多一列就崩。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"元数据表不存在: {path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        rdr = csv.DictReader(fh)
        need = {"Dicom_id", "Study_id"}
        miss = need - set(rdr.fieldnames or [])
        if miss:
            raise ValueError(f"{path} 缺少必需列 {sorted(miss)}，"
                             f"实际列 {rdr.fieldnames}")
        return [dict(r) for r in rdr]


def index_images(data_root: str | Path) -> dict[str, Path]:
    """Dicom_id → 图片路径。递归扫描，键取文件名去掉扩展名。"""
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"图片目录不存在: {root}")
    out: dict[str, Path] = {}
    dup: list[str] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            k = p.stem
            if k in out:
                dup.append(k)
            out[k] = p
    if dup:
        # 同名不同路径会静默错配 —— 宁可停下
        raise RuntimeError(f"{len(dup)} 个 Dicom_id 在目录里重复，例如 {dup[:3]}")
    if not out:
        raise RuntimeError(f"{root} 下没有找到任何图片（后缀 {IMG_EXTS}）")
    return out


def locate_layouts(data_root: str | Path) -> tuple[Path, Path]:
    """在数据根下定位 (test.csv, 图片目录)。

    兼容三种摆放，因为主办方打包方式我们控制不了：
        <root>/test.csv + <root>/test/
        <root>/cxr_first/test.csv + <root>/cxr_first/test/
        <root>/test.csv + <root>/   （图直接摊在根下）
    """
    root = Path(data_root)
    cands = [root, root / "cxr_first", root / "test", root / "cxr_first" / "test"]
    for c in cands:
        csv_p = c / "test.csv"
        if csv_p.exists():
            img_dirs = [c / "test", c]
            for d in img_dirs:
                if d.exists() and any(d.rglob("*")):
                    return csv_p, d
            return csv_p, c
    raise FileNotFoundError(
        f"在 {root} 下找不到 test.csv（找过: "
        + ", ".join(str(c) for c in cands) + "）")


def write_submission_csv(path: str | Path, study_ids: list[str],
                         study_subjects: list[str], probs: np.ndarray) -> Path:
    """按官方格式写 csv：每个 study 固定 10 行。

    格式与工程里 `src/submission.py:write_submission` 逐字节一致
    （utf-8 无 BOM、\\n 换行、6 位小数），这样历史被接受的版本可以直接对上。
    """
    path = Path(path)
    probs = np.asarray(probs, dtype=np.float64)
    n = len(study_ids)
    if probs.shape != (n, NUM_CLASSES):
        raise ValueError(f"probs 形状 {probs.shape} 与 study 数 {n} 不符")
    if len(study_subjects) != n:
        raise ValueError("study_subjects 长度与 study_ids 不符")
    if not np.isfinite(probs).all():
        raise ValueError("probs 含 NaN/Inf —— 拒绝写出")

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(BASE_COLUMNS)
        for k in range(n):
            for c in range(NUM_CLASSES):
                w.writerow([study_subjects[k], study_ids[k], c + 1,
                            f"{probs[k, c]:.{PROB_DECIMALS}f}"])
    return path


def read_submission_csv(path: str | Path) -> tuple[list[str], np.ndarray]:
    """读回提交文件 → (study_ids, (N,10) 概率)。用于复现校验。"""
    path = Path(path)
    order: list[str] = []
    rows: list[list[float]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        rdr = csv.DictReader(fh)
        cols = rdr.fieldnames or []
        if cols[:4] != BASE_COLUMNS:
            raise ValueError(f"表头前四列应为 {BASE_COLUMNS}，实际 {cols[:4]}")
        for r in rdr:
            sid = str(r["Study_id"])
            c = int(r["Predict_class"])
            if sid not in order:
                order.append(sid)
                rows.append([float("nan")] * NUM_CLASSES)
            rows[order.index(sid)][c - 1] = float(r["Probability"])
    return order, np.asarray(rows, dtype=np.float64)


# --------------------------------------------------------------------------
# study 聚合
# --------------------------------------------------------------------------

def agg_study_mean(img_probs: np.ndarray, study_idx: np.ndarray,
                   n_study: int) -> np.ndarray:
    """图级 → study 级，study 内取**算术平均**。

    为什么是 mean 不是 max：全流程（缓存收集、离线搜组合、写 CSV）一直是 mean，
    max 在这份数据上实测 −0.0564。聚合口径一变，离线分数和提交就对不上了。
    """
    acc = np.zeros((n_study, NUM_CLASSES), dtype=np.float64)
    np.add.at(acc, np.asarray(study_idx, dtype=np.int64),
              np.asarray(img_probs, dtype=np.float64))
    cnt = np.bincount(np.asarray(study_idx, dtype=np.int64), minlength=n_study)
    return (acc / np.maximum(cnt, 1)[:, None]).astype(np.float64)


def fuse_per_class(member_study_probs: dict[str, np.ndarray],
                   per_class: dict[str, list[str]] | None = None) -> np.ndarray:
    """逐类按各自的成员子集平均。"""
    sel = per_class or PER_CLASS_MEMBERS
    names = sorted(member_study_probs)
    n = member_study_probs[names[0]].shape[0]
    out = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    for ci in range(NUM_CLASSES):
        key = f"c{ci + 1}"
        members = sel[key]
        missing = [m for m in members if m not in member_study_probs]
        if missing:
            raise KeyError(f"{key} 需要的成员没算出来: {missing}")
        out[:, ci] = np.mean([member_study_probs[m][:, ci] for m in members], axis=0)
    return out


def agg_study_mean_max(img_probs: np.ndarray, study_idx: np.ndarray,
                       n_study: int) -> tuple[np.ndarray, np.ndarray]:
    """图级 → study 级，同时给出 **mean 和 max** 两列。

    为什么要有 max：线上 77.90 那件的配方是 `0.65·mean + 0.35·max`
    （口径见 ops/agg_nested.py: member_form_stats 与 class_columns:90 ——
    在「成员等权之后」这一层混合，不是在成员之间混）。
    只算 mean 就复现不出 77.90，所以一次把两列都算出来。
    """
    sidx = np.asarray(study_idx, dtype=np.int64)
    p = np.asarray(img_probs, dtype=np.float64)
    acc = np.zeros((n_study, NUM_CLASSES), dtype=np.float64)
    np.add.at(acc, sidx, p)
    cnt = np.bincount(sidx, minlength=n_study)
    mean = (acc / np.maximum(cnt, 1)[:, None]).astype(np.float64)
    mx = np.zeros((n_study, NUM_CLASSES), dtype=np.float64)
    np.maximum.at(mx, sidx, p)
    return mean, mx


def fuse_per_class_blend(member_mean: dict[str, np.ndarray],
                         member_max: dict[str, np.ndarray],
                         per_class: dict[str, list[str]] | None = None,
                         w: float = 1.0) -> np.ndarray:
    """逐类融合后，在「成员等权 mean 列」与「成员等权 max 列」之间混合。

        p = w · mean_col + (1−w) · max_col

    w = 1.0 ⇒ 现役生产口径（纯 mean），逐位不变。
    w = 0.65 ⇒ 线上 77.90 那件的配方。
    """
    mean_col = fuse_per_class(member_mean, per_class)
    if w >= 1.0:
        return mean_col
    max_col = fuse_per_class(member_max, per_class)
    return (w * mean_col + (1.0 - w) * max_col).astype(np.float64)


def smooth_by_subject(probs: np.ndarray, subjects: list[str] | np.ndarray,
                      alpha: float = 1.0) -> np.ndarray:
    """同一患者的多张测试图做确定性加权平均（含自身）。

        p' = α·p + (1−α)·该患者所有 study 的均值

    合规依据：补充说明七(一) —— 固定 α、不拟合参数、不计算也不利用测试集统计量、
    不用标签，性质等同 TTA / 集成，属允许的推理后处理。
    ⚠️ α 必须在**验证集并入训练之前**定死（规则第3条），且写死在代码里。
    ⚠️ 患者分组只来自官方 test.csv 的 Subject_id，不来自任何统计推断。
    """
    if alpha >= 1.0:
        return probs
    subj = np.asarray(subjects)
    out = np.array(probs, dtype=np.float64, copy=True)
    for s in np.unique(subj):
        idx = np.where(subj == s)[0]
        if len(idx) <= 1:
            continue                       # 单 study 患者：组均值就是自身，跳过
        grp = out[idx].mean(axis=0)        # 组均值（含自身，生产口径）
        out[idx] = alpha * probs[idx] + (1.0 - alpha) * grp
    return out


def postprocess_study(img_probs: dict[str, np.ndarray], study_idx: np.ndarray,
                      n_study: int, per_class: dict[str, list[str]] | None,
                      subjects: list[str] | np.ndarray,
                      w: float = 1.0, alpha: float = 1.0,
                      best: dict[str, str] | None = None,
                      beta: float = 0.0) -> np.ndarray:
    """出件的唯一后处理入口：图级概率 → 最终 study×10 概率。

    顺序固定：① 图→study（mean / max 各一列）② 逐类融合 + blend
             ③ β 偏向该类最强成员 ④ 患者平滑。
    与 ops/agg_nested.py 的 blend→α 顺序一致（那里先 blend_columns 再扫 α）。

    `w=1.0, alpha=1.0, beta=0.0` 时输出与旧路径（纯 mean、无平滑）逐位相同。
    """
    member_mean: dict[str, np.ndarray] = {}
    member_max: dict[str, np.ndarray] = {}
    for rid, p in img_probs.items():
        m, x = agg_study_mean_max(p, study_idx, n_study)
        member_mean[rid] = m
        member_max[rid] = x
    fused = fuse_per_class_beta(member_mean, member_max, per_class,
                                best=best, w=w, beta=beta)
    return smooth_by_subject(fused, subjects, alpha=alpha)


def fuse_per_class_beta(member_mean: dict[str, np.ndarray],
                        member_max: dict[str, np.ndarray],
                        per_class: dict[str, list[str]] | None = None,
                        best: dict[str, str] | None = None,
                        w: float = 1.0, beta: float = 0.0) -> np.ndarray:
    """在逐类融合结果上，把权重额外推向该类「最强成员」。

        p_c = (1−β)·base_c + β·best_c

    为什么要有这一项：线上 78.08 那一次**唯一被证实有效的机制**，就是把最强成员的意见
    放大到远超等权（复盘实测：c1 只有 3 个成员，k01 原本占 0.65/3，被一步换成 1/3，
    相当于放大 1.54 倍，该列最大移动 0.317）。那次是用「在成品 csv 上做加减」实现的，
    所以复算不出来。**β 是同一件事的合法、可复现实现**：零体积、纯后处理、参数写死。

    `best` = {c1..c10: 成员名}，由 `ops/pick_best_member.py` 在**验证集**上一次性产出
    （每类只从 N 个成员里选 1 个，自由度远低于搜权重）。beta=0 时与
    `fuse_per_class_blend` 逐位相同。
    """
    base = fuse_per_class_blend(member_mean, member_max, per_class, w=w)
    if beta <= 0.0 or not best:
        return base
    sel = per_class or PER_CLASS_MEMBERS
    out = np.array(base, dtype=np.float64, copy=True)
    for ci in range(NUM_CLASSES):
        key = f"c{ci + 1}"
        b = best.get(key)
        if not b or b not in member_mean:
            continue                      # 该类没指定最强成员 ⇒ 保持等权
        if b not in sel[key]:
            continue                      # 指定了但不在该类的成员子集里 ⇒ 忽略
        b_col = w * member_mean[b][:, ci] + (1.0 - w) * member_max[b][:, ci]
        out[:, ci] = (1.0 - beta) * base[:, ci] + beta * b_col
    return out


# --------------------------------------------------------------------------
# 权重装载 + 推理
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# 出件后处理常数（**写死在代码里，不许交互式临时改**）
# --------------------------------------------------------------------------
# 这两个数就是线上 77.90 那件的配方。放在 utils 里是为了让 predict.py 与 cost.py
# 引用同一份真值 —— 第7条要求 cost.py 与 submission.csv 零不一致，
# 一旦后处理参数散落在两处，核验必挂。
BLEND_W = 0.65    # p = 0.65·mean_col + 0.35·max_col（成员等权之后这一层）
ALPHA = 0.85      # p' = α·p + (1−α)·同患者组均值（含自身）


DEFAULT_NORM = {"mean": 0.492905, "std": 0.293502}


def load_norm_stats(model_dir: str | Path) -> tuple[float, float]:
    """读归一化统计量。

    默认值就是 cache/v1_320/stats_train.json 的内容（train split、5000 张、
    seed 0 确定性采样）。model/norm_stats.json 存在时以文件为准 —— 这样主办方
    复测时不用改代码就能换口径。
    """
    p = Path(model_dir) / "norm_stats.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        return float(d["mean"]), float(d["std"])
    return float(DEFAULT_NORM["mean"]), float(DEFAULT_NORM["std"])


def load_per_class_json(path: str | Path) -> dict[str, list[str]]:
    """从 json 读逐类成员表。

    为什么要有这个口子：延迟合规会逼着我们反复改成员组合（今天已经从 7 成员
    砍到 2~3 成员了）。如果每次都改 `PER_CLASS_MEMBERS` 常量，就多出一个
    「代码里的表」和「决策报告里的表」两份真值，迟早对不上 —— 而这份表决定
    提交文件里每个类的概率，对不上就是静默错分。
    所以把表外置成文件，代码只认文件。

    三种格式都吃（按顺序剥壳，剥到有 c1..c10 为止）：
      1) 扁平：  {"c1": [...], "c2": [...], ...}
      2) 报告：  pick_latency_aware.py 产出的 pick_latency_report.json，
                 有 chosen.per_class_members 就自动取它
      3) 带元信息的表： ops/perclass_w02.json 这种 ——
                 顶层是 {"_comment": ..., "per_class_members": {"c1": [...], ...}}，
                 10 个类埋在 per_class_members 下面，外面还挂了几行备注。
                 2026-11-07 之前这里不认这种形状，导致 predict.py 冒烟直接 ValueError
                 （作业 149401）。现在补上，且**不改变前两种的行为**。
    顺带做完整性校验：10 个类必须都在，类名必须 c1..c10。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"逐类成员表不存在: {p}")
    d = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(d, dict) and isinstance(d.get("chosen"), dict):
        d = d["chosen"].get("per_class_members", d["chosen"])
    # 第三种形状：10 个类埋在顶层 per_class_members 下（ops/perclass_w02.json 就是这种）
    if isinstance(d, dict) and "c1" not in d and isinstance(d.get("per_class_members"), dict):
        d = d["per_class_members"]
    if not isinstance(d, dict):
        raise ValueError(f"{p} 结构不对，需要 dict")
    need = [f"c{i}" for i in range(1, NUM_CLASSES + 1)]
    miss = [k for k in need if k not in d]
    if miss:
        raise ValueError(f"{p} 缺少这些类: {miss}（需要 c1..c{NUM_CLASSES} 共 "
                         f"{NUM_CLASSES} 个键）")
    out: dict[str, list[str]] = {}
    for k in need:
        v = d[k]
        if isinstance(v, str):
            v = [v]
        if not isinstance(v, list) or not v or not all(isinstance(x, str) for x in v):
            raise ValueError(f"{p} 里 {k} 应该是一个非空的成员名列表，实际 {v!r}")
        out[k] = list(v)
    return out


class Inferencer:
    """一次装载全部成员，按需逐个前向。

    设计取舍：**不做「一个大 ensemble 对象」**，因为每个成员的输入尺寸可能
    不同（当前都是 320）。这里按 size 分组缓存模型，任何 size 混合的成员清单
    都不会静默用错尺寸。
    """

    def __init__(self, model_dir: str | Path, members: list[str] | None = None,
                 device: str | None = None, fp16: bool = False,
                 per_class: dict[str, list[str]] | None = None,
                 draft_size: int | None = None,
                 accel: str = "none"):
        import torch

        self.model_dir = Path(model_dir)
        # 推理实现层面的加速开关（**不改权重、不改预测**）：
        #   none     朴素 eager（历史所有提交件都是这一档）
        #   compile  torch.compile(mode="reduce-overhead") = CUDA Graph，抓整段 forward
        #   stream   每个成员一条 CUDA stream 并发（batch=1 时 GPU 利用率只有 15~25%）
        #   graph    手工 CUDA Graph：把 eager 那串 kernel 录下来重放，**不融合不换算法**
        #            ⇒ 与 eager 逐位相同，但启动开销被摊掉。这是复测条款九(三)唯一稳的形态
        #   both     两者叠加（compile 失败或 cudagraph 与多流冲突时自动退回串行）
        # 依据：7 员 batch=1 前向合计 118.5 ms，而 A100 满算力只需 2~5 ms/成员
        # ⇒ 95% 以上是 kernel 启动 + Python 调度，不是算力。规则第九条(二)的复测
        # 只允许改「精度/算子/量化/编译」，正是这一档。
        self.accel = str(accel or "none").lower().strip()
        self._streams: dict[str, object] = {}
        self._stream_ok = True
        #: id(net) -> (CUDAGraph, 静态输入张量, 静态输出张量)
        self._graphs: dict[int, tuple] = {}
        # JPEG 的 1/4 尺度解码目标边长（None = 全解码）。只影响耗时不改结构，
        # 由调用方显式传；不传就与历史件逐位一致。
        self.draft_size = int(draft_size) if draft_size else None
        # 给了外部逐类表又没给成员清单时，成员就用**表里出现过的并集**。
        # 否则会退回内置 7 成员并集、白加载一堆不参与融合的权重（显存和装载时间都浪费，
        # 而且日志上的成员数会和实际融合的不一致，排查时误导人）。
        if members is None and per_class is not None:
            members = sorted({m for v in per_class.values() for m in v})
        self.members = list(members or union_members())
        # 逐类成员表：给了外部 json 就用它（延迟合规换组合时不必改代码），
        # 否则退回内置常量；两种情况下都裁剪到「这次真的要加载的成员」。
        self.per_class = restrict_per_class(self.members, per_class)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.fp16 = bool(fp16) and self.device.type == "cuda"
        self.mean, self.std = load_norm_stats(self.model_dir)
        self.models: dict[str, dict] = {}
        self._torch = torch

    # ---- 装载 ----
    def load(self, verbose: bool = True) -> "Inferencer":
        from model import build_model          # 同目录，code/ 是 sys.path[0]

        for rid in self.members:
            ck = self.model_dir / f"{rid}.pth"
            if not ck.exists():
                raise FileNotFoundError(
                    f"权重缺失: {ck}\n  model/ 下现有: "
                    + ", ".join(sorted(p.name for p in self.model_dir.glob("*.pth"))))
            state = self._torch.load(ck, map_location="cpu", weights_only=False)
            name = state.get("model_name") or (state.get("config") or {}).get("model")
            if not name:
                raise ValueError(f"{ck} 里没有 model_name，无法重建结构")
            size = int(state.get("size") or (state.get("config") or {}).get("size") or 320)
            # `proj.*` 是 SupCon 的训练期投影头，推理时不存在（训练侧保存时也会剔掉）。
            # 这里再剔一次是无害的兜底；除此之外**不放过任何键** —— strict=True 会
            # 在结构对不上时直接报错，避免「少加载了一层但照样出数」这种静默错误。
            sd = {k: v for k, v in state["model"].items()
                  if not k.startswith("proj.")}
            model = build_model(name, NUM_CLASSES, pretrained=False, size=size)
            model.load_state_dict(sd, strict=True)
            model.to(self.device).eval()
            if self.fp16:
                model.half()
            if "compile" in self.accel:
                # reduce-overhead 会启用 CUDA Graph：整段 forward 抓成一张图，一次性提交
                # ⇒ 把那 95% 的启动/调度开销压掉。输入形状固定 (1,3,S,S)，dynamic=False。
                # 编译失败**不许整轮挂掉**：记一行警告、该成员回退 eager，其余照跑。
                try:
                    model = self._torch.compile(model, mode="reduce-overhead",
                                               dynamic=False)
                    if verbose:
                        log(f"  ⚡ {rid} 已 torch.compile(reduce-overhead)")
                except Exception as exc:
                    log(f"  ⚠️ {rid} torch.compile 失败，回退 eager："
                        f"{type(exc).__name__}: {exc}")
            self.models[rid] = {"net": model, "size": size, "model": name,
                                "epoch": state.get("epoch"),
                                "val_macro_auc": state.get("macro_auc")}
            if verbose:
                log(f"  ✅ {rid}  {name}@{size}  epoch={state.get('epoch')}")
        if "graph" in self.accel and self.device.type == "cuda":
            # 手工 CUDA Graph：录 eager 前向的 kernel 序列再重放。
            # 为什么不用 torch.compile：它會融合算子/换 kernel（实测 |Δp| 1.5e-3、
            # 8 个类排序都变了），而《补充说明》九(三)要求复测件 |Δp|≤1e-3 且排序不变。
            # 手工捕获只去掉启动开销，数学路径与原实现完全相同。
            for rid, m in self.models.items():
                net, size = m["net"], int(m["size"])
                try:
                    sx = self._torch.zeros(1, 3, size, size, device=self.device,
                                           dtype=(self._torch.float16 if self.fp16
                                                  else self._torch.float32))
                    with self._torch.no_grad():
                        for _ in range(3):
                            net(sx)
                    self._torch.cuda.synchronize()
                    g = self._torch.cuda.CUDAGraph()
                    # ⚠️ 2026-11-12 修：捕获必须包在 no_grad 里，否则录下来的输出
                    # 张量带 requires_grad，读的时候 .numpy() 直接抛 RuntimeError
                    # （七个图都捕获成功、却死在最后一步）。
                    with self._torch.cuda.graph(g), self._torch.no_grad():
                        sy = net(sx)
                    sy = sy.detach()
                    self._torch.cuda.synchronize()
                    self._graphs[id(net)] = (g, sx, sy)
                    if verbose:
                        log(f"  ⚡ {rid} 已捕获 CUDA Graph（kernel 不融合，输出应与 eager 逐位相同）")
                except Exception as exc:      # noqa: BLE001
                    log(f"  ⚠️ {rid} CUDA Graph 捕获失败，回退 eager："
                        f"{type(exc).__name__}: {exc}")
        if "stream" in self.accel and self.device.type == "cuda":
            self._streams = {rid: self._torch.cuda.Stream() for rid in self.models}
        if verbose:
            log(f"  归一化 mean={self.mean:.6f} std={self.std:.6f}  "
                f"device={self.device} fp16={self.fp16} accel={self.accel}")
        return self

    # ---- 预处理 ----
    def make_chw(self, path: str | Path, size: int):
        return self.make_chw_from(load_gray(path, self.draft_size), size)

    def make_chw_from(self, gray: np.ndarray, size: int):
        """从**已解码**的灰度图做裁边+缩放+归一化。

        为什么单独拆出来：一张图可能同时喂给 320 和 224 两组成员（s04 是 224），
        以前每个尺寸各调一次 `load_gray`，同一张 JPEG 解码两遍 —— 纯浪费。
        现在解码一次、按尺寸各裁一次，**像素逐位不变**（preprocess_array 不改入参）。
        """
        return to_tensor_chw(preprocess_array(gray, size), self.mean, self.std)

    # ---- 单张 ----
    def predict_one_all(self, path: str | Path) -> dict[str, np.ndarray]:
        """一张图 → 每个成员的 10 维概率。cost.py 的 batch=1 走这条路径。

        关键设计：**一张图只解码/裁边/缩放一次**，再喂给所有同尺寸的成员。
        之前逐个成员各跑一遍预处理，等于同一张 JPEG 解码 N 遍 —— 既慢又不符合
        真实部署（线上服务不会为了第二个模型重新读盘）。第 7 条计的是「单图端到端」，
        所以这里省掉的是真实浪费，不是把成本藏到计时区间外：预处理仍在计时区间内。
        accel 里带 stream 时，各成员在自己的 CUDA stream 上并发，返回前统一同步。
        """
        torch = self._torch
        by_size: dict[int, list[str]] = {}
        for rid, m in self.models.items():
            by_size.setdefault(int(m["size"]), []).append(rid)
        gray = load_gray(path, self.draft_size)          # ← 只解码一次
        out: dict[str, np.ndarray] = {}
        use_stream = bool(self._streams) and self._stream_ok
        for size, rids in by_size.items():
            x = self.make_chw_from(gray, size).unsqueeze(0)      # (1,3,S,S)
            if not use_stream:
                for rid in rids:
                    out[rid] = self._forward_tensor(x, self.models[rid]["net"])[0]
                continue
            try:
                for rid in rids:
                    with torch.cuda.stream(self._streams[rid]):
                        out[rid] = self._forward_tensor(
                            x, self.models[rid]["net"])[0]
                torch.cuda.synchronize()
            except Exception as exc:
                # cudagraph 与多流冲突时不许整轮挂掉：关掉并发、退回串行、记一次警告
                log(f"  ⚠️ 多流并发失败，本轮起回退串行：{type(exc).__name__}: {exc}")
                self._stream_ok = False
                torch.cuda.synchronize()
                for rid in rids:
                    out[rid] = self._forward_tensor(x, self.models[rid]["net"])[0]
        return out

    def _forward_tensor(self, xs, net) -> np.ndarray:
        """已预处理好的 (B,3,S,S) → sigmoid 概率 (B,10)。"""
        torch = self._torch
        rec = self._graphs.get(id(net))
        if rec is not None:
            g, sx, sy = rec
            # 只有 batch=1 且形状与捕获时一致才敢重放；否则退回 eager
            xs_dev = xs.to(self.device, non_blocking=True)
            if xs_dev.shape == sx.shape:
                sx.copy_(xs_dev)
                g.replay()
                return torch.sigmoid(sy.detach().float().cpu()).numpy()
            xs = xs_dev
        xs = xs.to(self.device, non_blocking=True)
        if self.fp16:
            xs = xs.half()
        with torch.no_grad():
            with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                enabled=self.fp16):
                logits = net(xs)
        return torch.sigmoid(logits.float()).cpu().numpy()

    def _forward(self, paths: list, size: int, net) -> np.ndarray:
        torch = self._torch
        xs = torch.stack([self.make_chw(p, size) for p in paths], dim=0)
        return self._forward_tensor(xs, net)

    # ---- 批量 ----
    def predict_paths(self, paths: list, batch_size: int = 32,
                      verbose: bool = True) -> dict[str, np.ndarray]:
        """一批图 → {成员: (N,10)}。按成员各自 size 分组前向。"""
        out: dict[str, np.ndarray] = {}
        total = len(paths)
        for rid, m in self.models.items():
            chunks = []
            for s in range(0, total, max(1, int(batch_size))):
                chunks.append(self._forward(paths[s:s + batch_size],
                                            m["size"], m["net"]))
            out[rid] = np.concatenate(chunks, axis=0)
            if verbose:
                log(f"  📤 {rid}: {total} 图")
        return out
