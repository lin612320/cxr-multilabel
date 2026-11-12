# -*- coding: utf-8 -*-
"""tests/test_merge_valid.py —— 「训练集并入官方验证集」的合并逻辑必须对

背景：规则第 3 条允许把官方验证集并入训练，但并入后不得再用于早停/选型/调参。
实现上做了两件事：
  1. `dataset.build_datasets(..., add_valid_to_train=True)` 把 train ⊕ valid 合成训练集，
     监控集换成 train 内部折 —— 训练脚本从此**拿不到官方验证集**；
  2. `dataset.MergedDataset` 负责合并，且必须保住 `study_idx / study_w / labels /
     views / n_view_missing` —— 丢了就等于静默训出一个 study 不等权的模型。

这个测试不去碰真缓存（本机没有），而是用**假 dataset 对象**直接压 MergedDataset
的合并语义：偏移、归一化、去重断言、__getitem__ 转发。

跑法： py tests/test_merge_valid.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submit" / "code"))

from dataset import MergedDataset  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  → {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


class FakeDS:
    """只实现 MergedDataset 需要的那几个属性的假数据集。"""

    def __init__(self, prefix: str, n_study: int, imgs_per_study: list[int],
                 n_classes: int = 10, n_view_missing: int = 0):
        self.train = True
        self.cache = object()
        self.indices = []
        self.study_list = [f"{prefix}s{i}" for i in range(n_study)]
        self.study_idx = []
        for k, n in enumerate(imgs_per_study):
            for _ in range(n):
                self.indices.append(len(self.indices))
                self.study_idx.append(k)
        cnt = np.bincount(np.asarray(self.study_idx), minlength=n_study).astype(float)
        w = 1.0 / cnt[np.asarray(self.study_idx)]
        self.study_w = (w / w.mean()).astype(np.float32)
        self.labels = np.random.RandomState(hash(prefix) % 2**31).randint(
            0, 2, size=(len(self.indices), n_classes)).astype(np.float32)
        self.views = np.zeros(len(self.indices), dtype=np.int64)
        self.n_view_missing = n_view_missing

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        return {"idx": self.indices[k], "label": self.labels[k],
                "study_idx": self.study_idx[k], "study_w": float(self.study_w[k])}


print("=" * 78)
print("[1] 合并后基本量")
a = FakeDS("A", 4, [1, 2, 1, 3])          # 4 study / 7 图
b = FakeDS("B", 2, [2, 1], n_view_missing=2)  # 2 study / 3 图
m = MergedDataset([a, b])
check(f"len = 7+3 = 10（实得 {len(m)}）", len(m) == 10)
check(f"study 数 = 6（实得 {len(m.study_list)}）", len(m.study_list) == 6)
check(f"indices 拼接（实得 {m.indices}）", m.indices == a.indices + b.indices)
check("labels 拼接",
      np.array_equal(m.labels, np.concatenate([a.labels, b.labels])))
check(f"n_view_missing 相加 = 2（实得 {m.n_view_missing}）", m.n_view_missing == 2)

print("\n[2] study_idx 必须重新压缩且不撞号")
check("第二段 study_idx 整体偏移 4",
      m.study_idx[:7] == a.study_idx and m.study_idx[7:] == [x + 4 for x in b.study_idx],
      f"{m.study_idx}")
check(f"study_idx 取值覆盖 0..5（实得 {sorted(set(m.study_idx))}）",
      sorted(set(m.study_idx)) == list(range(6)))
check("len(study_list) > max(study_idx)", len(m.study_list) > max(m.study_idx))

print("\n[3] study_w 必须重新归一化到均值 1")
check(f"mean(study_w) = 1（实得 {float(m.study_w.mean()):.6f}）",
      abs(float(m.study_w.mean()) - 1.0) < 1e-6)
# 合并后每个 study 的图级权重之和应相等（study 等权）
per = np.zeros(len(m.study_list))
for si, w in zip(m.study_idx, m.study_w):
    per[si] += w
check(f"每个 study 权重之和相等（max-min={per.max() - per.min():.2e}）",
      np.allclose(per, per[0], atol=1e-5), str(np.round(per, 4)))

print("\n[4] __getitem__ 必须原样转发（含边界）")
ok = True
for k in (0, 6, 7, 9):
    src = a if k < 7 else b
    got = m[k]
    want = src[k] if k < 7 else src[k - 7]
    if got["idx"] != want["idx"] or not np.array_equal(got["label"], want["label"]):
        ok = False
        print(f"    k={k} got={got['idx']} want={want['idx']}")
check("边界样本（0/6/7/9）转发正确", ok)

print("\n[5] 重复 study 必须炸（防止同一 study 被算两遍）")
try:
    MergedDataset([a, a])
    check("重复 study 触发 ValueError", False, "没有报错")
except ValueError as exc:
    check("重复 study 触发 ValueError", "重复 study" in str(exc), str(exc))

print()
if FAILS:
    print(f"[FAIL] {len(FAILS)} 项未过：")
    for x in FAILS:
        print("   -", x)
    sys.exit(1)
print("[OK] 并入验证集的合并语义正确（偏移 / 归一化 / 转发 / 去重断言）")
