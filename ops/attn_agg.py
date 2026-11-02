"""ops/attn_agg.py —— 用注意力的原理做 study / subject 两级聚合（不换骨干、不碰预训练权重）

为什么是它
==========
2026-11-02 把「在现有 7 个成员里重新排列组合」这条轴走完了：逐类聚合、等价重训、
成员级替换、逐类换/加成员，全部 95% CI 跨 0。而 `attention` 在整个仓库里零命中 ——
我们训过 swin/vit 当**骨干**，却从没用注意力做过**聚合**，而聚合恰好是唯一量级
对得上的空隙（图级融合 0.826171 vs study-mean 0.821238）。

两级聚合，对应两个真实的结构：

  A. study 内：一个 study 有 1~5 张图，现在只会 mean/max。
     换成**逐类门控注意力池化**（ABMIL 那种 gated attention）：让模型自己决定
     「这一类该看哪张图」。弥漫性病变要几张都高、局灶性病变只要一张拍到，
     这个差别 mean/max 表达不了，注意力可以。

  B. subject 内：线上 test 是 **1,414 study / 136 患者 = 10.40 study/患者**，
     官方 valid 只有 3.77。同一患者的多个 study 互为证据（组内概率标准差 0.1293
     对全局 0.2368），而我们现在只有手工等权平滑（α=0.80，valid Δ=+0.000822 已实测成立）。
     把等权换成**学出来的注意力权重**。

两条都不动骨干、不加预训练权重，所以第 1 条规则（非医学开源权重）与 500MB 都不受影响：
新增参数只有几百个（逐类 v 向量 + 门控 MLP），存下来几十 KB。

三个必须守住的性质（都用测试钉住）
================================
1. **A 在 K=1 时退化成线性**：只有一个图时注意力权重恒为 1，输出 = v·x + b。
2. **A 的初值 ≈ 现方案**：`v.weight` 初始化为 1/d、`v.bias`=0 ⇒ 初始输出就是
   「成员概率的等权平均」，即现管线。这样训练前的 AUC 必须落回基线附近，
   一旦不落回就说明特征拼错了。
3. **B 的 α 初值为 1 ⇒ 恒等**：`alpha=1` 时输出与输入逐位相同，可用来证明
   「CSV 写出器 + 数据通路没有引入任何偏移」。

口径纪律
========
- 训练只在 **train split** 上；官方 valid 只用来**评估**（规则第 3 条：valid 只用于选模型）。
- 训练前必须断言 **train 与 valid 的患者不重叠**，否则整个方案是泄漏的（`assert_disjoint`）。
- 成员只用**部署里那 7 个**（`perclass_w02.json` 的并集）。16 成员池只用于诊断 ——
  交给线上的 CSV 必须与交付包实际加载的成员一致，否则分数和报告对不上。

用法见文件末尾 `main()` 的 argparse。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

NUM_CLASSES = 10
HEADER = ["Subject_id", "Study_id", "Predict_class", "Probability"]


# ---------------------------------------------------------------- 基础工具
def fail(msg: str) -> int:
    print(f"  [FAIL] {msg}")
    return 4


def die(msg: str):
    print(f"  [FAIL] {msg}")
    raise SystemExit(4)


def load_npz_img(path: Path):
    """读 collect_member_probs.py --save-image-level 的产物。"""
    d = np.load(path, allow_pickle=True)
    if "study_idx" not in d.files:
        die(f"{path.name} 里没有 study_idx —— 采集时要用 --save-image-level")
    sidx = np.asarray(d["study_idx"], dtype=np.int64)
    study_ids = [str(s) for s in d["study_ids"]]
    rid_img = {k[: -len("__img")]: np.asarray(d[k], dtype=np.float64)
               for k in d.files if k.endswith("__img")}
    if not rid_img:
        die(f"{path.name} 里没有任何 <rid>__img")
    n_img = len(sidx)
    for rid, a in rid_img.items():
        if a.shape != (n_img, NUM_CLASSES):
            die(f"{rid} 图级形状 {a.shape} != ({n_img},{NUM_CLASSES})")
    return rid_img, study_ids, sidx


def load_per_class(path: Path) -> dict[int, list[str]]:
    d = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(d, dict) and "perclass" in d:
        d = d["perclass"]
    if isinstance(d, dict) and "per_class_members" in d:
        d = d["per_class_members"]
    if not isinstance(d, dict):
        die("逐类表结构不认识")
    out = {}
    for k, v in d.items():
        ks = str(k).strip().lstrip("cC")
        if ks.isdigit() and 1 <= int(ks) <= NUM_CLASSES:
            out[int(ks)] = list(v)
    lack = [c for c in range(1, NUM_CLASSES + 1) if c not in out]
    if lack:
        die(f"逐类表缺这些类: {lack}")
    return out


def load_label_map(path: Path) -> dict[str, np.ndarray]:
    """CSV → {study_id: 10 维 0/1}。全阴性 study 也要有条目（写空 Predict_class 行）。"""
    out: dict[str, np.ndarray] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip().lower() for h in next(rd)]
        i_s = head.index("study_id")
        i_c = head.index("predict_class")
        for r in rd:
            if len(r) <= max(i_s, i_c):
                continue
            s = r[i_s].strip()
            if not s:
                continue
            v = out.setdefault(s, np.zeros(NUM_CLASSES, dtype=np.float32))
            raw = r[i_c].strip()
            if raw and raw.lower() not in ("nan", "none", "null"):
                for p in raw.split(";"):
                    p = p.strip()
                    if p.isdigit() and 1 <= int(p) <= NUM_CLASSES:
                        v[int(p) - 1] = 1.0
    return out


def load_subject_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        head = [h.strip().lower() for h in next(rd)]
        i_s = head.index("subject_id")
        i_st = head.index("study_id")
        for r in rd:
            if len(r) <= max(i_s, i_st):
                continue
            if r[i_st].strip():
                out[r[i_st].strip()] = r[i_s].strip()
    return out


def macro_auc(p: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    v = []
    for c in range(NUM_CLASSES):
        if 0 < y[:, c].sum() < len(y):
            v.append(float(roc_auc_score(y[:, c], p[:, c])))
    return float(np.mean(v)) if v else float("nan")


def assert_disjoint(train_subj: set, valid_subj: set, tag: str = "train/valid") -> None:
    """患者不重叠。重叠就等于把验证集患者喂进了训练，整个结论作废。"""
    both = train_subj & valid_subj
    if both:
        die(f"{tag} 有 {len(both)} 个患者重叠（例：{sorted(both)[:5]}）—— 泄漏，停止")
    print(f"  [OK] {tag} 患者不重叠：train {len(train_subj)} / valid {len(valid_subj)}")


# ---------------------------------------------------------------- 特征
def study_bags(sidx: np.ndarray, n_study: int) -> list[np.ndarray]:
    """每个 study 的图索引。返回 list，第 i 项是 study i 的图索引数组。"""
    order = np.argsort(sidx, kind="stable")
    bags: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(n_study)]
    uniq, start = np.unique(sidx[order], return_index=True)
    bounds = list(start) + [len(order)]
    for k, u in enumerate(uniq):
        bags[int(u)] = order[bounds[k]:bounds[k + 1]]
    return bags


def build_class_tensor(rid_img, members, c: int, bags, n_study: int, kmax: int):
    """某一类的特征张量：(n_study, K, d) + mask (n_study, K)。

    d = 成员数。第 j 维就是第 j 个成员在这张图上的该类概率。
    **不做任何归一化**：概率本身可比，且 A 的初值要能落回「等权平均」，
    一旦标准化，初值性质就没了。
    """
    ms = [m for m in members if m in rid_img]
    if not ms:
        die(f"c{c} 的成员一个都不在 npz 里：{members}")
    d = len(ms)
    X = np.zeros((n_study, kmax, d), dtype=np.float32)
    M = np.zeros((n_study, kmax), dtype=bool)
    for i, idx in enumerate(bags):
        if len(idx) == 0:
            continue
        k = min(len(idx), kmax)
        for j, m in enumerate(ms):
            X[i, :k, j] = rid_img[m][idx[:k], c - 1]
        M[i, :k] = True
    return X, M, ms


# ---------------------------------------------------------------- 模型
def _torch():
    import torch
    return torch


class AttnPool:
    """逐类门控注意力池化（ABMIL 形式）。

        a_k ∝ exp( w₂ᵀ ( tanh(W₁x_k) ⊙ σ(W₂x_k) ) )
        z   = Σ a_k x_k
        s   = vᵀ z + b

    v 的初值取 1/d 且 b=0；门控两支的权重**初始化为 0**，于是 tanh(0)·σ(0)=0
    ⇒ 每张图的注意力分数相同 ⇒ softmax 退化成均匀权重 ⇒ 池化 = 图级均值，
    再加 vᵀ 就是「成员概率的等权平均」= 现管线。

    所以**未训练时它的 AUC 必须与基线逐位相同**（sigmoid 单调，不影响排序）。
    这一条是「特征拼错 / mask 错了」的最强探针，测试里按 1e-9 卡。

    K=1 时 a 恒为 1 ⇒ 输出 = vᵀx + b（线性），这是「注意力不做多余动作」的凭据。
    """

    def __init__(self, d: int, hidden: int = 8):
        torch = _torch()
        import torch.nn as nn
        self.nn = nn
        self.w1 = nn.Linear(d, hidden)      # tanh 分支
        self.w2 = nn.Linear(d, hidden)      # gate 分支
        self.v = nn.Linear(d, 1)
        with torch.no_grad():
            self.v.weight.fill_(1.0 / d)    # ← 初值 = 等权平均
            self.v.bias.zero_()
            if self.v.weight.shape[1] != d:   # 防御：万一 d 变了
                self.v.weight.fill_(1.0 / self.v.weight.shape[1])
        for m in (self.w1, self.w2):
            # 必须**全零**，不能是"很小的随机"：随机初值会让 softmax 一开始就不均匀，
            # 「初值 == 基线」这条自检就没了。零点的梯度不为零（da/dW = x·sech²(0)），
            # 所以照样能训。
            with torch.no_grad():
                m.weight.zero_()
                m.bias.zero_()
        self.params = list(self.w1.parameters()) + list(self.w2.parameters()) \
            + list(self.v.parameters())

    def __call__(self, x, mask):
        torch = _torch()
        a = torch.tanh(self.w1(x)) * torch.sigmoid(self.w2(x))     # (B,K,h)
        s = a.sum(-1).masked_fill(~mask, -1e9).softmax(-1)         # (B,K)
        z = (s.unsqueeze(-1) * x).sum(1)                           # (B,d)
        return self.v(z).squeeze(-1), s


class SubjRefine:
    """患者内跨 study 注意力（共享混合式，α 可学）。

        b_j ∝ exp( wᵀ tanh(U y_j) )              对同一患者的各 study 打分
        g   = Σ b_j y_j                          注意力加权组均值
        out = α ⊙ y + (1−α) ⊙ g                  α 逐类

    α 初值 1 ⇒ 输出逐位等于输入（恒等）。α 学出来若接近 0.8，
    就自动复现「手工等权平滑 α=0.80」那个已实测 +0.000822 的解。
    比它多出来的部分：组均值从「等权」变成「按注意力加权」。
    """

    def __init__(self, n_cls: int = NUM_CLASSES, hidden: int = 4):
        torch = _torch()
        import torch.nn as nn
        self.u = nn.Linear(n_cls, hidden)
        self.w = nn.Linear(hidden, 1)
        self.alpha = nn.Parameter(torch.ones(n_cls))
        with torch.no_grad():
            self.u.weight.mul_(0.1)
            self.u.bias.zero_()
            self.w.weight.mul_(0.1)
            self.w.bias.zero_()
        self.params = list(self.u.parameters()) + list(self.w.parameters()) \
            + [self.alpha]

    def __call__(self, y, smask):
        torch = _torch()
        a = self.w(torch.tanh(self.u(y))).squeeze(-1)              # (B,J)
        b = a.masked_fill(~smask, -1e9).softmax(-1)                 # (B,J)
        g = (b.unsqueeze(-1) * y).sum(1)                            # (B,n_cls)
        al = self.alpha.clamp(0.0, 1.0)                             # (n_cls,)
        out = al * y + (1.0 - al) * g.unsqueeze(1)                  # (B,J,n_cls)
        return out, b


# ---------------------------------------------------------------- 训练 / 应用
def _logit(p, eps=1e-6):
    torch = _torch()
    p = p.clamp(eps, 1.0 - eps)
    return torch.log(p) - torch.log1p(-p)


def baseline_scores(rid_img, study_ids, sidx, per_class, kmax=None) -> np.ndarray:
    """现管线口径：每个 study 的图级概率取 study 内均值，再按逐类成员表等权平均。

    这是所有对比的基线，必须能复现 `official_valid_auc_all_w02 = 0.8212526`
    （study-mean 口径下 0.821238，差 2e-5 来自图级 float32 往返）。
    """
    n_study = len(study_ids)
    bags = study_bags(sidx, n_study)
    out = np.zeros((n_study, NUM_CLASSES), dtype=np.float64)
    for c in range(1, NUM_CLASSES + 1):
        X, M, _ = build_class_tensor(rid_img, per_class[c], c, bags, n_study,
                                     kmax or max(1, max(len(b) for b in bags)))
        cnt = M.sum(1).astype(np.float64)
        per_img_mean = X.mean(axis=2) * M                        # (n_study,K)
        study_mean = per_img_mean.sum(1) / np.maximum(cnt, 1.0)   # 成员等权（X 已是成员均值）
        out[:, c - 1] = study_mean
    return out


def train_pool(X, M, y, *, epochs=300, lr=0.02, wd=1e-4, hidden=8,
               batch=1024, seed=0):
    """训单个类别的注意力池化。X (N,K,d) float32, M (N,K) bool, y (N,) 0/1。"""
    torch = _torch()
    torch.manual_seed(seed)
    model = AttnPool(X.shape[-1], hidden)
    xt, mt = torch.from_numpy(X), torch.from_numpy(M)
    yt = torch.from_numpy(np.asarray(y, dtype=np.float32))
    opt = torch.optim.Adam(model.params, lr=lr, weight_decay=wd)
    lossf = torch.nn.BCEWithLogitsLoss()
    n = len(yt)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            s, _ = model(xt[idx], mt[idx])
            loss = lossf(s, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def apply_pool(model, X, M) -> np.ndarray:
    torch = _torch()
    with torch.no_grad():
        s, _ = model(torch.from_numpy(X), torch.from_numpy(M))
    return torch.sigmoid(s).numpy().astype(np.float64)

def build_subject_index(study_ids, subj_of) -> tuple[dict, dict]:
    """subject → 该患者 study 的行号列表；以及 study_id → 行号。"""
    pos = {s: i for i, s in enumerate(study_ids)}
    idx: dict[str, list[int]] = {}
    for i, s in enumerate(study_ids):
        sub = subj_of.get(s)
        if sub is None:
            continue
        idx.setdefault(sub, []).append(i)
    return idx, pos


def _subject_batch(P, Y, bag_list, cap, rng):
    """把一批患者的 bag 打成 (S,J,10) 输入 + 标签 + mask。

    训练时 cap 固定并**随机子采样**：train 上只有约 2.1 study/患者，推理时
    却有 10.40 —— 不子采样的话模型只会学「两个 study 怎么配对」，换到 10 个就崩。

    标签必须**逐 study** 带进来（每个 study 有自己的标签），不能拿患者里
    某一个 study 的标签代表整袋 —— 那会把 loss 算错。
    """
    torch = _torch()
    bags = []
    for idx in bag_list:
        if cap is not None and len(idx) > cap:
            sel = rng.choice(len(idx), size=cap, replace=False)
            bags.append([idx[j] for j in sorted(sel)])
        else:
            bags.append(list(idx))
    J = max(1, max(len(b) for b in bags))
    S = len(bags)
    xt = np.zeros((S, J, NUM_CLASSES), dtype=np.float32)
    lt = np.zeros((S, J, NUM_CLASSES), dtype=np.float32)
    mt = np.zeros((S, J), dtype=bool)
    for i, b in enumerate(bags):
        for j, row in enumerate(b):
            xt[i, j] = P[row]
            lt[i, j] = Y[row]
            mt[i, j] = True
    return (torch.from_numpy(xt), torch.from_numpy(mt),
            torch.from_numpy(lt))


def train_subject(P, Y, bag_list, *, cap=8, epochs=200, lr=0.05, wd=1e-4,
                  seed=0):
    """训患者内注意力。bag_list 是 [[study 行号, ...], ...]（一个元素是一个患者）。

    损失逐 study 算：refined_j = α·y_j + (1−α)·组均值（组均值按注意力加权）。
    因为组均值对同一患者的每个 j 相同，loss = Σ_j BCE(refined_j, label_j) 是
    正确分解 —— 每个 study 都在拉同一个 blend。
    """
    torch = _torch()
    torch.manual_seed(seed)
    model = SubjRefine(NUM_CLASSES)
    opt = torch.optim.Adam(model.params, lr=lr, weight_decay=wd)
    lossf = torch.nn.BCEWithLogitsLoss()
    rng = np.random.RandomState(seed)
    for _ in range(epochs):
        xt, mt, lt = _subject_batch(P, Y, bag_list, cap, rng)
        out, _ = model(xt, mt)                       # (S,J,10) 概率
        logit = _logit(out)                          # (S,J,10)
        mask3 = mt.unsqueeze(-1).expand_as(logit)
        loss = lossf(logit[mask3], lt[mask3])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def apply_subject(model, P, bag_list) -> np.ndarray:
    """整袋（不子采样）应用；把每个 study 的平滑结果放回原位。"""
    torch = _torch()
    out = np.array(P, dtype=np.float64, copy=True)
    with torch.no_grad():
        for k in range(0, len(bag_list), 512):
            chunk = bag_list[k:k + 512]
            J = max(1, max(len(b) for b in chunk))
            xt = np.zeros((len(chunk), J, NUM_CLASSES), dtype=np.float32)
            mt = np.zeros((len(chunk), J), dtype=bool)
            for i, b in enumerate(chunk):
                for j, row in enumerate(b):
                    xt[i, j] = P[row]
                    mt[i, j] = True
            ref, _ = model(torch.from_numpy(xt), torch.from_numpy(mt))
            ref = ref.numpy().astype(np.float64)
            for i, b in enumerate(chunk):
                for j, row in enumerate(b):
                    out[row] = ref[i, j]
    return out


# ---------------------------------------------------------------- 写提交 CSV
def write_submission_like_base(base_csv: Path, scores: np.ndarray,
                               study_ids: list[str], out_csv: Path) -> Path:
    """按底座 CSV 的 study 顺序 / Subject_id / 换行符写新概率。

    换行符必须跟随底座：仓库 `.gitattributes` 是 `eol=lf`，Windows 检出 CRLF、
    Linux 检出 LF，同一份数值两串字节。固定写某一种会让「alpha=1 逐字节等于底座」
    这条判据在另一个平台上必然失败（2026-10-28 / 2026-11-02 各栽过一次）。
    """
    raw = base_csv.read_bytes()
    eol = "\r\n" if b"\r\n" in raw[:8192] else "\n"
    rows = list(csv.reader(base_csv.open(encoding="utf-8-sig")))
    if rows[0] != HEADER:
        die(f"底座表头不对: {rows[0]}")
    pos = {s: i for i, s in enumerate(study_ids)}
    study_order, subj_of = [], {}
    for r in rows[1:]:
        if r[1] not in subj_of:
            study_order.append(r[1])
            subj_of[r[1]] = r[0]
    miss = [s for s in study_order if s not in pos]
    if miss:
        die(f"底座里有 {len(miss)} 个 study 不在分数表里（例 {miss[:3]}）")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator=eol)
        w.writerow(HEADER)
        for s in study_order:
            i = pos[s]
            for c in range(1, NUM_CLASSES + 1):
                v = float(np.clip(scores[i, c - 1], 0.0, 1.0))
                w.writerow([subj_of[s], s, c, f"{v:.6f}"])
    return out_csv


# ---------------------------------------------------------------- 诊断 / OOF
def prob_stats(rid_img, study_ids, sidx, label: str) -> dict:
    """各成员图级概率的分布统计 —— 用来检测「训练集 in-sample 污染」。

    为什么必须查这个：7 个部署成员**就是在 train split 上训出来的**。所以它们在
    train 上的预测是 in-sample 的（接近把训练集背下来），在 valid 上才是诚实的。
    拿 in-sample 预测去训聚合器，学到的是「哪个成员在训练集上最像标准答案」，
    而那不是泛化能力 —— 换到 valid 就会挑中最弱的那个。

    判据：train 的 `frac>0.99` 若明显高于 valid，就是 in-sample 污染；
    这种情况下**任何**在 train 上学的聚合器都不可信，必须改用 OOF。
    """
    st = {}
    for rid, P in sorted(rid_img.items()):
        v = P.ravel()
        st[rid.split("_")[0]] = {
            "mean": float(v.mean()), "std": float(v.std()),
            "p01": float(np.percentile(v, 1)), "p99": float(np.percentile(v, 99)),
            "frac>0.99": float((v > 0.99).mean()),
            "frac<0.01": float((v < 0.01).mean()),
        }
    print(f"  [{label}] {len(rid_img)} 成员 / {len(study_ids)} study")
    print(f"    {'成员':<8}{'mean':>8}{'std':>8}{'p01':>8}{'p99':>8}"
          f"{'>0.99':>9}{'<0.01':>9}")
    for k, s in st.items():
        print(f"    {k:<8}{s['mean']:>8.4f}{s['std']:>8.4f}{s['p01']:>8.4f}"
              f"{s['p99']:>8.4f}{s['frac>0.99']*100:>8.2f}%{s['frac<0.01']*100:>8.2f}%")
    return st


def patient_folds(study_ids, subj_of, folds: int, seed: int = 0) -> list[list[int]]:
    """按**患者**分组切折，返回每折的 study 行号。同一患者的 study 绝不跨折。"""
    idx, _ = build_subject_index(study_ids, subj_of)
    subs = sorted(idx)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(subs))
    out = [[] for _ in range(folds)]
    for k, j in enumerate(order):
        out[k % folds].extend(idx[subs[j]])
    return [sorted(x) for x in out]


def agg_forms_oof(rid_img, study_ids, sidx, per_class, Y, subj_of, folds: int = 5,
                  seed: int = 0) -> dict:
    """**不需要训练的** study 内聚合方案，逐类选、按患者分折折外验证。

    这些方案都没有参数，所以不可能有 in-sample 污染 —— 它是唯一能在
    「图级 0.826171 vs study-mean 0.821238（+0.004938）」这个空隙上干净取数的办法。

    候选（都在「成员等权之后」这一层做，跟现管线同源）：
        mean      现状
        max       取该 study 内最大
        top2      取最大的两张平均（K=1 时退化成 mean）
        blend_w    w·mean + (1−w)·max，w ∈ {0.25, 0.5, 0.75}
    """
    n_study = len(study_ids)
    bags = study_bags(sidx, n_study)
    kmax = max(1, max(len(b) for b in bags))
    cand = ["mean", "max", "top2", "blend0.25", "blend0.50", "blend0.75"]
    cols = {}
    for c in range(1, NUM_CLASSES + 1):
        X, M, _ = build_class_tensor(rid_img, per_class[c], c, bags, n_study, kmax)
        member_mean = X.mean(axis=2)                       # (n_study, K) 成员等权
        big = np.where(M, member_mean, -np.inf)
        mean = np.where(M, member_mean, 0.0).sum(1) / np.maximum(M.sum(1), 1)
        mx = np.where(M.any(1), big.max(1), 0.0)
        srt = np.sort(np.where(M, member_mean, -np.inf), axis=1)[:, ::-1]
        k2 = np.minimum(M.sum(1), 2).astype(np.int64)
        top2 = np.where(k2 > 0, (srt[:, 0] + np.where(k2 >= 2, srt[:, 1], srt[:, 0])) / 2, 0.0)
        for name, v in (("mean", mean), ("max", mx), ("top2", top2)):
            cols.setdefault((c, name), v)
        for w in (0.25, 0.50, 0.75):
            cols[(c, f"blend{w:.2f}")] = w * mean + (1 - w) * mx

    fl = patient_folds(study_ids, subj_of, folds, seed)
    res = []
    base_oof = []
    pick_oof = []
    for c in range(1, NUM_CLASSES + 1):
        y = Y[:, c - 1]
        per = {}
        for name in cand:
            v = cols[(c, name)]
            oof = []
            for k in range(folds):
                te = fl[k]
                if len(np.unique(y[te])) < 2:
                    continue
                oof.append(_one_auc(v[te], y[te]))
            per[name] = float(np.nanmean(oof)) if oof else float("nan")
        best = max(cand, key=lambda n: per[n] if per[n] == per[n] else -1)
        b = _one_auc(cols[(c, "mean")], y)
        res.append({"class": c, "insample_mean": b,
                    "oof": {k: round(v, 6) for k, v in per.items()},
                    "oof_mean": per["mean"], "best": best, "best_oof": per[best]})
        base_oof.append(per["mean"])
        pick_oof.append(per[best])
    return {"rows": res,
            "oof_baseline_allmean": float(np.nanmean(base_oof)),
            "oof_per_class_best": float(np.nanmean(pick_oof)),
            "oof_gain": float(np.nanmean(pick_oof) - np.nanmean(base_oof)),
            "folds": folds}


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="注意力聚合：study 内池化 + subject 内跨 study")
    ap.add_argument("--train-npz", required=True, help="train split 图级概率（--save-image-level）")
    ap.add_argument("--valid-npz", required=True)
    ap.add_argument("--test-npz", default=None)
    ap.add_argument("--train-labels", required=True)
    ap.add_argument("--valid-labels", required=True)
    ap.add_argument("--test-subject-csv", default=None,
                    help="给 subject 级用；一般是底座 CSV（含 Subject_id/Study_id）")
    ap.add_argument("--per-class-json", required=True)
    ap.add_argument("--base-csv", default=None, help="写 CSV 时按它的 study 顺序与换行符")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs-A", type=int, default=300)
    ap.add_argument("--epochs-B", type=int, default=200)
    ap.add_argument("--hidden-A", type=int, default=8)
    ap.add_argument("--cap-B", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expect-baseline", type=float, default=None,
                    help="基线锚点（现方案 study-mean macro），不符就停")
    ap.add_argument("--expect-tol", type=float, default=1e-4)
    ap.add_argument("--min-gain", type=float, default=0.0,
                    help="valid 上增益 ≥ 它才出 CSV")
    ap.add_argument("--emit", default="auto", choices=["auto", "study", "subject", "both", "none"])
    ap.add_argument("--prob-stats", action="store_true",
                    help="打印 train / valid 各成员图级概率的分布 —— 直接看 in-sample 污染")
    ap.add_argument("--agg-forms", action="store_true",
                    help="零参数的 study 内聚合方案（mean/max/top2/blend），逐类按患者分折 OOF")
    ap.add_argument("--oof-folds", type=int, default=0,
                    help=">0 时用**按患者分折的 OOF** 重测 A / B。"
                         "在 train 上学再去 valid 上量是无效的：7 个部署成员就是在 train 上"
                         "训出来的，它们在 train 上的预测是 in-sample 的。")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        torch.set_num_threads(4)
    except Exception:                                     # noqa: BLE001
        return fail("没有 torch，这个工具必须用 torch 训练")
    print("=" * 78)
    print(f"注意力聚合  torch={torch.__version__}  device=cpu（这个模型只有几百个参数）")
    print("=" * 78)

    per_class = load_per_class(Path(args.per_class_json))
    members = []
    for c in range(1, NUM_CLASSES + 1):
        for m in per_class[c]:
            if m not in members:
                members.append(m)
    print(f"逐类表并集 {len(members)} 个成员：{[m.split('_')[0] for m in members]}")
    print("  ⚠️ 只用**部署里那 7 个**。交给线上的 CSV 必须与交付包实际加载的成员一致。")

    tr_img, tr_ids, tr_sidx = load_npz_img(Path(args.train_npz))
    va_img, va_ids, va_sidx = load_npz_img(Path(args.valid_npz))
    lack = [m for m in members if m not in tr_img or m not in va_img]
    if lack:
        return fail(f"这些成员在 train/valid npz 里缺失：{[m.split('_')[0] for m in lack]}")
    extra = sorted(set(tr_img) - set(members))
    if extra:
        print(f"  [注] npz 里另有 {len(extra)} 个非部署成员，本工具**不用**它们："
              f"{[m.split('_')[0] for m in extra]}")

    tr_lab = load_label_map(Path(args.train_labels))
    va_lab = load_label_map(Path(args.valid_labels))
    tr_keep = [i for i, s in enumerate(tr_ids) if s in tr_lab]
    va_keep = [i for i, s in enumerate(va_ids) if s in va_lab]
    print(f"train {len(tr_ids)} study，有标签 {len(tr_keep)}；"
          f"valid {len(va_ids)} study，有标签 {len(va_keep)}")
    if len(va_keep) < len(va_ids):
        return fail(f"valid 有 {len(va_ids)-len(va_keep)} 个 study 没标签，锚点会失真")

    tr_subj = load_subject_map(Path(args.train_labels))
    va_subj = load_subject_map(Path(args.valid_labels))
    assert_disjoint(set(tr_subj.values()), set(va_subj.values()))

    Ytr = np.stack([tr_lab[s] for s in tr_ids])
    Yva = np.stack([va_lab[s] for s in va_ids])

    if args.prob_stats:
        print("")
        print("【诊断 1】成员图级概率分布 —— 看 train 是否 in-sample")
        st_tr = prob_stats(tr_img, tr_ids, tr_sidx, "train（成员在此训练过）")
        st_va = prob_stats(va_img, va_ids, va_sidx, "valid（成员没见过）")
        r = [(s, st_tr[s]["frac>0.99"] / max(st_va[s]["frac>0.99"], 1e-9))
             for s in st_tr if s in st_va]
        hot = [s for s, q in r if q > 3.0]
        print(f"    极端值占比 >0.99 的 train/valid 倍数："
              f"{ {s: round(q, 1) for s, q in r} }")
        if hot:
            print(f"    ⚠️ {hot} 在 train 上明显更饱和 —— **in-sample 污染成立**，"
                  f"任何在 train 上学的聚合器都不可信")
        else:
            print("    未发现明显饱和差异（但这不排除污染，仍应看 OOF）")

    # ---- 基线：必须复现现方案 ----
    print("")
    print("【基线】现管线（图级 study-mean + 逐类成员等权）")
    base_tr = baseline_scores(tr_img, tr_ids, tr_sidx, per_class)
    base_va = baseline_scores(va_img, va_ids, va_sidx, per_class)
    a_base = macro_auc(base_va, Yva)
    print(f"  valid macro = {a_base:.6f}")
    if args.expect_baseline is not None:
        if abs(a_base - args.expect_baseline) > args.expect_tol:
            return fail(f"基线锚点不符：{a_base:.7f} vs 期望 {args.expect_baseline:.7f}"
                        f"（偏差 {abs(a_base-args.expect_baseline):.2e}）")
        print(f"  [OK] 锚点通过（期望 {args.expect_baseline:.7f}，容差 {args.expect_tol:g}）")

    bags_tr = study_bags(tr_sidx, len(tr_ids))
    bags_va = study_bags(va_sidx, len(va_ids))
    kmax = max(1, max(len(b) for b in bags_tr + bags_va))
    print(f"  图/study：train {sum(len(b) for b in bags_tr)/len(bags_tr):.2f}  "
          f"valid {sum(len(b) for b in bags_va)/len(bags_va):.2f}  K_max={kmax}")

    # ---- A：study 内逐类注意力池化 ----
    print("")
    print("【A】study 内逐类门控注意力池化（ABMIL）")
    rep_A = []
    sA_va = np.zeros_like(base_va)
    sA_tr = np.zeros_like(base_tr)
    for c in range(1, NUM_CLASSES + 1):
        Xtr, Mtr, ms = build_class_tensor(tr_img, per_class[c], c, bags_tr,
                                          len(tr_ids), kmax)
        Xva, Mva, _ = build_class_tensor(va_img, per_class[c], c, bags_va,
                                         len(va_ids), kmax)
        model = train_pool(Xtr, Mtr, Ytr[:, c - 1], epochs=args.epochs_A,
                           hidden=args.hidden_A, seed=args.seed + c)
        sA_tr[:, c - 1] = apply_pool(model, Xtr, Mtr)
        sA_va[:, c - 1] = apply_pool(model, Xva, Mva)
        rep_A.append({"class": c, "members": [m.split("_")[0] for m in ms],
                      "pos_train": int(Ytr[:, c - 1].sum()),
                      "auc_base": _one_auc(base_va[:, c - 1], Yva[:, c - 1]),
                      "auc_attn": _one_auc(sA_va[:, c - 1], Yva[:, c - 1])})
    a_A = macro_auc(sA_va, Yva)
    print(f"  {'类':>4}{'阳性':>6}{'基线':>10}{'注意力':>10}{'Δ':>11}")
    for r in rep_A:
        print(f"  c{r['class']:<3}{r['pos_train']:>6}{r['auc_base']:>10.4f}"
              f"{r['auc_attn']:>10.4f}{r['auc_attn']-r['auc_base']:>+11.4f}")
    print(f"  valid macro  {a_base:.6f} → {a_A:.6f}  Δ={a_A-a_base:+.6f}")

    # ---- B：患者内跨 study 注意力 ----
    print("")
    print("【B】患者内跨 study 注意力（共享混合式，α 可学；α=1 时恒等）")
    idx_tr, _ = build_subject_index(tr_ids, tr_subj)
    idx_va, _ = build_subject_index(va_ids, va_subj)
    bag_tr = list(idx_tr.values())
    bag_va = list(idx_va.values())
    n_tr_multi = sum(1 for v in bag_tr if len(v) > 1)
    print(f"  train 患者 {len(bag_tr)}（多 study {n_tr_multi}，"
          f"均值 {sum(len(v) for v in bag_tr)/max(len(bag_tr),1):.2f} study/患者）")
    print(f"  valid 患者 {len(bag_va)}（多 study {sum(1 for v in bag_va if len(v)>1)}，"
          f"均值 {sum(len(v) for v in bag_va)/max(len(bag_va),1):.2f}）")
    mB = train_subject(base_tr, Ytr, bag_tr, cap=args.cap_B,
                       epochs=args.epochs_B, seed=args.seed)
    with torch.no_grad():
        alpha = [round(float(x), 4) for x in mB.alpha.clamp(0, 1)]
    print(f"  学到的 α（逐类）: {alpha}")
    sB_va = apply_subject(mB, base_va, bag_va)
    a_B = macro_auc(sB_va, Yva)
    print(f"  valid macro  {a_base:.6f} → {a_B:.6f}  Δ={a_B-a_base:+.6f}")
    print(f"  （手工等权 α=0.80 的已实测值是 +0.000822，可作为对照）")

    # ---- A+B ----
    sAB_va = apply_subject(mB, sA_va, bag_va)
    a_AB = macro_auc(sAB_va, Yva)
    print("")
    print("【A+B】先 study 内注意力，再患者内注意力")
    print(f"  valid macro  {a_base:.6f} → {a_AB:.6f}  Δ={a_AB-a_base:+.6f}")

    # ---- 零参数聚合方案（无污染可能）----
    if args.agg_forms:
        print("")
        print("【诊断 2】零参数 study 内聚合：逐类选 + 按患者分折 OOF")
        af = agg_forms_oof(va_img, va_ids, va_sidx, per_class, Yva, va_subj,
                           folds=5, seed=args.seed)
        print(f"  {'类':>4}{'mean(全量)':>12}" + "".join(f"{n:>10}" for n in
              ("mean", "max", "top2", "blend0.25", "blend0.50", "blend0.75"))
              + f"{'选':>10}")
        for r in af["rows"]:
            print(f"  c{r['class']:<3}{r['insample_mean']:>12.4f}"
                  + "".join(f"{r['oof'][n]:>10.4f}" for n in
                            ("mean", "max", "top2", "blend0.25", "blend0.50", "blend0.75"))
                  + f"{r['best']:>10}")
        print(f"  OOF 全 mean   {af['oof_baseline_allmean']:.6f}")
        print(f"  OOF 逐类最优  {af['oof_per_class_best']:.6f}")
        print(f"  OOF 增益      {af['oof_gain']:+.6f}"
              f"（{af['folds']} 折、按患者分组）")
    else:
        af = None

    # ---- 按患者分折 OOF 重测 A / B ----
    oof = None
    if args.oof_folds > 0:
        K = args.oof_folds
        print("")
        print(f"【诊断 3】按患者分折 {K} 折 OOF 重测（在 valid 内部折外，不碰 train 的 in-sample）")
        fl = patient_folds(va_ids, va_subj, K, args.seed)
        sA_oof = np.zeros_like(base_va)
        for c in range(1, NUM_CLASSES + 1):
            Xva, Mva, _ = build_class_tensor(va_img, per_class[c], c, bags_va,
                                             len(va_ids), kmax)
            col = np.zeros(len(va_ids))
            for k in range(K):
                te = np.array(fl[k], dtype=np.int64)
                tr = np.array(sorted(set(range(len(va_ids))) - set(fl[k])), dtype=np.int64)
                mdl = train_pool(Xva[tr], Mva[tr], Yva[tr, c - 1],
                                 epochs=args.epochs_A, hidden=args.hidden_A,
                                 seed=args.seed + c + k)
                col[te] = apply_pool(mdl, Xva[te], Mva[te])
            sA_oof[:, c - 1] = col
        a_A_oof = macro_auc(sA_oof, Yva)
        idx_va2, _ = build_subject_index(va_ids, va_subj)
        sB_oof = np.array(base_va, copy=True)
        for k in range(K):
            te_rows = fl[k]                       # 这一折的绝对行号（按患者整组）
            rowpos = {r: i for i, r in enumerate(te_rows)}
            sub = base_va[te_rows]
            # bag 必须用**折内局部位置**，否则 apply_subject 会按绝对行号越界
            bags_sub = []
            for v in idx_va2.values():
                b = [rowpos[r] for r in v if r in rowpos]
                if b:
                    bags_sub.append(b)
            tr_rows = np.array(sorted(set(range(len(va_ids))) - set(te_rows)),
                               dtype=np.int64)
            bag_tr2 = []
            for v in idx_va2.values():
                b = [r for r in v if r in tr_rows]
                if b:
                    bag_tr2.append(b)
            mdl = train_subject(base_va, Yva, bag_tr2, cap=args.cap_B,
                                epochs=args.epochs_B, seed=args.seed + k)
            ref = apply_subject(mdl, sub, bags_sub)
            for i, r in enumerate(te_rows):
                sB_oof[r] = ref[i]
        a_B_oof = macro_auc(sB_oof, Yva)
        print(f"  A    OOF macro {a_A_oof:.6f}  Δ={a_A_oof-a_base:+.6f}"
              f"（train→valid 是 {a_A-a_base:+.6f}）")
        print(f"  B    OOF macro {a_B_oof:.6f}  Δ={a_B_oof-a_base:+.6f}"
              f"（train→valid 是 {a_B-a_base:+.6f}）")
        oof = {"folds": K, "A_oof": a_A_oof, "B_oof": a_B_oof,
               "A_oof_delta": a_A_oof - a_base, "B_oof_delta": a_B_oof - a_base}

    # ---- 出 CSV ----
    print("")
    print(f"【出件】门槛 Δ ≥ {args.min_gain:+.6f}，模式 {args.emit}")
    cands = []
    plan = []
    if args.emit in ("auto", "study") and a_A - a_base >= args.min_gain:
        plan.append(("attn_study", "A", sA_va))
    if args.emit in ("auto", "subject") and a_B - a_base >= args.min_gain:
        plan.append(("attn_subject", "B", sB_va))
    if args.emit in ("auto", "both") and a_AB - a_base >= args.min_gain:
        plan.append(("attn_both", "A+B", sAB_va))
    if args.emit == "none":
        plan = []
    if not plan:
        print("  → 没有一档过门槛，不出 CSV（0 份是正常结果，不硬造）")

    test_ready = args.test_npz and args.base_csv
    if plan and not test_ready:
        print("  ⚠️ 缺 --test-npz 或 --base-csv，只报数不出件")
        plan = []

    if plan:
        t_img, t_ids, t_sidx = load_npz_img(Path(args.test_npz))
        lack = [m for m in members if m not in t_img]
        if lack:
            return fail(f"test npz 缺成员：{[m.split('_')[0] for m in lack]}")
        bags_te = study_bags(t_sidx, len(t_ids))
        base_te = baseline_scores(t_img, t_ids, t_sidx, per_class)
        sA_te = np.zeros_like(base_te)
        for c in range(1, NUM_CLASSES + 1):
            Xtr, Mtr, _ = build_class_tensor(tr_img, per_class[c], c, bags_tr,
                                             len(tr_ids), kmax)
            Xte, Mte, _ = build_class_tensor(t_img, per_class[c], c, bags_te,
                                             len(t_ids), kmax)
            model = train_pool(Xtr, Mtr, Ytr[:, c - 1], epochs=args.epochs_A,
                               hidden=args.hidden_A, seed=args.seed + c)
            sA_te[:, c - 1] = apply_pool(model, Xte, Mte)
        t_subj = (load_subject_map(Path(args.test_subject_csv))
                  if args.test_subject_csv else load_subject_map(Path(args.base_csv)))
        idx_te, _ = build_subject_index(t_ids, t_subj)
        bag_te = list(idx_te.values())
        zero = sum(1 for s in t_ids if s not in t_subj)
        if zero:
            return fail(f"test 有 {zero} 个 study 找不到 subject，患者级聚合没法做")
        print(f"  test 患者 {len(bag_te)}，均值 "
              f"{sum(len(v) for v in bag_te)/len(bag_te):.2f} study/患者")
        src = {"A": sA_te, "B": apply_subject(mB, base_te, bag_te),
               "A+B": apply_subject(mB, sA_te, bag_te)}
        for tag, which, _ in plan:
            p = write_submission_like_base(Path(args.base_csv), src[which],
                                           t_ids, out / f"{tag}.csv")
            raw = p.read_bytes()
            n = sum(1 for _ in p.open(encoding="utf-8"))
            print(f"  ✅ {p.name}  {len(raw):,} B  {n-1} 行  "
                  f"sha={hashlib.sha256(raw).hexdigest()[:16]}")
            cands.append({"tag": tag, "mode": which, "csv": str(p),
                          "valid_delta": round(_delta_for(which, a_A, a_B, a_AB, a_base), 6),
                          "sha256": hashlib.sha256(raw).hexdigest()})

    rep = {"baseline_valid": a_base, "A_valid": a_A, "B_valid": a_B, "AB_valid": a_AB,
           "min_gain": args.min_gain, "alpha": alpha, "per_class_A": rep_A,
           "agg_forms": af, "oof": oof,
           "train_studies": len(tr_ids), "valid_studies": len(va_ids),
           "train_patients": len(bag_tr), "valid_patients": len(bag_va),
           "candidates": cands}
    rp = out / "attn_agg_report.json"
    rp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("")
    print(f"  报告 {rp}")
    return 0


def _one_auc(p, y) -> float:
    from sklearn.metrics import roc_auc_score
    if 0 < y.sum() < len(y):
        return float(roc_auc_score(y, p))
    return float("nan")


def _delta_for(which, a_A, a_B, a_AB, a_base) -> float:
    return {"A": a_A, "B": a_B, "A+B": a_AB}[which] - a_base


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:                              # noqa: BLE001
        traceback.print_exc()
        print(f"[INTERNAL] {type(exc).__name__}: {exc}")
        sys.exit(4)


