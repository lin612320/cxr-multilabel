"""ops/metrics.py —— 官方评估口径的单一真相源（2026-11-06 口径变更后）

⚠️ 口径变更（2026-11-06 18:22 群答疑原文）
    问：平台实际计算 Macro-AUC 时，是只对前 9 个疾病类别取平均，还是对全部 10 类
        （包括 No Finding）取平均？副指标 Macro-F1 呢？
    答：1. 只对前 9 类别；2. Macro-F1 也只计算前 9 类。

也就是说 **c10（No Finding）完全不参与评分**。

影响（务必记住）
================
1. 以前所有用「10 类平均」算出来的 macro 都 **虚高**，因为 c10 的 AUC 明显高于其余类。
   以 batch_x 的 P1 为例：10 类 0.82343 vs 9 类 0.81684，差 0.0066。
2. 成员选择 / 换人评估 / 聚合形式选择，凡是以 macro 为判据的，都必须改用 9 类。
3. **c10 上的任何优化都是白干**（c10 互斥、标签耦合在 c10 上的提升等）。
4. 弱点定位变了：9 类口径下最弱的是 c8 和 c1，不是之前一直盯的 c3/c7。

用法
====
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from metrics import EVAL_CLASSES, ALL_CLASSES, macro_auc, per_class_aucs

    score = macro_auc(M, Y)                      # 默认只算 9 类
    score10 = macro_auc(M, Y, classes=ALL_CLASSES)  # 需要对照时显式传
"""
from __future__ import annotations

import sys
from typing import Dict, Iterable, Sequence

import numpy as np

#: 官方主指标（Macro-AUC）与副指标（Macro-F1）实际参与平均的类别
EVAL_CLASSES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9)

#: 数据集里存在的全部类别（c10 = No Finding，只用于输出/诊断，不计分）
ALL_CLASSES: tuple[int, ...] = tuple(range(1, 11))

#: 明示不计分的类别，供断言与日志使用
EXCLUDED_CLASSES: tuple[int, ...] = tuple(c for c in ALL_CLASSES if c not in EVAL_CLASSES)

NUM_ALL = len(ALL_CLASSES)
NUM_EVAL = len(EVAL_CLASSES)


def _one_auc(x: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, x))


def per_class_aucs(
    M: np.ndarray,
    Y: np.ndarray,
    classes: Sequence[int] = ALL_CLASSES,
    rows: np.ndarray | None = None,
) -> Dict[int, float]:
    """逐类 AUC。默认对**全部 10 类**都给数（便于诊断），不计分的类也照算。

    某一类在给定 rows 下只有一个标签值（全 0 或全 1）时，该类返回 nan。
    """
    X = M if rows is None else M[rows]
    T = Y if rows is None else Y[rows]
    out: Dict[int, float] = {}
    for c in classes:
        y = T[:, c - 1]
        out[int(c)] = _one_auc(X[:, c - 1], y) if len(np.unique(y)) > 1 else float("nan")
    return out


def macro_of(per_class: Dict[int, float], classes: Iterable[int] = EVAL_CLASSES) -> float:
    """把逐类 AUC 汇总成 macro。默认只对 9 个计分类取平均（nan 会被跳过）。"""
    vals = [per_class[int(c)] for c in classes if int(c) in per_class]
    vals = [v for v in vals if v == v]  # 去掉 nan
    return float(np.mean(vals)) if vals else float("nan")


def macro_auc(
    M: np.ndarray,
    Y: np.ndarray,
    classes: Sequence[int] = EVAL_CLASSES,
    rows: np.ndarray | None = None,
) -> float:
    """官方主指标。默认 9 类；要算 10 类对照请显式传 ALL_CLASSES。"""
    return macro_of(per_class_aucs(M, Y, classes=ALL_CLASSES, rows=rows), classes=classes)


def macro_delta(deltas: Dict[int, float], classes: Iterable[int] = EVAL_CLASSES) -> float:
    """逐类 Δ → macro Δ。默认只累加 9 个计分类，c10 的 Δ 直接忽略。

    这是「换成员到底值不值」的唯一正确判据：c10 涨得再多也不加分。
    """
    cls = [int(c) for c in classes]
    return float(sum(deltas[int(c)] for c in cls if int(c) in deltas) / len(cls))


def delta_sum(deltas: Dict[int, float], classes: Iterable[int] = EVAL_CLASSES) -> float:
    """逐类 Δ 在计分类上的总和（判「总和非负」用）。"""
    return float(sum(deltas[int(c)] for c in classes if int(c) in deltas))


def summary(per_class: Dict[int, float]) -> str:
    """一行人类可读摘要：9 类 macro 与 10 类 macro 并列，便于发现口径混用。"""
    m9 = macro_of(per_class, EVAL_CLASSES)
    m10 = macro_of(per_class, ALL_CLASSES)
    weak = sorted(((c, v) for c, v in per_class.items() if v == v), key=lambda t: t[1])[:2]
    weak_s = " ".join(f"c{c}={v:.4f}" for c, v in weak)
    return f"macro9={m9:.6f}  macro10={m10:.6f}  (差 {m9 - m10:+.6f})  最弱: {weak_s}"


if __name__ == "__main__":
    # 自检：构造一个 c10 明显偏高的假矩阵，验证 9 类确实丢掉 c10
    rng = np.random.default_rng(0)
    n = 400
    Y = (rng.random((n, NUM_ALL)) < 0.35).astype(float)
    # 每类给它不同的可分性：c10 最好（噪声最小），其余按序号递增变差
    sig = {c: (0.35 if c == 10 else 0.9 + 0.05 * c) for c in ALL_CLASSES}
    M = np.zeros((n, NUM_ALL))
    for c in ALL_CLASSES:
        M[:, c - 1] = Y[:, c - 1] + rng.normal(0.0, sig[c], n)
    pc = per_class_aucs(M, Y)
    m9 = macro_of(pc, EVAL_CLASSES)
    m10 = macro_of(pc, ALL_CLASSES)
    print("EVAL_CLASSES =", EVAL_CLASSES, " EXCLUDED =", EXCLUDED_CLASSES)
    print("逐类：", {c: round(v, 4) for c, v in pc.items()})
    print(summary(pc))
    assert all(v == v for v in pc.values()), "自检数据里每类都该有信号"
    assert pc[10] > m9, "自检数据里 c10 应明显高于 9 类均值"
    assert m10 > m9, "10 类 macro 应被 c10 抬高"
    assert abs(m10 - np.mean(list(pc.values()))) < 1e-12
    assert abs(m9 - np.mean([pc[c] for c in EVAL_CLASSES])) < 1e-12
    assert abs(m9 - np.mean([pc[c] for c in range(1, 10)])) < 1e-12
    d = {c: 0.01 for c in ALL_CLASSES}
    d[10] = 0.5  # c10 大赚，应被忽略
    assert abs(macro_delta(d) - 0.01) < 1e-12, "c10 的 Δ 必须被忽略"
    assert abs(delta_sum(d) - 0.09) < 1e-9
    print("自检通过 ✅  c10 的 AUC 抬高已被剔除，c10 的 Δ 已被忽略")
    sys.exit(0)
