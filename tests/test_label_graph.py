"""tests/test_label_graph.py —— 钉住 ops/label_graph.py

三条最容易写错、也最要紧的：
1. **α=0 必须逐位恒等**（这是后处理的底线，写错就等于偷偷改了底座）；
2. **对角必须是 0**（自己修自己等于缩放，会直接搅乱 AUC）；
3. 在一个**已知答案**的合成集上，耦合修正必须真的把 AUC 抬起来
   （否则真数据给「没用」时，我分不清是真结论还是工具瞎了）。
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
PY = sys.executable
TOOL = REPO / "ops" / "label_graph.py"

from ops.label_graph import (  # noqa: E402
    HEADER, coupling_from_labels, fit_A, macro_auc, patient_folds, refine,
    write_like_base,
)

ok = fail = 0


def chk(c, m):
    global ok, fail
    if c:
        ok += 1
        print("  [OK] " + m)
    else:
        fail += 1
        print("  [NG] " + m)


NC = 10

print("[1] 耦合矩阵：对角为 0、提升度符号正确")
rng = np.random.RandomState(0)
n = 4000
# c1、c2 强共现（几乎总是一起出现）；c3 独立
y = np.zeros((n, NC))
u = rng.rand(n)
y[:, 0] = (u < 0.30).astype(float)                 # c1 30%
y[:, 1] = np.where(y[:, 0] > 0, (rng.rand(n) < 0.9).astype(float),
                   (rng.rand(n) < 0.03).astype(float))   # c2 几乎跟着 c1
for c in range(2, NC):
    y[:, c] = (rng.rand(n) < 0.1).astype(float)
A = coupling_from_labels(y)
chk(np.allclose(np.diag(A), 0.0), "对角为 0")
chk(A[1, 0] > 0.5, f"c2 跟着 c1 ⇒ A[c2,c1] 明显为正（{A[1, 0]:.3f}）")
chk(A[0, 1] > 0.5, f"反向也正（{A[0, 1]:.3f}）")
chk(abs(A[8, 9]) < 0.35, f"独立的两类耦合只是有限样本噪声（{A[8, 9]:+.3f}）")
chk(abs(A[8, 9]) < A[1, 0] / 3, f"远小于真耦合（{abs(A[8, 9]):.3f} vs {A[1, 0]:.3f}）")

print()
print("[2] α=0 必须逐位恒等")
P = rng.rand(50, NC)
chk(np.array_equal(refine(P, A, 0.0), P), "α=0 逐位相同")
chk(np.array_equal(refine(P, np.zeros_like(A), 0.5), P), "A 全 0 时恒等")

print()
print("[3] **已知答案**：c2 的预测被自己的噪声拖坏，靠 c1 修回来")
n2 = 600
Y2 = np.zeros((n2, NC))
Y2[:, 0] = (rng.rand(n2) < 0.4).astype(float)
Y2[:, 1] = np.where(Y2[:, 0] > 0, (rng.rand(n2) < 0.85).astype(float),
                    (rng.rand(n2) < 0.05).astype(float))
for c in range(2, NC):
    Y2[:, c] = (rng.rand(n2) < 0.1).astype(float)
P2 = np.clip(Y2 * 0.55 + 0.22 + 0.18 * rng.rand(n2, NC), 1e-4, 1 - 1e-4)
# c2 自己的预测几乎不带信息（AUC≈0.5）——它只能靠 c1 的强信号被修回来，
# 这正是标签耦合要解决的场景。第一版把 c2 做太强（AUC 0.999）导致没有提升空间。
P2[:, 1] = np.clip(0.45 + 0.04 * rng.rand(n2), 1e-4, 1 - 1e-4)
P2[:, 0] = np.clip(0.20 + 0.55 * Y2[:, 0] + 0.10 * rng.rand(n2), 1e-4, 1 - 1e-4)
A2 = coupling_from_labels(Y2)
from sklearn.metrics import roc_auc_score  # noqa: E402
b0 = macro_auc(P2, Y2)
best = max((0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
           key=lambda a: macro_auc(refine(P2, A2, a), Y2))
b1 = macro_auc(refine(P2, A2, best), Y2)
print(f"    α=0 {b0:.4f}  →  α={best} {b1:.4f}   (Δ {b1 - b0:+.4f})")
chk(b1 > b0 + 0.002, f"耦合修正把 AUC 抬起来了（{b1 - b0:+.4f}）")

print()
print("[4] fit_A 能学出非零耦合且不炸")
Af = fit_A(P2, Y2, alpha=0.3, l1=1e-3, steps=200, lr=0.05)
chk(np.allclose(np.diag(Af), 0.0), "fit 的对角也是 0")
chk(np.isfinite(Af).all(), "fit 没出 NaN/Inf")
chk(macro_auc(refine(P2, Af, 0.3), Y2) >= macro_auc(P2, Y2) - 0.01,
    "fit 出来的 A 至少没把 AUC 拉崩")

print()
print("[5] 出件：CRLF、行数、完整性")
tmp = Path(tempfile.mkdtemp(prefix="lg_"))
base = tmp / "base.csv"
with base.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, lineterminator="\r\n")
    w.writerow(HEADER)
    for s, p in (("s1", "P1"), ("s0", "P0")):
        for c in range(1, NC + 1):
            w.writerow([p, s, c, "0.500000"])
out = write_like_base(tmp / "o.csv", np.full((2, NC), 0.25),
                      ["s1", "s0"], {"s0": "P0", "s1": "P1"}, "\r\n")
raw = out.read_bytes()
chk(raw.count(b"\r\n") == 21, f"CRLF 行数 21（实际 {raw.count(b'CRLF') if False else raw.count(bytes([13, 10]))}）")
rows = list(csv.reader(out.open(encoding="utf-8")))
chk(len(rows) == 21 and rows[0] == HEADER, "表头 + 20 行")
chk(rows[1][1] == "s1" and rows[1][3] == "0.250000", "顺序跟底座、值已更新")

print()
print("[6] 按患者分折不串患者")
ids = [f"s{i}" for i in range(6)]
subj = {f"s{i}": f"P{i % 3}" for i in range(6)}
fl = patient_folds(ids, subj, 2, seed=0)
seen, bad = {}, False
for i, rr in enumerate(fl):
    for r in rr:
        s = subj[ids[r]]
        if s in seen and seen[s] != i:
            bad = True
        seen[s] = i
chk(not bad, "同一患者不出现在两个折里")

print()
print("[7] CLI 端到端（含 α=0 行必须等于基线）")
np.savez(tmp / "valid.npz", study_idx=np.arange(6), study_ids=np.array(ids),
         m1__img=rng.rand(6, NC))
tl = tmp / "train.csv"
vl = tmp / "valid.csv"
for path, nrow in ((tl, 200), (vl, 6)):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Subject_id", "Study_id", "Predict_class"])
        for i in range(nrow):
            w.writerow([f"P{i % 3}", f"t{i}" if path is tl else ids[i],
                        "1" if i % 2 == 0 else ""])
pj = tmp / "pc.json"
pj.write_text(json.dumps({"per_class_members": {f"c{c}": ["m1"] for c in range(1, NC + 1)}}),
              encoding="utf-8")
r = subprocess.run([PY, str(TOOL), "--train-labels", str(tl),
                    "--valid-labels", str(vl), "--valid-npz", str(tmp / "valid.npz"),
                    "--per-class-json", str(pj), "--base-csv", str(base),
                    "--out-dir", str(tmp / "emit"),
                    "--alpha-grid", "0.0,0.3", "--seeds", "0", "--folds", "2",
                    "--emit", "none", "--out-json", str(tmp / "o.json")],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
chk(r.returncode == 0, f"rc=0（实际 {r.returncode}）{r.stderr[-300:] if r.returncode else ''}")
if r.returncode == 0:
    rep = json.loads((tmp / "o.json").read_text(encoding="utf-8"))
    base_mean = rep["baseline_mean"]
    z = rep["results"]["cooc_0.00"]["mean"]
    chk(abs(z - base_mean) < 1e-12, f"α=0 那一行等于基线（{z:.6f} vs {base_mean:.6f}）")
    chk(len(rep["A_cooc"]) == NC and all(rep["A_cooc"][i][i] == 0 for i in range(NC)),
        "报告里的 A 对角为 0")

print()
print("[8] A 截断（b1124m 出现的 −18.3 天文数字）")
# c1 与 c2 从不共现 ⇒ 未截断时 A 会爆到 −18 量级
Yx = np.zeros((2000, NC))
Yx[:, 0] = (rng.rand(2000) < 0.3).astype(float)
Yx[:, 1] = np.where(Yx[:, 0] > 0, 0.0, (rng.rand(2000) < 0.6).astype(float))
for c in range(2, NC):
    Yx[:, c] = (rng.rand(2000) < 0.1).astype(float)
A_raw = coupling_from_labels(Yx, clip=0.0)
A_clip = coupling_from_labels(Yx, clip=2.0)
chk(A_raw[1, 0] < -10, f"不截断时爆掉（{A_raw[1, 0]:.2f}）")
chk(abs(A_clip[1, 0] + 2.0) < 1e-12, f"截断到 −2（{A_clip[1, 0]:.3f}）")
chk(np.abs(A_clip).max() <= 2.0 + 1e-12, "整张 A 的幅度都被限住")

print()
print("[9] 互斥专项：c10=「无异常」时靠竞争修回来")
from ops.label_graph import exclusive_refine  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
n3 = 800
Y3 = np.zeros((n3, NC))
ab = (rng.rand(n3) < 0.5).astype(float)
Y3[:, 9] = 1.0 - ab                                    # c10 = 无异常（与其余互斥）
which = rng.randint(0, 9, size=n3)
Y3[np.arange(n3), which] = ab
P3 = np.clip(Y3 * 0.3 + 0.35 + 0.25 * rng.rand(n3, NC), 1e-4, 1 - 1e-4)
P3[:, 9] = np.clip(0.45 + 0.12 * rng.rand(n3), 1e-4, 1 - 1e-4)   # c10 自身被噪声污染
P3[:, :9] = np.clip(0.15 + 0.7 * Y3[:, :9] + 0.1 * rng.rand(n3, 9), 1e-4, 1 - 1e-4)
a0 = roc_auc_score(Y3[:, 9], P3[:, 9])
grid = [0.0, 0.2, 0.4, 0.6, 1.0]
best = max(grid, key=lambda b: roc_auc_score(Y3[:, 9], exclusive_refine(P3, 9, b)[:, 9]))
a1 = roc_auc_score(Y3[:, 9], exclusive_refine(P3, 9, best)[:, 9])
print(f"    c10 AUC: β=0 → {a0:.4f}   β={best} → {a1:.4f}   (Δ {a1 - a0:+.4f})")
chk(np.array_equal(exclusive_refine(P3, 9, 0.0), P3), "β=0 逐位恒等")
chk(a1 > a0 + 0.02, f"互斥修正把 c10 的 AUC 抬起来（{a1 - a0:+.4f}）")
chk(np.allclose(exclusive_refine(P3, 9, 0.5)[:, :9], P3[:, :9]),
    "只改 c10，其他 9 类逐位不变")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] label_graph {ok} 项通过，{fail} 项失败")
sys.exit(0 if fail == 0 else 1)
