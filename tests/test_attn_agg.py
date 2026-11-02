"""tests/test_attn_agg.py — 钉住 ops/attn_agg.py 的六条性质

这个模块要在 train split 上学、在官方 valid 上量，所以「它一开始等于现管线」
这件事必须是被证明的，而不是被相信的：

  [1] AttnPool 未训练时 AUC 与基线**逐位相同**（1e-9）
      —— 门控两支零初始化 ⇒ 注意力均匀 ⇒ 池化=图级均值 ⇒ 等于逐类等权平均。
         这条一旦不成立，说明特征拼接或 mask 错了，后面所有 gain 都不可信。
  [2] K=1 的 study 上注意力恒为 1，且输出 = vᵀx+b 的线性形式
  [3] SubjRefine α=1 时逐位恒等（CSV 通路的零偏移凭据）
  [4] SubjRefine 在「同患者标签高度一致」的合成集上学得动，α 明显离开 1
  [5] assert_disjoint 必须拦住患者重叠
  [6] write_submission_like_base 在恒等分数下**逐字节**复现底座（CRLF 与 LF 都要过）
"""
import csv
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ops.attn_agg as A                                        # noqa: E402

ok = fail = 0


def chk(c, m):
    global ok, fail
    if c:
        ok += 1
        print("  ✅ " + m)
    else:
        fail += 1
        print("  ❌ " + m)


torch = A._torch()
rng = np.random.RandomState(0)
tmp = Path(tempfile.mkdtemp(prefix="attn_"))

NC = 10

# ---------------------------------------------------------------- [1] 初值 == 基线
print("[1] AttnPool 未训练时的 AUC 必须与基线逐位相同")
N_ST, PER = 240, 3
study_ids = [f"s{i:04d}" for i in range(N_ST)]
sidx = np.repeat(np.arange(N_ST), PER).astype(np.int64)
Y = np.zeros((N_ST, NC), dtype=np.float32)
for c in range(NC):
    Y[:, c] = (np.arange(N_ST) % (4 + c) == 0).astype(np.float32)

members = ["m0", "m1", "m2"]
rid_img = {}
for j, m in enumerate(members):
    p = rng.rand(N_ST, PER, NC).astype(np.float64) * 0.6 + 0.05
    for c in range(NC):
        p[:, :, c] += (0.12 + 0.02 * j) * Y[:, c][:, None]
    rid_img[m] = np.clip(p, 0, 1).reshape(N_ST * PER, NC)

per_class = {c: list(members) for c in range(1, NC + 1)}
base = A.baseline_scores(rid_img, study_ids, sidx, per_class)
bags = A.study_bags(sidx, N_ST)
kmax = max(len(b) for b in bags)

worst = 0.0
for c in [1, 5, 10]:
    X, M, _ = A.build_class_tensor(rid_img, per_class[c], c, bags, N_ST, kmax)
    untrained = A.apply_pool(A.AttnPool(X.shape[-1], 8), X, M)
    # AUC 只看排序，sigmoid 单调不影响
    a_base = A._one_auc(base[:, c - 1], Y[:, c - 1])
    a_init = A._one_auc(untrained, Y[:, c - 1])
    worst = max(worst, abs(a_init - a_base))
chk(worst < 1e-9, f"逐类 AUC 最大偏差 {worst:.2e} < 1e-9")

print("[2] K=1 的 study 上注意力恒为 1，输出为线性")
single = np.array([0, 3, 7], dtype=np.int64)              # 只留单图 study
keep = np.isin(sidx, single)
remap = {int(s): i for i, s in enumerate(single)}
sidx1 = np.array([remap[int(s)] for s in sidx[keep]], dtype=np.int64)
ids1 = [study_ids[i] for i in single]
img1 = {m: rid_img[m][keep] for m in members}
bags1 = A.study_bags(sidx1, len(single))
X1, M1, _ = A.build_class_tensor(img1, per_class[3], 3, bags1, len(single), 1)
mdl = A.AttnPool(X1.shape[-1], 8)
with torch.no_grad():
    s, att = mdl(torch.from_numpy(X1), torch.from_numpy(M1))
chk(bool((att[:, 0] == 1).all()), "单图 study 的注意力权重全为 1")
with torch.no_grad():
    lin = (torch.from_numpy(X1)[:, 0, :] @ mdl.v.weight.squeeze(0) + mdl.v.bias).numpy()
chk(np.allclose(s.numpy(), lin, atol=1e-6), "输出 == vᵀx + b（无多余动作）")

print("[3] SubjRefine α=1 时逐位恒等")
mB = A.SubjRefine(NC)
P = rng.rand(5, 4, NC).astype(np.float32)
mask = np.ones((5, 4), dtype=bool)
mask[4, 2:] = False
with torch.no_grad():
    out, b = mB(torch.from_numpy(P), torch.from_numpy(mask))
chk(float((out - torch.from_numpy(P)).abs().max()) == 0.0, "α=1 输出与输入逐位相同")
chk(np.allclose(b.sum(-1).numpy(), 1.0, atol=1e-6), "注意力权重每行和为 1")

print("[4] SubjRefine 在同患者标签一致的合成集上必须学得动")
NB, JP = 300, 4
Psub = np.zeros((NB * JP, NC))
Ysub = np.zeros((NB * JP, NC))
true = np.zeros((NB, NC))
for i in range(NB):
    base_p = rng.rand(NC) * 0.4 + 0.05
    lbl = (rng.rand(NC) < 0.4).astype(float)
    true[i] = base_p + 0.35 * lbl                       # 患者级共同成分
    for j in range(JP):
        noisy = np.clip(true[i] + rng.randn(NC) * 0.06, 0, 1)   # 每个 study 各带噪声
        Psub[i * JP + j] = noisy
        Ysub[i * JP + j] = lbl                          # 同患者标签一致
bag_list = [list(range(i * JP, (i + 1) * JP)) for i in range(NB)]
a_before = A.macro_auc(Psub, Ysub.astype(np.float32))
m2 = A.train_subject(Psub, Ysub.astype(np.float32), bag_list, cap=JP,
                     epochs=150, lr=0.1, seed=0)
ref = A.apply_subject(m2, Psub, bag_list)
a_after = A.macro_auc(ref, Ysub.astype(np.float32))
with torch.no_grad():
    al = m2.alpha.clamp(0, 1).numpy()
print(f"     α 均值 {al.mean():.3f}（1.0=不平滑，0=全用组均值）  "
      f"AUC {a_before:.4f} → {a_after:.4f}")
chk(a_after > a_before + 0.005, f"平滑真的涨了（+{a_after-a_before:.4f}）")
chk(al.mean() < 0.95, f"α 明显离开 1（{al.mean():.3f}），不是恒等")
chk(np.allclose(al, al), "α 没有 NaN")

print("[5] 患者重叠必须被拦住")
try:
    A.assert_disjoint({"p1", "p2"}, {"p2", "p3"})
    chk(False, "重叠时应当 SystemExit")
except SystemExit as e:
    chk(e.code == 4, f"重叠 → SystemExit(4)（实际 {e.code}）")
import io
import contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    A.assert_disjoint({"p1"}, {"p2"})
chk("不重叠" in buf.getvalue(), "不重叠时正常通过并打印")

print("[6] write_submission_like_base 在恒等分数下逐字节复现底座")
for eol_name, eol in (("CRLF", "\r\n"), ("LF", "\n")):
    d = Path(tempfile.mkdtemp())
    bcsv = d / "base.csv"
    subs = ["p0", "p0", "p1", "p1"]
    with bcsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator=eol)
        w.writerow(A.HEADER)
        for i in range(N_ST):
            for c in range(1, NC + 1):
                w.writerow([subs[i % 4], study_ids[i], c, f"{base[i, c-1]:.6f}"])
    outp = A.write_submission_like_base(bcsv, base, study_ids, d / "out.csv")
    chk(outp.read_bytes() == bcsv.read_bytes(),
        f"{eol_name}：恒等分数写出的 CSV 与底座逐字节相同")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] attn_agg {ok} 项通过，{fail} 项失败")
sys.exit(0 if fail == 0 else 1)
