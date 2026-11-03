"""tests/test_alpha_boot.py —— 钉住 ops/alpha_boot.py

这一批的判据只有一条：**「k 越大 α 越小」在数据上到底成不成立**。
所以测试必须先在合成集上证明工具能测出这个方向，再用它去看真数据；
否则真数据给出「α*=0.80」时，我分不清是真结论还是工具瞎了。

合成集的构造（参数沿用 test_alpha_vs_k 扫出来的那组）：
  患者级潜在量 z、study 级成分 s、患者级相关噪声 c、study 级独立噪声 e
  标签挂在 z + s 上 ⇒ **组内均值对 z 的估计随 k 变大而变准** ⇒ 大 k 更该信组均值
  所以正确实现必须给出：α*(k=9 的患者) < α*(混合) < 1.0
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
TOOL = REPO / "ops" / "alpha_boot.py"

from ops.alpha_boot import (  # noqa: E402
    BIN_EDGES, bin_of, k_hist, macro_auc_cols, reweight_probs, smooth_cols,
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
# 合成集的形状必须对应真实机制，否则测试会钉到错的方向上。三个坑都踩过：
#   ① 把 study 级成分当大信号写进标签、且打分里没有 study 级噪声
#      ⇒ 平滑一律有害、k 越大越有害（方向反了）
#   ② 标签只看患者级量 ⇒ 组均值永远最优 ⇒ α* 塌到 0 边界，测不出趋势
#   ③ 打分里完全没有 study 级信号 ⇒ 同一患者内无法区分 study ⇒ 同样塌到 α*=0
# 正确形状：标签 = 患者级 z（主导）+ 一点 study 级成分 s；打分 = z + 0.8·s + 较大噪声 e。
# 参数由 tmp/scan_ab_fixture.py 扫出来：α*(混合)=0.30、α*(k=9)=0.20、α*(k=1)=1.00。
SIG_Z, SIG_LAB_S, SIG_SIG, SIG_E = 1.0, 0.70, 0.80, 1.20


def make_fixture(seed=7):
    """返回 (cols, ids, subj_of, Y, k_of)。cols 是 {c: (n_study,)}。"""
    rng = np.random.RandomState(seed)
    plan = [(1, 90), (2, 60), (9, 30)]    # (每个患者的 study 数, 患者数)
    ids, subj_of, Y, k_of = [], {}, [], {}
    p_img = np.zeros((0, NC))
    for k, npat in plan:
        for p in range(npat):
            sub = f"p{k}_{p:03d}"
            z = rng.randn(NC) * SIG_Z
            for j in range(k):
                s = f"{sub}_s{j}"
                sj = rng.randn(NC) * SIG_LAB_S
                e = rng.randn(NC) * SIG_E
                ids.append(s)
                subj_of[s] = sub
                Y.append((z + sj > 0.3).astype(np.float32))
                row = np.clip(0.5 + 0.18 * (z + SIG_SIG * sj + e), 0.001, 0.999)
                p_img = np.vstack([p_img, row])
            k_of[sub] = k
    cols = {c: p_img[:, c - 1].astype(np.float64) for c in range(1, NC + 1)}
    return cols, ids, subj_of, np.stack(Y), k_of


def alpha_star(cols, ids, subj_of, Y, rows, grid):
    best, bestv = None, -1.0
    for a in grid:
        sm = smooth_cols(cols, ids, subj_of, a)
        v = macro_auc_cols(sm, Y, rows)
        if v > bestv:
            best, bestv = a, v
    return best, bestv


GRID = [1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]

print("[1] 平滑的基本性质")
cols, ids, subj_of, Y, k_of = make_fixture()
a1 = smooth_cols(cols, ids, subj_of, 1.0)
chk(all(np.array_equal(a1[c], cols[c]) for c in cols), "α=1 逐位恒等")
a0 = smooth_cols(cols, ids, subj_of, 0.0)
grp = {}
for i, s in enumerate(ids):
    grp.setdefault(subj_of[s], []).append(i)
same = all(abs(a0[1][idx] - a0[1][idx[0]]).max() < 1e-12
           for idx in grp.values() if len(idx) > 1)
chk(same, "α=0 组内相等")
single = [i for i, s in enumerate(ids) if k_of[subj_of[s]] == 1]
a05 = smooth_cols(cols, ids, subj_of, 0.5)
chk(all(a05[1][i] == cols[1][i] for i in single), "单 study 患者在任何 α 下不变")

print()
print("[2] 分箱（1 / 2 / 3-4 / 5-8 / 9+）")
ks = np.array([1, 1, 2, 3, 4, 5, 8, 9, 40, 62])
h = k_hist(ks)
chk(list(h.astype(int)) == [2, 1, 2, 2, 3], f"直方图 {list(h.astype(int))}")
chk(list(bin_of(ks)) == [0, 0, 1, 2, 2, 3, 3, 4, 4, 4], "箱号")
chk(BIN_EDGES == (1, 2, 3, 5, 9), "箱边界与 alpha_vs_k 一致")

print()
print("[3] 按 test 的 k 分布重加权")
# test 里 9+ 远多于 valid ⇒ 大 k 的患者权重必须更高
w, info = reweight_probs(np.array([1] * 200 + [9] * 20), np.array([1] * 10 + [9] * 100))
chk(abs(w.sum() - 1.0) < 1e-9, f"权重归一（sum={w.sum():.6f}）")
chk(w[np.array([1] * 200 + [9] * 20) == 9][0] > w[0] * 3,
    f"大 k 权重更高（k=9 {w[-1]:.4f} vs k=1 {w[0]:.4f}）")
chk(all(x <= 10.0 + 1e-9 for x in info["ratio"]), "比例被截顶 10 倍")
w2, _ = reweight_probs(np.array([1] * 200), np.array([1] * 200))
chk(np.allclose(w2, 1.0 / 200), "两边分布相同 ⇒ 均匀权重")
w3, i3 = reweight_probs(np.array([1, 1]), np.array([40, 40]), cap=10.0)
chk(i3["disjoint"] is True and np.allclose(w3, 0.5),
    "分布完全不相交 ⇒ 退回均匀权重并打标 disjoint（不许静默当成 0.80）")

print()
print("[4] **核心方向**：k 越大，平滑越该往组均值靠")
kw = np.array([k_of[subj_of[s]] for s in ids])
rows_all = np.arange(len(ids))
rows_big = np.where(kw >= 9)[0]
rows_small = np.where(kw == 1)[0]
a_mix, v_mix = alpha_star(cols, ids, subj_of, Y, rows_all, GRID)
a_big, v_big = alpha_star(cols, ids, subj_of, Y, rows_big, GRID)
a_one, _ = alpha_star(cols, ids, subj_of, Y, rows_small, GRID)


def _auc(a, rows):
    return macro_auc_cols(smooth_cols(cols, ids, subj_of, a), Y, rows)


# 用「α=0.5 相对 α=1.0 的增益」做大 k / 混合集的对比：比比较 argmax 稳得多，
# 因为 argmax 会被网格粒度和平顶区吃掉。
gain_mix = _auc(0.5, rows_all) - _auc(1.0, rows_all)
gain_big = _auc(0.5, rows_big) - _auc(1.0, rows_big)
print(f"    混合集 α*={a_mix:.2f}  大 k 集 α*={a_big:.2f}  单 study 集 α*={a_one:.2f}   "
      f"α=0.5 增益：混合 {gain_mix:+.5f} / 大 k {gain_big:+.5f}")
chk(a_mix < 1.0, f"混合集上平滑有益且有内部最优（α*={a_mix}）")
chk(a_big < a_mix, f"大 k 集的最优 α **严格更低**（{a_big} < {a_mix}）")
chk(a_one == 1.0, f"只有单 study 患者时 α 无意义，最优点落在 α=1（{a_one}）")
chk(gain_big > gain_mix,
    f"同样压到 α=0.5，大 k 集受益更多（{gain_big:+.5f} > {gain_mix:+.5f}）")
v_by_alpha = {a: _auc(a, rows_small) for a in (1.0, 0.5, 0.0)}
chk(abs(v_by_alpha[1.0] - v_by_alpha[0.0]) < 1e-12, "单 study 患者：α 完全不起作用")

print()
print("[5] AUC 对拍（10 类等权）")
from sklearn.metrics import roc_auc_score  # noqa: E402
Yt = Y[rows_big]
mine = macro_auc_cols(cols, Y, rows_big)
ref = np.mean([roc_auc_score(Yt[:, c - 1], cols[c][rows_big])
               for c in range(1, NC + 1)])
chk(abs(mine - ref) < 1e-12, f"与手算一致（{mine:.6f}）")

# ---------------------------------------------------------------- 端到端
print()
print("[6] 端到端：合成 npz + 标签 + 底座，两个方案都要出数")
tmp = Path(tempfile.mkdtemp(prefix="ab_"))
n_img = 3
sidx, sids, view = [], [], []
for i, s in enumerate(ids):
    for _ in range(n_img):
        sidx.append(i)
        view.append(0)
    sids.append(s)
img = np.repeat(np.array([[cols[c][i] for c in range(1, NC + 1)]
                          for i in range(len(ids))]), n_img, axis=0)
np.savez(tmp / "valid.npz", study_idx=np.array(sidx), study_ids=np.array(sids),
         view_idx=np.array(view), m1__img=img.astype(np.float32),
         m2__img=np.clip(img * 0.9 + 0.05, 0, 1).astype(np.float32))
lab = tmp / "labels.csv"
with lab.open("w", encoding="utf-8", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["Subject_id", "Study_id", "Predict_class"])
    for i, s in enumerate(ids):
        pos = [str(c) for c in range(1, NC + 1) if Y[i][c - 1] > 0.5]
        wr.writerow([subj_of[s], s, ";".join(pos)])
pj = tmp / "pc.json"
pj.write_text(json.dumps({"per_class_members": {f"c{c}": ["m1", "m2"] for c in range(1, NC + 1)}}),
              encoding="utf-8")
# 底座：让 test 侧 k 分布明显偏大（k=9 患者为主）
base = tmp / "base.csv"
with base.open("w", encoding="utf-8", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["Subject_id", "Study_id", "Predict_class", "Probability"])
    for j in range(40):
        for j2 in range(9):
            for c in range(1, NC + 1):
                wr.writerow([f"t{j}", f"t{j}_s{j2}", c, "0.500000"])

r = subprocess.run([PY, str(TOOL), "--valid-npz", str(tmp / "valid.npz"),
                    "--per-class-json", str(pj), "--labels-csv", str(lab),
                    "--base-csv", str(base), "--boot", "40",
                    "--grid", "1.0,0.8,0.5", "--out-json", str(tmp / "o.json")],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
chk(r.returncode == 0, f"rc=0（实际 {r.returncode}）{r.stdout[-400:] if r.returncode else ''}")
if r.returncode == 0:
    rep = json.loads((tmp / "o.json").read_text(encoding="utf-8"))
    chk(rep["scheme_a"]["boot"] == 40, "方案 A 跑完")
    chk(rep["scheme_b"] is not None and rep["scheme_b"]["best"] in (1.0, 0.8, 0.5),
        f"方案 B 出了最优 α（{rep['scheme_b']['best'] if rep['scheme_b'] else None}）")
    chk(rep["test_patients"] == 40, f"test 患者数 {rep['test_patients']}")
    chk(rep["test_k_mean"] is not None and abs(rep["test_k_mean"] - 9.0) < 1e-9,
        f"test k 均值 {rep['test_k_mean']}")
    chk("weight_info" in rep["scheme_b"], "重加权比例进了报告")

print()
print("[7] 缺 --base-csv 时方案 B 跳过而不是崩")
r = subprocess.run([PY, str(TOOL), "--valid-npz", str(tmp / "valid.npz"),
                    "--per-class-json", str(pj), "--labels-csv", str(lab),
                    "--boot", "10", "--grid", "1.0,0.8"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
chk(r.returncode == 0, f"rc=0（实际 {r.returncode}）")
chk("方案 B 跳过" in r.stdout, "明确说了跳过原因")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] alpha_boot {ok} 项通过，{fail} 项失败")
sys.exit(0 if fail == 0 else 1)
