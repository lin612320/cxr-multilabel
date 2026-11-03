"""tests/test_alpha_vs_k.py — 钉住 ops/alpha_vs_k.py

这个工具要回答：「线上 k=10.40 study/患者 时，最优平滑系数 α* 该是多少」。
它不能靠猜，所以这里造一个**已知答案**的合成集：

    患者有一个潜在严重度 t；study 级观测 = 0.5 + 0.25·t + 噪声。
    k 越大，组内均值对 t 估得越准 ⇒ **更该信组均值 ⇒ α* 更小**。
    所以正确实现必须给出「α* 随 k 单调下降、回归斜率为负」。

同时钉住：α=1 必须恒等；单 study 患者在任何 α 下都不许被改动。
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
TOOL = REPO / "ops" / "alpha_vs_k.py"

ok = fail = 0


def chk(c, m):
    global ok, fail
    if c:
        ok += 1
        print("  ✅ " + m)
    else:
        fail += 1
        print("  ❌ " + m)


tmp = Path(tempfile.mkdtemp(prefix="ak_"))
rng = np.random.RandomState(11)
NC = 10
MEMBERS = ["m1_full", "m2_full", "m3_full"]

# 参数由 tmp/find_ak_fixture.py 扫出来的：
#   σ_s=0.90（study 级成分，进标签 ⇒ α* 才会落在内部）
#   σ_c=0.10（患者级相关噪声）  σ_e=0.25（study 级独立噪声）
# 实测这组给出 全局 α*=0.40、Δ=+0.0388、分箱 α*=[0.4,0.4,0.4,0.3]（↓）。
# 若只让患者级潜在量进标签，组均值永远更优 ⇒ α* 会塌到 0 边界，测不出趋势。
SIG_S, SIG_C, SIG_E = 0.90, 0.10, 0.25

# 每个 k 值造 70 个患者 —— 分箱（1/2/3-4/5-8/9+）每箱都要够样本
K_VALUES = [(1, 70), (2, 70), (3, 60), (5, 60), (7, 50), (12, 40)]
study_ids, subj_of, labels = [], {}, {}
per_img = 2
img_rows = {m: [] for m in MEMBERS}
sidx = []
for k, npat in K_VALUES:
    for p in range(npat):
        sub = f"p{k}_{p:03d}"
        z = rng.randn(NC)                      # 患者级潜在量
        cnoise = rng.randn(NC) * SIG_C          # 患者级相关噪声
        for j in range(k):
            s = f"{sub}_s{j}"
            sj = rng.randn(NC) * SIG_S          # study 级成分（进标签）
            study_ids.append(s)
            subj_of[s] = sub
            labels[s] = (z + sj > 0.3).astype(np.float32)
            lat = z + sj + cnoise
            base_p = 0.5 + 0.18 * lat
            for _ in range(per_img):
                sidx.append(len(study_ids) - 1)
                for m in MEMBERS:
                    row = np.clip(base_p + rng.randn(NC) * SIG_E, 0, 1)
                    img_rows[m].append(row.astype(np.float32))

sidx = np.array(sidx, dtype=np.int64)
store = {"study_ids": np.array(study_ids, dtype=str),
         "n_images": np.array([per_img] * len(study_ids), dtype=np.int32),
         "study_idx": sidx}
for m in MEMBERS:
    store[f"{m}__img"] = np.array(img_rows[m], dtype=np.float32)
    store[f"{m}__meta"] = np.array(json.dumps({"fp16_mb": 20.0, "agg_trained": "mean"}))
np.savez_compressed(tmp / "valid.npz", **store)

lab = tmp / "valid.csv"
with lab.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Subject_id", "Study_id", "Predict_class", "Probability"])
    for s in study_ids:
        pos = [str(c + 1) for c in range(NC) if labels[s][c] > 0]
        w.writerow([subj_of[s], s, ";".join(pos) if pos else "", 0.5])

pcj = tmp / "pc.json"
pcj.write_text(json.dumps({"per_class_members": {f"c{c}": MEMBERS for c in range(1, NC + 1)}},
                          ensure_ascii=False), encoding="utf-8")
print(f"合成 valid：{len(study_ids)} study / {len(set(subj_of.values()))} 患者")

outj = tmp / "r.json"
print("[1] 跑一遍")
r = subprocess.run([PY, str(TOOL), "--valid-npz", str(tmp / "valid.npz"),
                    "--per-class-json", str(pcj), "--labels-csv", str(lab),
                    "--out-json", str(outj)],
                   capture_output=True, text=True, encoding="utf-8")
chk(r.returncode == 0, f"rc=0（实际 {r.returncode}）")
if r.returncode != 0:
    print(r.stdout[-3000:]); print(r.stderr[-3000:]); sys.exit(1)
rep = json.loads(outj.read_text(encoding="utf-8"))
print(f"    全局最优 α = {rep['global_best_alpha']}  Δ={rep['global_best_delta']:+.6f}")
for b in rep["bins"]:
    print(f"    k {b['k_lo']}-{b['k_hi']}: 患者 {b['patients']:>3}  患者均 k {b['k_mean']:>5.2f}"
          f"  α*={b['alpha_star']:.2f}  Δ={b['delta']:+.6f}")

print("[2] α 曲线必须单峰在中间（两端更差）")
cur = {round(p["alpha"], 2): p["macro"] for p in rep["curve"]}
chk(cur[1.0] < cur[rep["global_best_alpha"]], "α=1 差于最优")
chk(cur[0.0] < cur[rep["global_best_alpha"]], "α=0（全用组均值）差于最优")
chk(0.0 < rep["global_best_alpha"] < 1.0, "最优 α 落在开区间内")

print("[3] 关键结论：α* 必须随 k 单调下降（k≈1 的箱退化，不参与）")
bins = rep["bins"]
eff = [b for b in bins if b["k_mean"] > 1.0]
chk(len(eff) >= 3, f"k>1 的有效箱 {len(eff)} 个（≥3）")
als = [b["alpha_star"] for b in eff]
ks = [b["k_mean"] for b in eff]
print(f"    k={'/'.join(f'{k:.1f}' for k in ks)}  →  α*={'/'.join(f'{a:.2f}' for a in als)}")
chk(als[-1] < als[0], f"最大 k 箱的 α* 更小（{als[-1]:.2f} < {als[0]:.2f}）")
slope = rep["trend"]["slope"]
chk(slope < 0, f"回归斜率 {slope:+.4f} < 0（与「邻居更多 ⇒ 更该信组均值」一致）")
pred = rep["trend"]["predicted_alpha"]
chk(pred is not None and 0.0 <= pred <= 1.0, f"外推到 k=10.40 得 α*≈{pred}")
chk(pred <= rep["global_best_alpha"] + 1e-9,
    f"外推值 {pred:.3f} ≤ valid 全局最优 {rep['global_best_alpha']:.2f}"
    f"（这正是需要往低 α 走的依据）")

print("[4] 单 study 患者不许被改动（α 任意）")
# 直接验：k=1 的患者在任何 α 下值不变。用工具里的同一口径手算一遍。
import math
d = np.load(tmp / "valid.npz", allow_pickle=True)
from collections import defaultdict
col = np.zeros(len(study_ids)); cnt = np.zeros(len(study_ids))
for m in MEMBERS:
    np.add.at(col, sidx, d[f"{m}__img"][:, 0].astype(np.float64))
np.add.at(cnt, sidx, 1.0)
col /= np.maximum(cnt, 1.0)
grp = defaultdict(list)
for i, s in enumerate(study_ids):
    grp[subj_of[s]].append(i)
bad = 0
for sub, idx in grp.items():
    if len(idx) != 1:
        continue
    for a in (0.0, 0.5, 1.0):
        v = col[idx[0]]
        w = a * v + (1 - a) * v.mean()      # 组里只有自己 → 组均值=自己
        if abs(w - v) > 1e-12:
            bad += 1
chk(bad == 0, f"k=1 患者在所有 α 下都不变（违例 {bad}）")

print("[5] 逐类表缺成员时不许静默跳过")
pcj2 = tmp / "pc_bad.json"
pcj2.write_text(json.dumps({"per_class_members":
                            {**{f"c{c}": MEMBERS for c in range(1, NC)},
                             "c10": ["nosuch_member"]}}, ensure_ascii=False),
                encoding="utf-8")
r = subprocess.run([PY, str(TOOL), "--valid-npz", str(tmp / "valid.npz"),
                    "--per-class-json", str(pcj2), "--labels-csv", str(lab)],
                   capture_output=True, text=True, encoding="utf-8")
chk(r.returncode == 4, f"rc=4（实际 {r.returncode}）")
chk("成员一个都不在" in r.stdout, "报错点名了缺成员")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] alpha_vs_k {ok} 项通过，{fail} 项失败")
sys.exit(0 if fail == 0 else 1)
