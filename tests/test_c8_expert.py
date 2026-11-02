"""c8 作业的端到端冒烟：造合成 npz/标签/逐类表，
跑 ops/agg_diagnose.py --member-class-table，再把 .sh 里那段「池内裁决」真的跑一遍。

要验证的是三件容易写错的事：
  1. member_class_table 里 per_class 的 JSON 键是字符串 "8" 而不是 8；
  2. n_study 真的被写进报告（Hanley–McNeil 那行要用它）；
  3. 裁决脚本能正确认出「c8 列里最弱的成员」和「池里 c8 列之外最强的成员」，
     并且并集判断（是否零体积增长）与事实一致。
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

PY = sys.executable
ROOT = Path(__file__).resolve().parents[1]
ok = fail = 0


def chk(cond, msg):
    global ok, fail
    if cond:
        ok += 1
        print(f"  ✅ {msg}")
    else:
        fail += 1
        print(f"  ❌ {msg}")


tmp = Path(tempfile.mkdtemp(prefix="c8smoke_"))
rng = np.random.default_rng(0)

N_STUDY = 300
N_IMG_PER = 2
study_ids = [f"s{i:04d}" for i in range(N_STUDY)]
subjects = [f"p{i//2:04d}" for i in range(N_STUDY)]   # 两 study 同一患者

# 标签：c8 有 43 个阳性；c1 只有 3 个（噪声档）；c6 也给一些
Y = np.zeros((N_STUDY, 10))
Y[:, 7] = (np.arange(N_STUDY) % 7 == 0).astype(int)      # c8 阳性
Y[:, 5] = (np.arange(N_STUDY) % 11 == 0).astype(int)
Y[:3, 0] = 1.0                                            # c1 只有 3 个阳性

lbl = tmp / "valid.csv"
with lbl.open("w", encoding="utf-8", newline="") as f:
    f.write("Subject_id,Study_id,Predict_class,Probability\n")
    for i, s in enumerate(study_ids):
        pos = [str(c + 1) for c in range(10) if Y[i, c] > 0]
        f.write(f"{subjects[i]},{s},{';'.join(pos) if pos else ''},0.5\n")

# 四个成员：good 在 c8 上很强，weak 在 c8 上很弱，pool 里还有两个 c8 列之外的
members = ["aa_good", "bb_weak", "cc_mid", "dd_out", "ee_out2"]
img_rows = N_STUDY * N_IMG_PER
sidx = np.repeat(np.arange(N_STUDY), N_IMG_PER).astype(np.int32)

store = {
    "study_ids": np.array(study_ids, dtype=str),
    "n_images": np.array([N_IMG_PER] * N_STUDY, dtype=np.int32),
    "study_idx": sidx,
}
strength = {"aa_good": 2.6, "bb_weak": 0.0, "cc_mid": 1.2, "dd_out": 3.4, "ee_out2": 1.6}
for m in members:
    P = rng.random((N_STUDY, 10)).astype(np.float32) * 0.4 + 0.05
    # 别用会饱和的强度：一旦都 clip 到 1.0，几个成员在 c8 上就打平了，
    # 那这条冒烟就测不出「最强/最弱」的解析对不对。
    P[:, 7] = np.clip(P[:, 7] + strength[m] * 0.08 * Y[:, 7], 0, 1)
    P[:, 5] = np.clip(P[:, 5] + 1.0 * 0.08 * Y[:, 5], 0, 1)
    P = np.clip(P, 0, 1)
    store[f"{m}__img"] = np.repeat(P, N_IMG_PER, axis=0).astype(np.float32)
    store[f"{m}__probs"] = P
    store[f"{m}__meta"] = np.array(json.dumps({"fp16_mb": 20.0, "agg_trained": "mean"}))
np.savez_compressed(tmp / "valid.npz", **store)

# 逐类表：c8 列 = aa_good / bb_weak / cc_mid 三个（故意把最弱的 bb_weak 放进去）
pc = {f"c{c}": ["aa_good"] for c in range(1, 11)}
pc["c8"] = ["aa_good", "bb_weak", "cc_mid"]
pc_json = tmp / "pc.json"
pc_json.write_text(json.dumps({"per_class_members": pc}, ensure_ascii=False), encoding="utf-8")

rep = tmp / "report.json"
print("[1] 跑 agg_diagnose --member-class-table")
p = subprocess.run([PY, str(ROOT / "ops/agg_diagnose.py"),
                    "--npz", str(tmp / "valid.npz"),
                    "--labels-csv", str(lbl),
                    "--per-class-json", str(pc_json),
                    "--member-class-table",
                    "--out", str(rep)],
                   capture_output=True, text=True, encoding="utf-8")
chk(p.returncode == 0, f"rc=0（实际 {p.returncode}）")
if p.returncode != 0:
    print(p.stdout[-3000:]); print(p.stderr[-3000:]); sys.exit(1)

d = json.loads(rep.read_text(encoding="utf-8"))
mct = d["member_class_table"]
chk(mct is not None, "报告里有 member_class_table")
print("[2] 报告结构")
chk("n_study" in mct and mct["n_study"] == N_STUDY,
    f'n_study 写进报告了（{mct.get("n_study")}）')
chk(mct["positives"][7] == int(Y[:, 7].sum()),
    f'c8 阳性数正确（{mct["positives"][7]}）')
row0 = mct["rows"][0]
chk("8" in row0["per_class"], 'per_class 的键是字符串 "8"（JSON 行为）')
chk("class_best" in mct and 8 in {int(k) for k in mct["class_best"]},
    "class_best 的键能按整数取")

tbl = {r["rid"]: r["per_class"]["8"] for r in mct["rows"]}
chk(tbl["aa_good"] > tbl["bb_weak"], f'构造生效：aa_good {tbl["aa_good"]:.3f} > bb_weak {tbl["bb_weak"]:.3f}')

print("[3] 池内裁决逻辑（与 .sh 里那段同一份代码）")
C, NEED = 8, 0.01
cur = pc[f"c{C}"]
incul = [(tbl[m], m) for m in cur if m in tbl]
w_auc, w_rid = min(incul)
outc = [(a, r) for r, a in tbl.items() if r not in cur]
b_auc, b_rid = max(outc)
gain = b_auc - w_auc
chk(w_rid == "bb_weak", f"最弱成员解析正确（{w_rid}）")
chk(b_rid == "dd_out", f"池外最强成员解析正确（{b_rid}，应为 dd_out）")
chk(abs(b_auc - tbl["dd_out"]) < 1e-12, f"取到的是最强那个（{b_auc:.4f}）")
chk(gain >= NEED, f"Δ={gain:+.4f} ≥ 门槛 +{NEED}")
union = set()
for v in pc.values():
    union.update(v)
chk(b_rid not in union, "dd_out 不在并集里 —— 体积判定必须说「会增加」")
print(f"    （{b_rid} 在并集里？ {b_rid in union}）")

print("[4] c1 这种阳性极少的类要能被判成不可靠")
A, n1 = 0.73, mct["positives"][0]
n0 = mct["n_study"] - n1
q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
se = ((A * (1 - A) + (n1 - 1) * (q1 - A * A) + (n0 - 1) * (q2 - A * A)) / (n1 * n0)) ** 0.5
chk(se > 0.02, f"n1={n1} 时单模标准误 ±{se:.3f} 明显偏大")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] 冒烟通过 {ok} 项，失败 {fail} 项")
print(f"临时目录 {tmp}")
sys.exit(0 if fail == 0 else 1)
