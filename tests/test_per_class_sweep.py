"""tests/test_per_class_sweep.py — 钉住「逐类换成员实测」这条新能力

2026-11-02 的教训：只拿「单模逐类 AUC 谁高」就换成员，换出来的东西
  · 单模 AUC 高的那个在融合里不一定高（c8 单模最强 i04 = 0.7317，而现融合已经 0.7306）
  · `--replace` 是成员级的，一次会动 4 个类，目标类涨了另外三类塌了

所以需要一条「直接量融合 AUC」的通道。这个测试用一个**有已知答案**的合成集：
  · c3 里 A 很强、B 很弱，池里还有 D 在 c3 上也很强 → 正确改动是 B→D
  · c5 里所有候选都比现状差 → 不该有任何 adoptable
并验配对 patient-cluster bootstrap 的方向（真增益时区间下界应 > 0）。
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable
DIAG = REPO / "ops" / "agg_diagnose.py"

ok = fail = 0


def chk(cond, msg):
    global ok, fail
    if cond:
        ok += 1
        print(f"  ✅ {msg}")
    else:
        fail += 1
        print(f"  ❌ {msg}")


tmp = Path(tempfile.mkdtemp(prefix="sweep_"))
rng = np.random.default_rng(7)

N_STUDY, PER = 600, 2
N_IMG = N_STUDY * PER
study_ids = [f"s{i:04d}" for i in range(N_STUDY)]
# 每个患者 2 个 study —— bootstrap 必须按 patient 聚类，按 study 会把区间算窄
subjects = [f"p{i // 2:04d}" for i in range(N_STUDY)]

Y = np.zeros((N_STUDY, 10))
Y[:, 2] = (np.arange(N_STUDY) % 5 == 0)              # c3 阳性 120
Y[:, 4] = (np.arange(N_STUDY) % 4 == 0)              # c5 阳性 150
Y[:, 8] = (np.arange(N_STUDY) % 4 == 0)              # c9 阳性 150

lbl = tmp / "valid.csv"
with lbl.open("w", encoding="utf-8", newline="") as f:
    f.write("Subject_id,Study_id,Predict_class,Probability\n")
    for i, s in enumerate(study_ids):
        pos = [str(c + 1) for c in range(10) if Y[i, c] > 0]
        f.write(f"{subjects[i]},{s},{';'.join(pos) if pos else ''},0.5\n")

sidx = np.repeat(np.arange(N_STUDY), PER).astype(np.int32)
# 信号别做到饱和：一旦 AUC 都顶到 0.99，「换成员」的 Δ 就只剩三位小数，
# 测不出「最强/最弱」的排序对错（第一版就是这么白测的）。
P = {}
for m in ("A", "B", "D", "E"):
    P[m] = rng.random((N_STUDY, 10)).astype(np.float32)
P["A"][:, 2] += 0.25 * Y[:, 2]                       # A 在 c3 中等偏强
P["D"][:, 2] += 0.35 * Y[:, 2]                       # D 比 A 更强，且不在 c3 的成员表里
P["B"][:, 2] += 0.01 * Y[:, 2]                       # B 在 c3 上几乎没信号 → 短板
P["E"][:, 2] += 0.02 * Y[:, 2]
# c5：B 特别强，所以 c5 上任何「换掉 B」都必然掉分 —— 这一类的正确结论是「别动」
P["B"][:, 4] += 0.60 * Y[:, 4]
P["A"][:, 4] += 0.05 * Y[:, 4]
P["D"][:, 4] += 0.05 * Y[:, 4]
P["E"][:, 4] += 0.05 * Y[:, 4]
# c9：A / D / E 各自只有一点**独立**信号，谁也不比谁强 → 「换掉」等于平手，
# 但「把 E 加进来」能把三份独立噪声平均掉 —— 这一类的正确动作是"加"不是"换"
P["A"][:, 8] += 0.22 * Y[:, 8]
P["D"][:, 8] += 0.22 * Y[:, 8]
P["E"][:, 8] += 0.22 * Y[:, 8]
for m in P:
    P[m] = np.clip(P[m], 0, 1)

store = {"study_ids": np.array(study_ids, dtype=str),
         "n_images": np.array([PER] * N_STUDY, dtype=np.int32),
         "study_idx": sidx}
for m, p in P.items():
    store[f"{m}__img"] = np.repeat(p, PER, axis=0).astype(np.float32)
    store[f"{m}__probs"] = p
    store[f"{m}__meta"] = np.array(json.dumps({"fp16_mb": 10.0, "agg_trained": "mean"}))
np.savez_compressed(tmp / "v.npz", **store)

# c3 = [A, B]（B 是短板，池里有 D 可换）
# c5 = [A, B]（B 在 c5 上跟 A 差不多，「换」没有真增益）
pc = {f"c{c}": ["A"] for c in range(1, 11)}
pc["c3"] = ["A", "B"]
pc["c5"] = ["A", "B"]
pc["c9"] = ["A", "D"]
pc_json = tmp / "pc.json"
pc_json.write_text(json.dumps({"per_class_members": pc}, ensure_ascii=False),
                   encoding="utf-8")

rep = tmp / "r.json"
print("[1] 跑 --per-class-sweep（含 300 轮配对 bootstrap）")
p = subprocess.run([PY, str(DIAG), "--npz", str(tmp / "v.npz"),
                    "--labels-csv", str(lbl), "--per-class-json", str(pc_json),
                    "--per-class-sweep", "--sweep-bootstrap", "300",
                    "--sweep-min-gain", "0.01", "--sweep-topk", "3",
                    "--out", str(rep)],
                   capture_output=True, text=True, encoding="utf-8")
chk(p.returncode == 0, f"rc=0（实际 {p.returncode}）")
if p.returncode != 0:
    print(p.stdout[-3000:]); print(p.stderr[-3000:]); sys.exit(1)

d = json.loads(rep.read_text(encoding="utf-8"))
swp = d["per_class_sweep"]
chk(swp is not None, "报告里有 per_class_sweep")
rows = {r["class"]: r for r in swp["rows"]}
chk(len(rows) == 10, "10 个类都有行")

print("[2] c3：短板 B 换成池里的 D 应该排第一")
r3 = rows[3]
chk(r3["current_members"] == ["A", "B"], f"c3 现状成员 {r3['current_members']}")
v0 = r3["variants"][0]
chk(v0["old"] == "B" and v0["new"] == "D",
    f"Top1 是 B→D（实际 {v0['old']}→{v0['new']}）")
chk(v0["delta"] > 0.02, f"Δ={v0['delta']:+.4f} 明显为正")
chk("ci95" in v0, "带 bootstrap 区间")
lo, hi = v0["ci95"]
chk(lo > 0, f"真增益时 Δ AUC 的区间下界 > 0（95%[{lo:+.4f},{hi:+.4f}]）")
chk(lo < v0["delta"] < hi, f"点估计 {v0['delta']:+.4f} 落在区间内（同量纲才可信）")
chk(len(r3["adoptable"]) >= 1, f"c3 有过门槛的方案 {len(r3['adoptable'])} 个")

print("[3] c5：B 是这一类的最强者，任何改动都该是负的 → 0 个可采纳")
r5 = rows[5]
neg = all(v["delta"] < 0 for v in r5["variants"])
top5 = r5["variants"][0]
what5 = ("加 " + top5["new"]) if top5["kind"] == "add" else f"{top5['old']}→{top5['new']}"
chk(neg, f"c5 全部候选 Δ<0（Top1 {what5} Δ={top5['delta']:+.4f}）")
chk(len(r5["adoptable"]) == 0, f"c5 adoptable 应为 0（实际 {len(r5['adoptable'])}）")

print("[3b] c9：三个成员各只有一份独立弱信号 → 正确动作是「加」而不是「换」")
r9 = rows[9]
kinds = {v["kind"] for v in r9["variants"]}
chk("add" in kinds, f"变体里包含 add（实际 kinds={sorted(kinds)}）")
v9 = r9["variants"][0]
chk(v9["kind"] == "add",
    f"c9 的 Top1 是「加」（实际 {v9['kind']} {v9['old']}→{v9['new']}）")
chk(v9["new"] == "E", f"加的是 E（实际 {v9['new']}）")
chk(v9["old"] is None, "add 变体的 old 是 None（口径标记）")
chk(v9["delta"] > 0.01, f"Δ={v9['delta']:+.4f} 为正")
lo9, hi9 = v9["ci95"]
chk(lo9 > 0, f"区间下界 > 0（95%[{lo9:+.4f},{hi9:+.4f}]）")
chk(any(a["kind"] == "add" for a in r9["adoptable"]),
    f"adoptable 里含 add 方案（{len(r9['adoptable'])} 个）")
best_rep = max((v["delta"] for v in r9["variants"] if v["kind"] == "replace"),
               default=float("-inf"))
chk(best_rep < v9["delta"],
    f"同类里最好的「换」{best_rep:+.4f} < 最好的「加」{v9['delta']:+.4f}")

print("[4] 单成员类：没有可换的东西")
r1 = rows[1]
chk(r1["n_members"] == 1 and r1["n_variants"] == 0,
    f"c1 只有 1 个成员，变体数 {r1['n_variants']}")
chk(r1["best_single"] is not None, "仍然给出最强单模作参考")

print("[5] 单模 ≠ 融合：best_single 与 current_auc 是两个不同的数")
r3 = rows[3]
chk(r3["best_single"]["rid"] == "D", f"c3 最强单模是 D（{r3['best_single']['rid']}）")
chk(abs(r3["best_single"]["auc"] - r3["current_auc"]) > 1e-6,
    f"单模 {r3['best_single']['auc']:.4f} ≠ 融合 {r3['current_auc']:.4f}")

print("[6] 不开 bootstrap 时不该有 ci95 字段，也不该崩")
p2 = subprocess.run([PY, str(DIAG), "--npz", str(tmp / "v.npz"),
                     "--labels-csv", str(lbl), "--per-class-json", str(pc_json),
                     "--per-class-sweep", "--sweep-topk", "2"],
                    capture_output=True, text=True, encoding="utf-8")
chk(p2.returncode == 0, f"rc=0（实际 {p2.returncode}）")
chk("配对 patient-cluster bootstrap 0 轮" in p2.stdout, "日志写明 0 轮")
chk("95%[" not in p2.stdout, "没有残留的区间字样")

print("[7] 不给 --per-class-json 必须 rc=4")
p3 = subprocess.run([PY, str(DIAG), "--npz", str(tmp / "v.npz"),
                     "--labels-csv", str(lbl), "--per-class-sweep"],
                    capture_output=True, text=True, encoding="utf-8")
chk(p3.returncode == 4, f"rc=4（实际 {p3.returncode}）")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] 逐类换成员实测 {ok} 项通过，{fail} 项失败")
sys.exit(0 if fail == 0 else 1)
