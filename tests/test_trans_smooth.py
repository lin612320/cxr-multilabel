"""tests/test_trans_smooth.py —— 钉住 ops/trans_smooth.py

这一批只在转导轴上做东西，所以测试必须钉住：
1. **同患者邻居必须被排除**（否则 kNN 退化成「同患者组均值」，就等于什么都没做）；
2. **符号自适应**在组内 50/50 分裂时必须完全不动、全在同一边时必须等于满 α；
3. α=1 恒等、出件 CRLF 与完整性。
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
TOOL = REPO / "ops" / "trans_smooth.py"

from ops.trans_smooth import (  # noqa: E402
    HEADER, group_mean_smooth, groups_of, knn_smooth, macro_auc, patient_folds,
    sign_adaptive, write_like_base,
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
print("[1] 分组只取多 study 的患者")
ids = ["s0", "s1", "s2", "s3"]
subj_of = {"s0": "A", "s1": "A", "s2": "B", "s3": "C"}
g = groups_of(ids, subj_of)
chk(len(g) == 1 and list(g[0]) == [0, 1], f"只有 A 凑成组（{g}）")

print()
print("[2] 固定 α 平滑")
M = np.array([[0.9] * NC, [0.1] * NC, [0.5] * NC, [0.3] * NC])
chk(np.allclose(group_mean_smooth(M, g, 1.0), M), "α=1 恒等")
a0 = group_mean_smooth(M, g, 0.0)
chk(abs(a0[0, 0] - a0[1, 0]) < 1e-12, f"α=0 组内相等（{a0[0, 0]:.3f}）")
chk(np.allclose(a0[2:], M[2:]), "单 study 患者不动")
a8 = group_mean_smooth(M, g, 0.8)
chk(abs(a8[0, 0] - (0.8 * 0.9 + 0.2 * 0.5)) < 1e-12, f"α=0.8 手算一致（{a8[0, 0]:.4f}）")

print()
print("[3] 符号自适应 α")
# 组内全在同一边（都是高）→ 应等于满 α
M_same = np.array([[0.9] * NC, [0.7] * NC, [0.5] * NC])
g1 = [np.array([0, 1])]
s_same = sign_adaptive(M_same, g1, 0.8)
f_ref = group_mean_smooth(M_same, g1, 0.8)
chk(np.allclose(s_same, f_ref), "全在同一边 ⇒ 等于满 α 平滑")
# 组内 50/50 跨 0.5 → 这一组这一类完全不动
M_split = np.array([[0.9] * NC, [0.1] * NC, [0.5] * NC])
s_split = sign_adaptive(M_split, g1, 0.8)
chk(np.allclose(s_split[0], M_split[0]) and np.allclose(s_split[1], M_split[1]),
    "一半一半 ⇒ 组内完全不平滑（差异被当成真实异质性）")
chk(np.allclose(s_split[2], M_split[2]), "组外的 study 不动")
# α0=1 时恒等
chk(np.allclose(sign_adaptive(M_split, g1, 1.0), M_split), "α0=1 恒等")

print()
print("[4] kNN 必须排除同患者")
# A0/A1 完全一样；B 的向量不同。k=1 时：
#   若允许同患者 → 邻居是 A1（距离 0）→ A0 不变
#   若排除同患者 → 邻居是 B → A0 被拉向 B
Mk = np.zeros((3, NC))
Mk[0] = 0.9
Mk[1] = 0.9
Mk[2] = 0.1
ids_k = ["a0", "a1", "b0"]
subj_k = {"a0": "A", "a1": "A", "b0": "B"}
kn = knn_smooth(Mk, ids_k, subj_k, k=1, alpha=0.5)
chk(abs(kn[0, 0] - 0.5 * (0.9 + 0.1)) < 1e-12,
    f"A0 被拉向 B（{kn[0, 0]:.3f}），说明同患者的 A1 没被用")
chk(np.allclose(knn_smooth(Mk, ids_k, subj_k, k=1, alpha=1.0), Mk), "α=1 恒等")
# 单患者时无邻居可用 → 不能崩
Mone = np.array([[0.5] * NC, [0.6] * NC])
try:
    o = knn_smooth(Mone, ["x", "y"], {"x": "P", "y": "P"}, k=3, alpha=0.5)
    chk(True, "同患者互斥导致无邻居时不崩")
except Exception as exc:                                            # noqa: BLE001
    chk(False, f"同患者互斥时崩了：{exc}")

print()
print("[5] 按患者分折")
fl = patient_folds(ids, subj_of, 2, seed=0)
seen = {}
bad = False
for i, rows in enumerate(fl):
    for r in rows:
        sub = subj_of[ids[r]]
        if sub in seen and seen[sub] != i:
            bad = True
        seen[sub] = i
chk(not bad, "同一患者不出现在两个折里")
chk(sum(len(x) for x in fl) == len(ids), "折覆盖全部 study")

print()
print("[6] AUC 正确性")
y = np.array([[1.0], [0.0], [0.0], [1.0]])
vals = np.array([0.9, 0.1, 0.2, 0.8])
Mt = np.tile(vals[:, None], (1, NC))          # 10 类同信号
Yt = np.tile(y, (1, NC))
chk(abs(macro_auc(Mt, Yt) - 1.0) < 1e-12, f"完美分离 = 1.0（{macro_auc(Mt, Yt):.4f}）")

print()
print("[7] 出件：CRLF、行数、完整性")
tmp = Path(tempfile.mkdtemp(prefix="ts_"))
base = tmp / "base.csv"
with base.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, lineterminator="\r\n")
    w.writerow(HEADER)
    for s, p in (("s1", "P1"), ("s0", "P0")):
        for c in range(1, NC + 1):
            w.writerow([p, s, c, "0.500000"])
Mx = np.full((2, NC), 0.25)
# 与真实用法一致：order 取**底座的顺序**（s1 在前），值按同一顺序给
out = write_like_base(base, Mx, ["s1", "s0"], {"s0": "P0", "s1": "P1"}, "\r\n",
                      tmp / "o.csv")
raw = out.read_bytes()
crlf = raw.count(b"\r\n")
chk(crlf == 21, f"CRLF 行数应为 21（实际 {crlf}）")
rows = list(csv.reader(out.open(encoding="utf-8")))
chk(len(rows) == 21 and rows[0] == HEADER, "表头 + 20 行")
chk(rows[1][1] == "s1" and rows[1][3] == "0.250000", "顺序跟 base、值已更新")

print()
print("[8] CLI 端到端")
np.savez(tmp / "valid.npz",
         study_idx=np.array([0, 0, 1, 1]),
         study_ids=np.array(["s0", "s1", "s2", "s3"]),
         m1__img=np.random.RandomState(0).rand(4, NC))
lab = tmp / "labels.csv"
with lab.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Subject_id", "Study_id", "Predict_class"])
    for i, s in enumerate(["s0", "s1", "s2", "s3"]):
        w.writerow([f"P{i % 3}", s, "1" if i % 2 == 0 else ""])
pj = tmp / "pc.json"
pj.write_text(json.dumps({"per_class_members": {f"c{c}": ["m1"] for c in range(1, NC + 1)}}),
              encoding="utf-8")
r = subprocess.run([PY, str(TOOL), "--valid-npz", str(tmp / "valid.npz"),
                    "--per-class-json", str(pj), "--labels-csv", str(lab),
                    "--base-csv", str(base), "--out-dir", str(tmp / "emit"),
                    "--alpha-grid", "1.0,0.8", "--k-grid", "1,2",
                    "--seeds", "0", "--folds", "2", "--emit", "none",
                    "--out-json", str(tmp / "o.json")],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
chk(r.returncode == 0, f"rc=0（实际 {r.returncode}）{r.stderr[-300:] if r.returncode else ''}")
if r.returncode == 0:
    rep = json.loads((tmp / "o.json").read_text(encoding="utf-8"))
    chk(set(rep["results"]) == {"group", "sign", "knn", "rank"},
        f"四种方法都有（{list(rep['results'])}）")
    chk(rep["results"]["group"]["best_alpha"] in (1.0, 0.8), "group 选出 α")
    chk("best_k" in rep["results"]["knn"], "knn 选出 k")
    chk("best_alpha" in rep["results"]["rank"], "rank 选出 α")


print()
print("[10] 秩空间平滑：α=1 恒等、α=0 组内秩全等、只动组内")
from ops.trans_smooth import rank_smooth  # noqa: E402
M_r = np.tile(np.array([[0.9], [0.2], [0.5], [0.7]]), (1, NC))
M_r[:, 1] = np.array([0.1, 0.4, 0.5, 0.9])    # 第二类和第一类排序相反，确保逐类各算各的
g_r = [np.array([0, 1])]                      # 前两个是同一个患者
chk(np.array_equal(rank_smooth(M_r, g_r, 1.0), M_r), "α=1 逐位恒等")
r0 = rank_smooth(M_r, g_r, 0.0)
chk(abs(r0[0, 0] - r0[1, 0]) < 1e-12, f"α=0 组内秩全等（{r0[0, 0]:.4f}）")
chk(np.allclose(r0[2:], M_r[2:]), "组外的 study 不动")
r5 = rank_smooth(M_r, g_r, 0.5)
chk(0.0 < r5[0, 0] < 1.0 and 0.0 < r5[1, 0] < 1.0, "秩映射落在 (0,1) 内")

print()
print("[9] 表头列序（b1124m 就死在这：把列位置写死导致患者组=0、AUC 全 nan）")
from ops.trans_smooth import load_labels as _ll  # noqa: E402
hd = tmp / "real_order.csv"
with hd.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Dicom_id", "Subject_id", "Study_id", "ViewPosition", "Predict_class"])
    w.writerow(["pic_a", "subject_A", "study_1", "PA", "1"])
    w.writerow(["pic_a", "subject_A", "study_1", "PA", "2"])
    w.writerow(["pic_b", "subject_A", "study_2", "PA", "3"])
    w.writerow(["pic_c", "subject_B", "study_3", "AP", "4"])
_lab, _subj = _ll(hd)
chk(_subj.get("study_1") == "subject_A", f"study_1 → subject_A（实际 {_subj.get('study_1')}）")
chk(_subj.get("study_2") == "subject_A", "study_2 → subject_A")
chk(_subj.get("study_3") == "subject_B", "study_3 → subject_B")
chk(len(_subj) == 3, f"键是 study 而不是 subject（实际 {len(_subj)} 个键）")
chk(np.allclose(_lab["study_1"], [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]), "多标签行累加正确")
_g = groups_of(["study_1", "study_2", "study_3"], _subj)
chk(len(_g) == 1 and sorted(_g[0]) == [0, 1], f"subject_A 凑成一个组（{_g}）")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] trans_smooth {ok} 项通过，{fail} 项失败")
sys.exit(0 if fail == 0 else 1)
