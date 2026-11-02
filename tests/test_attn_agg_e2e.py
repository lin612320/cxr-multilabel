"""attn_agg.py 的端到端冒烟：造一份像真数据的三段 npz + 标签 + 逐类表 + 底座 CSV，
把 main() 整条跑通（不是只测零件）。

要验的是四件只有真跑才看得出来的事：
  1. 基线锚点：--expect-baseline 对得上才过，对不上必须 rc=4；
  2. train/valid 患者重叠必须被拦住（泄漏闸）；
  3. 三档（A / B / A+B）都报得出数，且 model 真的训过（不是恒等）；
  4. 出的 CSV 行数/study/换行符与底座一致，且确实改动了值。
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
ATTN = REPO / "ops" / "attn_agg.py"
BASE = REPO / "11.01作业/提交_20261101/submission.csv"

ok = fail = 0


def chk(c, m):
    global ok, fail
    if c:
        ok += 1
        print("  ✅ " + m)
    else:
        fail += 1
        print("  ❌ " + m)


if not BASE.exists():
    print(f"[SKIP] 缺底座 {BASE}")
    raise SystemExit(0)

tmp = Path(tempfile.mkdtemp(prefix="attnE2E_"))
rng = np.random.RandomState(3)
NC = 10
MEMBERS = ["ma_full", "mb_full", "mc_full"]

# 底座里的 study 顺序 + subject（test 侧）
rows = list(csv.reader(BASE.open(encoding="utf-8")))
HEADER = rows[0]
test_studies, test_subj = [], {}
for r in rows[1:]:
    if r[1] not in test_subj:
        test_studies.append(r[1])
        test_subj[r[1]] = r[0]
print(f"底座 {len(test_studies)} study / {len(set(test_subj.values()))} 患者")


def write_npz(path, study_ids, per_img, subj_of, label_rows):
    sidx = np.repeat(np.arange(len(study_ids)), per_img).astype(np.int64)
    n_img = len(sidx)
    store = {"study_ids": np.array(study_ids, dtype=str),
             "n_images": np.array([per_img] * len(study_ids), dtype=np.int32),
             "study_idx": sidx}
    for j, m in enumerate(MEMBERS):
        p = rng.rand(n_img, NC).astype(np.float32) * 0.5 + 0.05
        store[f"{m}__img"] = p
        store[f"{m}__meta"] = np.array(json.dumps({"fp16_mb": 20.0, "agg_trained": "mean"}))
    np.savez_compressed(path, **store)
    csvp = path.with_suffix(".csv")
    with csvp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Subject_id", "Study_id", "Predict_class", "Probability"])
        for s in study_ids:
            pos = [str(c) for c in label_rows[s]]
            w.writerow([subj_of[s], s, ";".join(pos), 0.5])
    return csvp


# 标签：让三类呈强信号，其余类弱一点（保证 AUC 可算、且注意力有东西可学）
def make_labels(n):
    Y = np.zeros((n, NC))
    Y[:, 4] = (np.arange(n) % 4 == 0)
    Y[:, 8] = (np.arange(n) % 5 == 0)
    Y[:, 1] = (np.arange(n) % 9 == 0)
    return Y


# train：600 study / 150 患者（4 study/患者），带信号
NTR, PTR = 600, 4
tr_ids = [f"tr{i:04d}" for i in range(NTR)]
tr_subj = {s: f"ptr{i//PTR:04d}" for i, s in enumerate(tr_ids)}
Ytr = make_labels(NTR)
tr_lab = {s: [c + 1 for c in range(NC) if Ytr[i, c] > 0] for i, s in enumerate(tr_ids)}
tr_csv = write_npz(tmp / "train.npz", tr_ids, PTR, tr_subj, tr_lab)

# valid：300 study / 100 患者（3 study/患者）
NVA, PVA = 300, 3
va_ids = [f"va{i:04d}" for i in range(NVA)]
va_subj = {s: f"pva{i//PVA:04d}" for i, s in enumerate(va_ids)}
Yva = make_labels(NVA)
va_lab = {s: [c + 1 for c in range(NC) if Yva[i, c] > 0] for i, s in enumerate(va_ids)}
va_csv = write_npz(tmp / "valid.npz", va_ids, PVA, va_subj, va_lab)

# test：与底座完全同一批 study
NTE, PTE = 1, 1
te_lab = {s: [] for s in test_studies}
te_csv = write_npz(tmp / "test.npz", test_studies, 1, test_subj, te_lab)

pc = tmp / "pc.json"
pc.write_text(json.dumps({"per_class_members": {f"c{c}": MEMBERS for c in range(1, NC + 1)}},
                         ensure_ascii=False), encoding="utf-8")


def run(outdir, expect=None, extra=None):
    cmd = [PY, str(ATTN),
           "--train-npz", str(tmp / "train.npz"),
           "--valid-npz", str(tmp / "valid.npz"),
           "--test-npz", str(tmp / "test.npz"),
           "--train-labels", str(tr_csv), "--valid-labels", str(va_csv),
           "--test-subject-csv", str(BASE),
           "--per-class-json", str(pc), "--base-csv", str(BASE),
           "--out-dir", str(outdir), "--epochs-A", "60", "--epochs-B", "60",
           "--min-gain", "-1.0"]
    if expect is not None:
        cmd += ["--expect-baseline", str(expect)]
    if extra:
        cmd += extra
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")


print("[1] 正常跑一遍（--min-gain -1.0 强制三档都出件，为了验 CSV 通路）")
o1 = tmp / "o1"
r = run(o1)
chk(r.returncode == 0, f"rc=0（实际 {r.returncode}）")
if r.returncode != 0:
    print(r.stdout[-4000:]); print(r.stderr[-4000:]); sys.exit(1)
rep = json.loads((o1 / "attn_agg_report.json").read_text(encoding="utf-8"))
for k in ("baseline_valid", "A_valid", "B_valid", "AB_valid"):
    chk(k in rep, f"报告里有 {k} = {rep.get(k)}")
print(f"    基线 {rep['baseline_valid']:.4f}  A {rep['A_valid']:.4f}  "
      f"B {rep['B_valid']:.4f}  A+B {rep['AB_valid']:.4f}")
chk(len(rep["alpha"]) == NC, f"学到 {len(rep['alpha'])} 个 α：{rep['alpha']}")
chk(abs(rep["A_valid"] - rep["baseline_valid"]) > 1e-9,
    "A 训练后确实变了（不是恒等，说明门控学动了）")
chk(len(rep["per_class_A"]) == NC, "逐类 A 明细 10 条")

print("[2] 三份 CSV 的格式")
for tag in ("attn_study", "attn_subject", "attn_both"):
    p = o1 / f"{tag}.csv"
    chk(p.exists(), f"{tag}.csv 存在")
    if not p.exists():
        continue
    raw = p.read_bytes()
    brows = list(csv.reader(p.open(encoding="utf-8")))
    braw = BASE.read_bytes()
    chk(raw.count(bytes([13])) == braw.count(bytes([13])), f"{tag} 换行符与底座一致")
    chk(len(brows) - 1 == 14140, f"{tag} 14,140 行（实际 {len(brows)-1}）")
    bmap = {(r[1], int(r[2])): float(r[3]) for r in rows[1:]}
    chg = sum(1 for r in brows[1:] if abs(float(r[3]) - bmap[(r[1], int(r[2]))]) > 1e-9)
    chk(chg > 0, f"{tag} 改动 {chg:,} 行")

print("[3] 锚点给错必须 rc=4")
r = run(tmp / "o2", expect=0.5)
chk(r.returncode == 4, f"rc=4（实际 {r.returncode}）")
chk("锚点不符" in r.stdout, "报错点了锚点")

print("[4] 患者重叠必须 rc=4（泄漏闸）")
# 把 valid 里某个患者改成与 train 同名
va2 = dict(va_subj)
va2[va_ids[0]] = tr_subj[tr_ids[0]]
lab2 = dict(va_lab)
va_csv2 = write_npz(tmp / "valid_leak.npz", va_ids, PVA, va2, lab2)
cmd = [PY, str(ATTN), "--train-npz", str(tmp / "train.npz"),
       "--valid-npz", str(tmp / "valid_leak.npz"),
       "--train-labels", str(tr_csv), "--valid-labels", str(va_csv2),
       "--per-class-json", str(pc), "--out-dir", str(tmp / "o3"),
       "--epochs-A", "10", "--epochs-B", "10"]
r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
chk(r.returncode == 4, f"rc=4（实际 {r.returncode}）")
chk("重叠" in r.stdout, "报错点了患者重叠")

print("[5] 缺 test/base 时只报数不出件")
cmd = [PY, str(ATTN), "--train-npz", str(tmp / "train.npz"),
       "--valid-npz", str(tmp / "valid.npz"),
       "--train-labels", str(tr_csv), "--valid-labels", str(va_csv),
       "--per-class-json", str(pc), "--out-dir", str(tmp / "o4"),
       "--epochs-A", "10", "--epochs-B", "10", "--min-gain", "-1.0"]
r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
chk(r.returncode == 0, f"rc=0（实际 {r.returncode}）")
chk("只报数不出件" in r.stdout, "明确说了不出件")
chk(not list((tmp / "o4").glob("attn_*.csv")), "确实没有 CSV")

print("[6] 三个诊断开关能真跑（prob-stats / agg-forms / oof-folds）")
r = run(tmp / "o5", expect=float(rep["baseline_valid"]),
        extra=["--prob-stats", "--agg-forms", "--oof-folds", "3",
               "--epochs-A", "20", "--epochs-B", "20"])
chk(r.returncode == 0, f"rc=0（实际 {r.returncode}）")
if r.returncode != 0:
    print(r.stdout[-3000:])
for key in ("【诊断 1】", "【诊断 2】", "【诊断 3】", "OOF 增益",
            "A    OOF macro", "B    OOF macro"):
    chk(key in r.stdout, f"输出里有「{key}」")
rep2 = json.loads((tmp / "o5" / "attn_agg_report.json").read_text(encoding="utf-8"))
chk(rep2.get("agg_forms") is not None, "报告里有 agg_forms")
chk(rep2.get("oof") is not None and "A_oof" in rep2["oof"], "报告里有 oof.A_oof")
af = rep2.get("agg_forms") or {"rows": []}
chk(len(af["rows"]) == NC, "agg_forms 10 个类都有行")
chk(bool(af["rows"]) and all(k in af["rows"][0]["oof"] for k in
    ("mean", "max", "top2", "blend0.25", "blend0.50", "blend0.75")),
    "六个候选都在逐类结果里")

print("[7] prob-stats 必须能识别 in-sample 饱和（造一份 train 饱和的 fixture）")
# train 的概率被压到两极（模拟 in-sample），valid 保持正常
d = np.load(tmp / "train.npz", allow_pickle=True)
sat = {k: d[k] for k in d.files}
for m in MEMBERS:
    p = sat[f"{m}__img"].copy()
    p = np.where(p > 0.5, 0.998, 0.002).astype(np.float32)   # 饱和
    sat[f"{m}__img"] = p
np.savez_compressed(tmp / "train_sat.npz", **sat)
cmd = [PY, str(ATTN), "--train-npz", str(tmp / "train_sat.npz"),
       "--valid-npz", str(tmp / "valid.npz"),
       "--train-labels", str(tr_csv), "--valid-labels", str(va_csv),
       "--per-class-json", str(pc), "--out-dir", str(tmp / "o6"),
       "--epochs-A", "10", "--epochs-B", "10", "--prob-stats", "--emit", "none"]
r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
chk(r.returncode == 0, f"rc=0（实际 {r.returncode}）")
chk("in-sample 污染成立" in r.stdout, "识别出 in-sample 污染")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] 端到端 {ok} 项通过，{fail} 项失败")
sys.exit(0 if fail == 0 else 1)
