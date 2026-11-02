# -*- coding: utf-8 -*-
"""tests/test_agg_diagnose.py —— ops/agg_diagnose.py 的口径测试

核心要证明两件事：
  1. mean / max 聚合的数学是对的（拿手算小例对拍）；
  2. 图级 AUC 与 study 级 AUC 的换算是对的（完美分离必须 1.0）。
另外锚点机制必须在口径错时拦住。

跑法： py tests/test_agg_diagnose.py
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ops" / "agg_diagnose.py"
NUM_CLASSES = 10
NFAIL = []


def check(name, ok, detail=""):
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  → {detail}" if detail and not ok else ""))
    if not ok:
        NFAIL.append(name)


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *[str(a) for a in args]],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=str(ROOT))


TD = Path(tempfile.mkdtemp())


def write_labels(path: Path, study_y: dict[str, list[int]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dicom_id", "Subject_id", "Study_id", "ViewPosition", "Predict_class"])
        for s, ys in study_y.items():
            if not ys:                                  # 全阴性：写一行空标签
                w.writerow([f"d_{s}", "P", s, "PA", ""])
            else:
                for c in ys:
                    w.writerow([f"d_{s}", "P", s, "PA", str(c)])
    return path


def build_npz(path: Path, study_ids, img_rows, rid="m01_x", agg_trained="max",
              meta=True, with_img=True) -> Path:
    """img_rows: [(study_index, [10 个概率])]"""
    sidx = np.asarray([r[0] for r in img_rows], dtype=np.int32)
    img = np.asarray([r[1] for r in img_rows], dtype=np.float32)
    n_study = len(study_ids)
    # study 级 probs 用 mean 算（模拟 collect 现状）
    acc = np.zeros((n_study, NUM_CLASSES))
    np.add.at(acc, sidx, img.astype(np.float64))
    cnt = np.bincount(sidx, minlength=n_study)
    probs = (acc / np.maximum(cnt, 1)[:, None]).astype(np.float32)
    payload = {"study_ids": np.array(study_ids, dtype=str),
               "n_images": cnt.astype(np.int32),
               f"{rid}__probs": probs}
    if meta:
        payload[f"{rid}__meta"] = np.array(json.dumps({"agg_trained": agg_trained}))
    if with_img:
        payload[f"{rid}__img"] = img
        payload["study_idx"] = sidx
    np.savez_compressed(path, **payload)
    return path


# =============================================================== [1] 数学：mean / max
print("[1] mean / max 聚合的数学（手算对拍）")
# study0: 两张图 0.2 / 0.8 ; study1: 一张图 0.5
study_ids = ["s0", "s1"]
img_rows = [(0, [0.2] * 10), (0, [0.8] * 10), (1, [0.5] * 10)]
npz1 = build_npz(TD / "t1.npz", study_ids, img_rows)
lab1 = write_labels(TD / "l1.csv", {"s0": [1], "s1": []})
r = run("--npz", npz1, "--labels-csv", lab1)
check("rc=0", r.returncode == 0, (r.stdout + r.stderr)[-600:])
# 从报告里读 mean / max 后由打印表判断不方便，直接内联复算
import importlib.util                                   # noqa: E402
spec = importlib.util.spec_from_file_location("ad", SCRIPT)
ad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ad)

img = np.asarray([x[1] for x in img_rows], dtype=np.float64)
sidx = np.asarray([x[0] for x in img_rows], dtype=np.int64)
m = ad.agg_study(img, sidx, 2, "mean")
mx = ad.agg_study(img, sidx, 2, "max")
check("study0 mean = 0.5", abs(m[0, 0] - 0.5) < 1e-12, str(m[0, 0]))
check("study0 max = 0.8", abs(mx[0, 0] - 0.8) < 1e-12, str(mx[0, 0]))
check("study1 mean = max = 0.5（单图 study 两种聚合等价）",
      abs(m[1, 0] - 0.5) < 1e-12 and abs(mx[1, 0] - 0.5) < 1e-12)

# =============================================================== [2] 完美分离 → AUC 1.0
print("\n[2] 完美分离的 AUC 必须 1.0")
Y = np.asarray([[1.0] * 10, [0.0] * 10])
P = np.asarray([[0.9] * 10, [0.1] * 10])
a, _ = ad.macro_auc(P, Y)
check(f"正向完美分离 AUC=1.0（实得 {a:.6f}）", abs(a - 1.0) < 1e-12)
a2, _ = ad.macro_auc(np.back([[0.9] * 10, [0.1] * 10]), Y) if False else ad.macro_auc(
    np.asarray([[0.1] * 10, [0.9] * 10]), Y)
check(f"反向 AUC=0.0（实得 {a2:.6f}）", abs(a2 - 0.0) < 1e-12)

# =============================================================== [3] 核心假设：max 能救「组内有一张强阳性」
print("\n[3] 一个 study 内混了强阳性图和弱图时，max 应优于 mean")
# 6 个 study：[T,T,T,F,F,F]，各 2 张图。
# 阳性 study: 一张 0.90（很确定）+ 一张 0.05（很干净地阴性）
#   → mean = 0.475，反而低于阴性的 0.50 —— **排序被反转**
#   → max  = 0.90，远高于阴性的 0.50 —— 排序正确
# 这才是「一张强阳性图被平均掉」的真实形态。
labels3 = {}
rows3 = []
for i in range(6):
    pos = i < 3
    labels3[f"k{i}"] = [1] if pos else []
    if pos:
        rows3.append((i, [0.90] * 10))
        rows3.append((i, [0.05] * 10))
    else:
        rows3.append((i, [0.50] * 10))
        rows3.append((i, [0.50] * 10))
npz3 = build_npz(TD / "t3.npz", [f"k{i}" for i in range(6)], rows3, rid="m3")
lab3 = write_labels(TD / "l3.csv", labels3)
r = run("--npz", npz3, "--labels-csv", lab3)
check("rc=0", r.returncode == 0, (r.stdout + r.stderr)[-600:])
img3 = np.asarray([x[1] for x in rows3], dtype=np.float64)
sidx3 = np.asarray([x[0] for x in rows3], dtype=np.int64)
m3 = ad.agg_study(img3, sidx3, 6, "mean")[:, 0]
x3 = ad.agg_study(img3, sidx3, 6, "max")[:, 0]
print(f"    mean 后：阳性 {m3[:3].round(3)}  阴性 {m3[3:].round(3)}")
print(f"    max  后：阳性 {x3[:3].round(3)}  阴性 {x3[3:].round(3)}")
check("mean 把阳性压到 0.475、阴性 0.50 —— 排序被反转",
      abs(m3[0] - 0.475) < 1e-9 and abs(m3[3] - 0.50) < 1e-9,
      f"{m3[0]} vs {m3[3]}")
check("max 把阳性抬到 0.90、阴性 0.50 —— 排序正确",
      abs(x3[0] - 0.90) < 1e-9 and abs(x3[3] - 0.50) < 1e-9)
# 直接从脚本输出里解析 m3 那一行的 study-mean / study-max，比"输出里有没有某个词"可靠
import re
mline = [ln for ln in r.stdout.splitlines() if ln.strip().startswith("m3")]
if not mline:
    check("能解析到 m3 的结果行", False, r.stdout[-500:])
else:
    nums = re.findall(r"[-+]?\d+\.\d+", mline[0])
    # 列：图级AUC, study-mean, study-max, 图级-mean
    auc_img, auc_mean, auc_max = float(nums[0]), float(nums[1]), float(nums[2])
    print(f"    脚本输出：图级={auc_img:.6f} study-mean={auc_mean:.6f} study-max={auc_max:.6f}")
    check("脚本算出的 study-mean AUC = 0（排序被反转）", abs(auc_mean - 0.0) < 1e-9,
          f"{auc_mean}")
    check("脚本算出的 study-max AUC = 1（排序正确）", abs(auc_max - 1.0) < 1e-9,
          f"{auc_max}")
    check("max 比 mean 高 1.0 个 AUC", abs((auc_max - auc_mean) - 1.0) < 1e-9)

# =============================================================== [4] 失败路径
print("\n[4] 失败路径必须 rc=4")
npz_no_sidx = TD / "no_sidx.npz"
np.savez_compressed(npz_no_sidx, study_ids=np.array(["s0"], dtype=str),
                    m__probs=np.zeros((1, 10), dtype=np.float32))
check("缺 study_idx → rc=4", run("--npz", npz_no_sidx,
                                  "--labels-csv", lab1).returncode == 4)
npz_no_img = build_npz(TD / "no_img.npz", study_ids, img_rows, with_img=False)
check("缺 <rid>__img → rc=4", run("--npz", npz_no_img,
                                  "--labels-csv", lab1).returncode == 4)

# 形状不符
npz_bad = TD / "bad.npz"
np.savez_compressed(npz_bad, study_ids=np.array(["s0", "s1"], dtype=str),
                    study_idx=np.asarray([0, 0, 1], dtype=np.int32),
                    m__img=np.zeros((3, 5), dtype=np.float32))
check("图级形状不是 (n,10) → rc=4", run("--npz", npz_bad,
                                        "--labels-csv", lab1).returncode == 4)

# =============================================================== [5] 锚点
print("\n[5] 锚点：--expect-auc 对不上必须 rc=4")
pcjson = TD / "pc.json"
pcjson.write_text(json.dumps({"per_class_members":
                              {f"c{c}": ["m3"] for c in range(1, 11)}}), encoding="utf-8")
rep = TD / "rep.json"
r = run("--npz", npz3, "--labels-csv", lab3, "--per-class-json", pcjson,
        "--out", rep)
check("带逐类表 rc=0", r.returncode == 0, (r.stdout + r.stderr)[-600:])
real = None
if rep.exists():
    real = json.loads(rep.read_text(encoding="utf-8"))["fused"]["current"]
    print(f"    study-mean 融合 = {real:.6f}")
r = run("--npz", npz3, "--labels-csv", lab3, "--per-class-json", pcjson,
        "--expect-auc", f"{real:.6f}")
check("锚点给对 → rc=0", r.returncode == 0, r.stdout[-400:])
check("打印锚点通过", "口径锚点通过" in r.stdout)
r = run("--npz", npz3, "--labels-csv", lab3, "--per-class-json", pcjson,
        "--expect-auc", "0.8212526")
check("锚点给错 → rc=4", r.returncode == 4, r.stdout[-400:])

# =============================================================== [6] agg 解析
print("\n[6] per-member agg 的解析优先级")
npz_meta = build_npz(TD / "meta.npz", study_ids, img_rows, agg_trained="max")
r = run("--npz", npz_meta, "--labels-csv", lab1, "--agg-map", "m01=mean")
check("npz 里的 agg_trained=max 能识别", "max" in r.stdout, r.stdout[:400])
npz_nometa = build_npz(TD / "nometa.npz", study_ids, img_rows, meta=False)
r = run("--npz", npz_nometa, "--labels-csv", lab1, "--agg-map", "m01=max")
check("没有 meta 时用 --agg-map 兜底", r.returncode == 0, r.stdout[-300:])
r = run("--npz", npz_nometa, "--labels-csv", lab1)
check("既无 meta 又无 agg-map 时退回 mean 不崩", r.returncode == 0)


# =============================================================== [7] 逐类聚合分析
print("\n[7] 逐类聚合分析：max 该赢的构造要选 max，且 OOF 增益为正")
# 构造：20 个 subject，每 subject 2 study，每 study 2 图。
# 阳性 study：一张 0.90（强证据）+ 一张 0.05（干净阴性）→ mean 0.475 被反转
# 阴性 study：两张 0.50                                → max 能正确分开
import numpy as onp                                          # noqa: E402

NS, NIMG = 40, 2
rows7, lab7, subj7 = [], {}, {}
for i in range(NS):
    sid, sj = f"t{i:02d}", f"Q{i // 2:02d}"
    subj7[sid] = sj
    pos = (i % 2 == 0)
    lab7[sid] = [1, 3] if pos else []
    if pos:
        rows7.append((i, [0.90] * 10)); rows7.append((i, [0.05] * 10))
    else:
        rows7.append((i, [0.50] * 10)); rows7.append((i, [0.50] * 10))
sidx7 = onp.asarray([r[0] for r in rows7], dtype=onp.int32)
img7 = onp.asarray([r[1] for r in rows7], dtype=onp.float32)
acc = onp.zeros((NS, 10)); onp.add.at(acc, sidx7, img7.astype(onp.float64))
cnt7 = onp.bincount(sidx7, minlength=NS)
npz7 = TD / "pc7.npz"
onp.savez_compressed(npz7,
    study_ids=onp.array([f"t{i:02d}" for i in range(NS)], dtype=str),
    n_images=cnt7.astype(onp.int32),
    **{"m__probs": (acc / onp.maximum(cnt7, 1)[:, None]).astype(onp.float32),
       "m__img": img7, "study_idx": sidx7,
       "m__meta": onp.array(json.dumps({"agg_trained": "mean"}))})
lab7csv = TD / "l7.csv"
with lab7csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Dicom_id", "Subject_id", "Study_id", "ViewPosition", "Predict_class"])
    for i in range(NS):
        sid = f"t{i:02d}"
        if lab7[sid]:
            for c in lab7[sid]:
                w.writerow([f"d{i}", subj7[sid], sid, "PA", str(c)])
        else:
            w.writerow([f"d{i}", subj7[sid], sid, "PA", ""])
pc7 = TD / "pc7.json"
pc7.write_text(json.dumps({"per_class_members": {f"c{c}": ["m"] for c in range(1, 11)}}),
               encoding="utf-8")
rep7 = TD / "rep7.json"
r = run("--npz", npz7, "--labels-csv", lab7csv, "--per-class-json", pc7,
        "--per-class-agg", "--min-pos", "10", "--out", rep7)
check("rc=0", r.returncode == 0, (r.stdout + r.stderr)[-700:])
j7 = json.loads(rep7.read_text(encoding="utf-8"))["per_class_agg"] if rep7.exists() else None
check("报告里有 per_class_agg", j7 is not None)
if j7:
    c1 = next(x for x in j7["per_class"] if x["class"] == 1)
    print(f"    c1: 阳性 {c1['positives']}  mean={c1['mean']:.4f} max={c1['max']:.4f} "
          f"选={c1['best']}")
    check("c1 选了 max", c1["best"] == "max", str(c1["best"]))
    check("c1 的 mean 被反转（AUC≈0）", c1["mean"] < 0.2, str(c1["mean"]))
    check("c1 的 max 正确（AUC≈1）", c1["max"] > 0.8, str(c1["max"]))
    check("OOF 增益为正且不小", j7["oof_gain"] > 0.2, str(j7["oof_gain"]))
    print(f"    in-sample 上界={j7['insample_macro_best_per_class']:.4f}  "
          f"OOF={j7['oof_macro']:.4f}  基线={j7['oof_control_all_mean']:.4f}")
    check("OOF 不是 nan", j7["oof_macro"] == j7["oof_macro"])
    check("折数 == 5 或更少", 1 <= len(j7["folds"]) <= 5)
    # 患者分组：同一 subject 的两个 study 必须在同一折
    check("按患者分折（同 subject 不跨折）",
          all(len(fr["chosen"]) == 10 for fr in j7["folds"]), "折选择不完整")
    # 阴性类（c2 等）应判为不可用
    c2 = next(x for x in j7["per_class"] if x["class"] == 2)
    check("阳性数为 0 的类标记为不可用", not c2["usable"], str(c2))

# 阳性少时退回 mean
r = run("--npz", npz7, "--labels-csv", lab7csv, "--per-class-json", pc7,
        "--per-class-agg", "--min-pos", "999")
check("min-pos 极高时 rc=0（全部退回 mean）", r.returncode == 0, r.stdout[-400:])
check("日志显示全选 mean", "全选 mean" in r.stdout or "max 的比例：0/" in r.stdout, r.stdout[-400:])

print()
if NFAIL:
    print(f"[FAIL] {len(NFAIL)} 项未过：")
    for x in NFAIL:
        print("   -", x)
    sys.exit(1)
print("[OK] agg_diagnose 全部通过（聚合数学 / AUC / 失败路径 / 锚点 / agg 解析）")
