# -*- coding: utf-8 -*-
"""test_gen_prob_csv.py —— ops/gen_prob_csv.py 的端到端测试

全部用真实数据：本地 valid_plain.npz（859 study / 13 成员）+ 118a 的逐类表。
跑法： py tmp/test_gen_prob_csv.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ops" / "gen_prob_csv.py"
SMOOTH = ROOT / "ops" / "subject_smooth.py"
NPZ = ROOT / "tmp" / "fb_118a" / "server" / "npz" / "valid_plain.npz"
PICK = ROOT / "tmp" / "fb_118a" / "server" / "pick_report.json"
_NEEDED = (NPZ, PICK)

# ---- 依赖检查：这两份测试需要本机的 118a 概率池（不在仓库里）----
# 干净 checkout / 服务器上没有它，直接跳过而不是报错 —— 否则 CI 和接手的人会以为测试坏了。
_missing = [p for p in (_NEEDED if isinstance(_NEEDED, tuple) else (_NEEDED,)) if not Path(p).exists()]
if _missing:
    print(f"[SKIP] 需要本机 118a 概率池，缺：{[str(p) for p in _missing]}")
    print("[SKIP] 本机有数据时会正常执行；这一步不算失败。")
    sys.exit(0)


W01 = "w01_convnextbase_full_e10_grouped_hflip_s42"
W02 = "w02_convnextbase_full_e10_grouped_hflip_s7"
HEAD = ["Subject_id", "Study_id", "Predict_class", "Probability"]
NFAIL = []


def check(name, ok, detail=""):
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  → {detail}" if detail and not ok else ""))
    if not ok:
        NFAIL.append(name)


def run(*args):
    return subprocess.run([sys.executable, *[str(a) for a in args]],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=str(ROOT))


def rd(path):
    out = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        next(r)
        for x in r:
            out.append((x[0], x[1], int(x[2]), float(x[3])))
    return out


TD = Path(tempfile.mkdtemp())
# 底座的逐类表必须与底座同版本（77.71 用 w02，pick_report 是 w01 版）
_raw = json.loads(PICK.read_text(encoding="utf-8"))["perclass"]["per_class_members"]
pcm_w02 = {k: [W02 if m == W01 else m for m in v] for k, v in _raw.items()}
PC_W02 = TD / "pc_w02.json"
PC_W02.write_text(json.dumps({"per_class_members": pcm_w02}, ensure_ascii=False),
                  encoding="utf-8")
print(f"[0] w02 版逐类表就绪：{sum(len(v) for v in pcm_w02.values())} 个引用 / "
      f"{len({m for v in pcm_w02.values() for m in v})} 个成员")

# =============================================================== [1] 基本产出
print("\n[1] 真实 npz → CSV，行数与键必须闭合")
out1 = TD / "valid_prob.csv"
r = run(SCRIPT, "--npz", NPZ, "--per-class-json", PC_W02, "--out", out1)
print("    rc =", r.returncode)
if r.returncode != 0:
    print(r.stdout[-1500:], r.stderr[-800:])
check("rc=0", r.returncode == 0)
d = np.load(NPZ, allow_pickle=True)
sids = [str(x) for x in d["study_ids"]]
check("产物存在", out1.exists())
if out1.exists():
    rows = rd(out1)
    check(f"行数 == {len(sids)}×10 = {len(sids)*10}", len(rows) == len(sids) * 10,
          str(len(rows)))
    check("study 集合一致", {x[1] for x in rows} == set(sids))
    check("每 study 恰好 10 类",
          all(sum(1 for x in rows if x[1] == s) == 10 for s in sids))
    check("类别恰好 1..10", {x[2] for x in rows} == set(range(1, 11)))

# =============================================================== [2] 与独立重算对拍
print("\n[2] 每格必须等于该类成员概率的等权平均（独立重算对拍）")
if out1.exists():
    rows = rd(out1)
    idx = {s: i for i, s in enumerate(sids)}
    got = {(x[1], x[2]): x[3] for x in rows}
    mx, worst = 0.0, None
    for c in range(1, 11):
        ms = [m for m in pcm_w02[f"c{c}"] if f"{m}__probs" in d.files]
        ref = np.mean([np.asarray(d[f"{m}__probs"], dtype=np.float64)[:, c - 1]
                       for m in ms], axis=0)
        for s, i in idx.items():
            e = abs(got[(s, c)] - float(ref[i]))
            if e > mx:
                mx, worst = e, (s, c, got[(s, c)], float(ref[i]))
    check(f"逐格最大|Δ|={mx:.2e} ≤2e-6", mx <= 2e-6, str(worst))

# =============================================================== [3] 光滑性/无 NaN
print("\n[3] 产物必须干净：无 NaN、值域 [0,1]")
if out1.exists():
    vals = np.asarray([x[3] for x in rd(out1)])
    check("无 NaN", not np.isnan(vals).any())
    check(f"值域 [{vals.min():.4f}, {vals.max():.4f}] 在 [0,1]",
          vals.min() >= 0.0 and vals.max() <= 1.0)

# =============================================================== [4] subject 映射
print("\n[4] --subject-map 必须改写 Subject_id")
if out1.exists():
    smap = TD / "smap.csv"
    with smap.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dicom_id", "Subject_id", "Study_id", "ViewPosition", "Predict_class"])
        for i, s in enumerate(sids):
            w.writerow(["d", f"P{i % 7:03d}", s, "PA", 1])
    out4 = TD / "with_subj.csv"
    r = run(SCRIPT, "--npz", NPZ, "--per-class-json", PC_W02, "--out", out4,
            "--subject-map", smap)
    check("rc=0", r.returncode == 0, r.stdout[-500:])
    if out4.exists():
        got = {(x[1]): x[0] for x in rd(out4)}
        want = {s: f"P{i % 7:03d}" for i, s in enumerate(sids)}
        check("Subject_id 按映射改写", got == want,
              str([(s, got.get(s), want[s]) for s in sids[:3] if got.get(s) != want[s]]))

# =============================================================== [5] 与 subject_smooth 串联
print("\n[5] 产物喂给 subject_smooth alpha=1 必须逐字节读回")
if out1.exists():
    out5 = TD / "rt.csv"
    r = run(SMOOTH, "--base-csv", out1, "--alpha", "1.0", "--out", out5)
    check("rc=0", r.returncode == 0, r.stdout[-500:])
    check("逐字节相同（格式闭环）", out5.exists() and
          hashlib.sha256(out5.read_bytes()).hexdigest()
          == hashlib.sha256(out1.read_bytes()).hexdigest())

# =============================================================== [6] 失败路径
print("\n[6] 失败路径必须 rc=4")
# 6a 引用了不存在的成员
bad = TD / "pc_bad.json"
bad.write_text(json.dumps({"per_class_members": {
    **pcm_w02, "c1": ["no_such_member_xyz"]}}), encoding="utf-8")
check("成员不在 npz → rc=4",
      run(SCRIPT, "--npz", NPZ, "--per-class-json", bad, "--out", TD / "x1.csv").returncode == 4)
# 6b 某一类空
bad2 = TD / "pc_bad2.json"
bad2.write_text(json.dumps({"per_class_members": {**pcm_w02, "c5": []}}), encoding="utf-8")
check("某类无成员 → rc=4",
      run(SCRIPT, "--npz", NPZ, "--per-class-json", bad2, "--out", TD / "x2.csv").returncode == 4)
# 6c npz 不存在
check("npz 不存在 → rc=4",
      run(SCRIPT, "--npz", TD / "nope.npz", "--per-class-json", PC_W02,
          "--out", TD / "x3.csv").returncode == 4)
# 6d npz 没有 study_ids
nout = TD / "nosid.npz"
np.savez(nout, **{k: d[k] for k in d.files if k != "study_ids"})
check("npz 缺 study_ids → rc=4",
      run(SCRIPT, "--npz", nout, "--per-class-json", PC_W02,
          "--out", TD / "x4.csv").returncode == 4)
# 6e 形状不对
sout = TD / "badshape.npz"
np.savez(sout, study_ids=d["study_ids"],
         **{k: (d[k][:, :5] if k.endswith("__probs") else d[k]) for k in d.files
            if k != "study_ids"})
check("概率形状不是 (n,10) → rc=4",
      run(SCRIPT, "--npz", sout, "--per-class-json", PC_W02,
          "--out", TD / "x5.csv").returncode == 4)
# 6f 两个 npz 的 study_ids 不一致
half = TD / "half.npz"
sel = list(range(0, len(sids), 2))
np.savez(half, study_ids=np.asarray([sids[i] for i in sel], dtype=object),
         **{k: d[k][sel] for k in d.files if k.endswith("__probs")})
check("两个 npz 的 study_ids 不一致 → rc=4",
      run(SCRIPT, "--npz", NPZ, half, "--per-class-json", PC_W02,
          "--out", TD / "x6.csv").returncode == 4)

# =============================================================== [7] 多 npz 合并
print("\n[7] 两个 npz 分装成员必须能合并")
if out1.exists():
    a = TD / "a.npz"
    b = TD / "b.npz"
    ks = [k for k in d.files if k.endswith("__probs")]
    np.savez(a, study_ids=d["study_ids"], **{k: d[k] for k in ks[:6]})
    np.savez(b, study_ids=d["study_ids"], **{k: d[k] for k in ks[6:]})
    out7 = TD / "merged.csv"
    r = run(SCRIPT, "--npz", a, b, "--per-class-json", PC_W02, "--out", out7)
    check("rc=0", r.returncode == 0, r.stdout[-600:])
    check("合并结果与单文件逐字节相同", out7.exists() and
          hashlib.sha256(out7.read_bytes()).hexdigest()
          == hashlib.sha256(out1.read_bytes()).hexdigest())

# =============================================================== [8] allow-missing
print("\n[8] --allow-missing 必须降级成 rc=0 并明确告警")
if out1.exists():
    # 注意：要测的是「缺一个成员但该类还有别的成员」，所以是追加而非整体替换。
    # 整体替换会让 c1 一个成员都不剩，那种情况下 rc=4 才是对的。
    bad3 = TD / "pc_bad3.json"
    bad3.write_text(json.dumps({"per_class_members": {
        **pcm_w02, "c1": pcm_w02["c1"] + ["no_such_member_xyz"]}}), encoding="utf-8")
    check("不给 --allow-missing 时 → rc=4",
          run(SCRIPT, "--npz", NPZ, "--per-class-json", bad3,
              "--out", TD / "x8a.csv").returncode == 4)
    out8 = TD / "am.csv"
    r = run(SCRIPT, "--npz", NPZ, "--per-class-json", bad3, "--out", out8,
            "--allow-missing")
    check("rc=0", r.returncode == 0, r.stdout[-600:])
    check("打了 WARN", "WARN" in r.stdout or "缺" in r.stdout)

print()
if NFAIL:
    print(f"[FAIL] {len(NFAIL)} 项未过：")
    for x in NFAIL:
        print("   -", x)
    sys.exit(1)
print("[OK] gen_prob_csv 全部通过")
