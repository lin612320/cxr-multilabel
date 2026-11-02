# -*- coding: utf-8 -*-
"""test_subject_smooth.py —— ops/subject_smooth.py 的端到端测试

跑法： py tmp/test_subject_smooth.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ops" / "subject_smooth.py"
BASE = ROOT / "10.27作业" / "提交_20261027" / "submission77.71.csv"
HEAD = ["Subject_id", "Study_id", "Predict_class", "Probability"]

NFAIL = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  → {detail}" if detail and not ok else ""))
    if not ok:
        NFAIL.append(name)


def run(*args, cwd=ROOT):
    return subprocess.run([sys.executable, str(SCRIPT), *[str(a) for a in args]],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=str(cwd))


def wr(path: Path, rows) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        for subj, study, cls, p in rows:
            w.writerow([subj, study, cls, f"{p:.6f}"])
    return path


def rd(path: Path):
    out = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        next(r)
        for x in r:
            out.append((x[0], x[1], int(x[2]), float(x[3])))
    return out


# =============================================================== [1] 真实数据恒等性
print("[1] 真实底座 alpha=1 必须逐字节还原")
if not BASE.exists():
    check("底座存在", False, str(BASE))
else:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "id.csv"
        r = run("--base-csv", BASE, "--alpha", "1.0", "--out", out)
        print("    rc =", r.returncode)
        if r.returncode != 0:
            print(r.stdout[-1200:], r.stderr[-600:])
        check("rc=0", r.returncode == 0)
        check("恒等性成立（逐字节）", out.exists() and
              hashlib.sha256(out.read_bytes()).hexdigest()
              == hashlib.sha256(BASE.read_bytes()).hexdigest())

# =============================================================== [2] alpha=0 整组相等
print("\n[2] alpha=0 必须让同 (subject, class) 全部相等")
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "a0.csv"
    r = run("--base-csv", BASE, "--alpha", "0.0", "--out", out)
    check("rc=0", r.returncode == 0, r.stdout[-500:])
    rows = rd(out)
    base = rd(BASE)
    from collections import defaultdict
    g = defaultdict(set)
    for subj, _s, cls, p in rows:
        g[(subj, cls)].add(round(p, 9))
    bad = {k: v for k, v in g.items() if len(v) > 1}
    check("每个 (subject,class) 组内只有一个值", not bad, str(list(bad.items())[:3]))
    # 组值必须等于底座该组的算术平均
    acc = defaultdict(list)
    for subj, _s, cls, p in base:
        acc[(subj, cls)].append(p)
    mx = 0.0
    got = {(s, c): v for (s, c), v in ((k, list(vv)[0]) for k, vv in g.items())}
    for k, vals in acc.items():
        mx = max(mx, abs(sum(vals) / len(vals) - got[k]))
    check(f"组值 == 底座组均值（最大|Δ|={mx:.2e} ≤2e-6）", mx <= 2e-6, f"{mx:.3e}")

# =============================================================== [3] 单 study 不变
print("\n[3] 单 study 的 subject 对任何 alpha 都不变")
with tempfile.TemporaryDirectory() as td:
    rows0 = rd(BASE)
    sizes = {}
    for subj, s, _c, _p in rows0:
        pass
    subj_of = {s: subj for subj, s, _c, _p in rows0}
    cnt = {}
    for s, subj in subj_of.items():
        cnt[subj] = cnt.get(subj, 0) + 1
    solo = {s for s in subj_of if cnt[subj_of[s]] == 1}
    check("底座里确实有单 study 的 subject", len(solo) > 0, f"{len(solo)} 个")
    for a in ("0.0", "0.35", "0.8"):
        out = Path(td) / f"s{a}.csv"
        r = run("--base-csv", BASE, "--alpha", a, "--out", out)
        if r.returncode != 0:
            check(f"alpha={a} rc=0", False, r.stdout[-400:])
            continue
        d = {(s, c): p for _sj, s, c, p in rd(out)}
        bad = sum(1 for _sj, s, c, p in rows0 if s in solo and abs(d[(s, c)] - p) > 1e-12)
        check(f"alpha={a} 单 study 行 0 改动", bad == 0, f"{bad} 行")

# =============================================================== [4] 手算小例
print("\n[4] 2 个 study 一组，alpha=0.5 必须等于手算值")
with tempfile.TemporaryDirectory() as td:
    src = Path(td) / "tiny.csv"
    wr(src, [("S1", "u1", 1, 0.20), ("S1", "u2", 1, 0.60),   # 组均值 0.40
             ("S2", "u3", 1, 0.90),                          # 单 study，不变
             ("S1", "u1", 2, 0.10), ("S1", "u2", 2, 0.30)])  # 组均值 0.20
    out = Path(td) / "tiny_out.csv"
    r = run("--base-csv", src, "--alpha", "0.5", "--out", out)
    check("rc=0", r.returncode == 0, r.stdout[-400:])
    got = {(s, c): p for _sj, s, c, p in rd(out)}
    want = {("u1", 1): 0.5 * 0.20 + 0.5 * 0.40,
            ("u2", 1): 0.5 * 0.60 + 0.5 * 0.40,
            ("u3", 1): 0.90,
            ("u1", 2): 0.5 * 0.10 + 0.5 * 0.20,
            ("u2", 2): 0.5 * 0.30 + 0.5 * 0.20}
    mx = max(abs(got[k] - v) for k, v in want.items())
    check(f"逐值命中（最大|Δ|={mx:.2e} ≤2e-6）", mx <= 2e-6,
          str({k: (got[k], v) for k, v in want.items() if abs(got[k] - v) > 2e-6}))

# =============================================================== [5] max / median
print("\n[5] --mode max: alpha=0 必须取组内最大值")
with tempfile.TemporaryDirectory() as td:
    src = Path(td) / "tiny.csv"
    wr(src, [("S1", "u1", 1, 0.20), ("S1", "u2", 1, 0.75), ("S1", "u3", 1, 0.60)])
    out = Path(td) / "mx.csv"
    r = run("--base-csv", src, "--alpha", "0.0", "--mode", "max", "--out", out)
    check("rc=0", r.returncode == 0, r.stdout[-400:])
    vals = {p for _sj, _s, _c, p in rd(out)}
    check("三个 study 都等于 0.75", vals == {0.75}, str(vals))

# =============================================================== [6] 格式与顺序
print("\n[6] 行序与表头必须保持")
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "ord.csv"
    r = run("--base-csv", BASE, "--alpha", "0.6", "--out", out)
    check("rc=0", r.returncode == 0)
    a, b = rd(BASE), rd(out)
    check("行数一致", len(a) == len(b), f"{len(a)} vs {len(b)}")
    check("(subject,study,class) 顺序完全一致",
          [(x[0], x[1], x[2]) for x in a] == [(x[0], x[1], x[2]) for x in b])
    with out.open(encoding="utf-8") as f:
        h = next(csv.reader(f))
    check("表头一致", h == HEAD, str(h))

# =============================================================== [7] 失败路径 rc=4
print("\n[7] 失败路径必须 rc=4")
with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    # 缺列
    p = d / "nocsv.csv"
    p.write_text("Subject_id,Study_id,Probability\nS1,u1,0.5\n", encoding="utf-8")
    check("缺 Predict_class 列 → rc=4",
          run("--base-csv", p, "--alpha", "0.5", "--out", d / "o1.csv").returncode == 4)
    # 重复 (study,class)
    p2 = d / "dup.csv"
    wr(p2, [("S1", "u1", 1, 0.2), ("S1", "u1", 1, 0.3)])
    check("(study,class) 重复 → rc=4",
          run("--base-csv", p2, "--alpha", "0.5", "--out", d / "o2.csv").returncode == 4)
    # 非数字
    p3 = d / "nan.csv"
    p3.write_text("Subject_id,Study_id,Predict_class,Probability\nS1,u1,1,abc\n",
                  encoding="utf-8")
    check("概率非数字 → rc=4",
          run("--base-csv", p3, "--alpha", "0.5", "--out", d / "o3.csv").returncode == 4)
    # 缺文件
    check("底座不存在 → rc=4",
          run("--base-csv", d / "nope.csv", "--alpha", "0.5",
              "--out", d / "o4.csv").returncode == 4)
    # 既无 alpha 又无 grid
    check("既无 --alpha 又无 --grid → rc=4",
          run("--base-csv", BASE, "--out", d / "o5.csv").returncode == 4)

# =============================================================== [8] AUC 实现正确性
print("\n[8] 评估器：完美分离必须 1.0，完全反向必须 0.0")
sys.path.insert(0, str(ROOT / "ops"))
import numpy as np                                            # noqa: E402
import importlib.util                                        # noqa: E402
spec = importlib.util.spec_from_file_location("ss", SCRIPT)
ss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ss)

rng = np.random.default_rng(0)
N = 60
labels = {}
perfect = []
reverse = []
flip = rng.random(N) < 0.5
for i in range(N):
    s = f"st{i:03d}"
    v = np.zeros(10)
    for c in range(10):
        v[c] = 1.0 if (i + c) % 3 == 0 else 0.0
    labels[s] = v
    for c in range(10):
        y = v[c]
        perfect.append(("P", s, c + 1, 0.90 if y else 0.10))
        reverse.append(("P", s, c + 1, 0.10 if y else 0.90))
auc_p = ss.macro_auc(perfect, labels)[0]
auc_r = ss.macro_auc(reverse, labels)[0]
check(f"完美分离 AUC=1.0（实得 {auc_p:.6f}）", abs(auc_p - 1.0) < 1e-9)
check(f"完全反向 AUC=0.0（实得 {auc_r:.6f}）", abs(auc_r - 0.0) < 1e-9)

# 与 sklearn 手算对拍
from sklearn.metrics import roc_auc_score                        # noqa: E402
noisy = [("P", s, c + 1, float(rng.random())) for s in labels for c in range(10)]
per = ss.macro_auc(noisy, labels)[1]
manual = []
for c in range(10):
    ys = np.asarray([labels[s][c] for s in sorted(labels)])
    ps = np.asarray([next(p for _sj, st, cc, p in noisy if st == s and cc == c + 1)
                     for s in sorted(labels)])
    manual.append(roc_auc_score(ys, ps) if ys.min() != ys.max() else float("nan"))
ok = [v for v in manual if v == v]
check(f"与 sklearn 对拍一致（{sum(ok)/len(ok):.6f}）",
      abs(sum(ok) / len(ok) - ss.macro_auc(noisy, labels)[0]) < 1e-12)

# =============================================================== [9] 灵敏度：已知为正/为负必须被检出
print("\n[9] 灵敏度：评估器必须能检出「平滑确实有效」和「平滑确实有害」")
# 正例：同 subject 内标签完全相同，概率带独立噪声 → 平滑必须提分
# 反例：标签差异恰好由那个噪声项决定 → 平滑必须掉分
for tag, label_rule, expect_up in (("组内标签相同", "subject", True),
                                   ("组内标签由噪声决定", "noise", False)):
    rng2 = np.random.default_rng(7)
    labels2 = {}
    rows2 = []
    for s_i in range(30):
        u = rng2.normal(0, 1)
        for k in range(6):
            s = f"s{s_i:02d}_k{k}"
            e = rng2.normal(0, 0.9)
            v = np.zeros(10)
            for c in range(10):
                if label_rule == "subject":
                    v[c] = 1.0 if u > 0 else 0.0
                else:
                    v[c] = 1.0 if (u + e) > 0 else 0.0
            labels2[s] = v
            p = 1.0 / (1.0 + np.exp(-(u + e)))
            p = float(min(0.999, max(0.001, p)))
            for c in range(10):
                rows2.append((f"S{s_i:02d}", s, c + 1, p + c * 1e-6))
    a_before = ss.macro_auc(rows2, labels2)[0]
    new2, _ = ss.smooth(rows2, 0.0, "mean")
    a_after = ss.macro_auc(new2, labels2)[0]
    d = a_after - a_before
    print(f"    {tag}: {a_before:.4f} → {a_after:.4f}  Δ={d:+.4f}")
    if expect_up:
        check("组内标签相同时平滑必须提分", d > 0.01, f"Δ={d:+.4f}")
    else:
        check("组内标签由噪声决定时平滑必须掉分", d < -0.01, f"Δ={d:+.4f}")

# =============================================================== [10] grid 模式
print("\n[10] --grid 必须产出 control（逐字节==底座）与 best")
with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    # 造一个「组内标签相同」的池，保证 grid 能测出正增益
    rng3 = np.random.default_rng(11)
    lab_p, rows_p = {}, []
    for s_i in range(40):
        u = rng3.normal(0, 1)
        for k in range(6):
            s = f"g{s_i:02d}_k{k}"
            v = np.zeros(10)
            for c in range(10):
                v[c] = 1.0 if u > 0.6 * (c % 3 - 1) else 0.0
            lab_p[s] = v
            p = float(min(0.999, max(0.001, 1 / (1 + np.exp(-(u + rng3.normal(0, .9)))))))
            for c in range(10):
                rows_p.append((f"G{s_i:02d}", s, c + 1, p + c * 1e-6))
    src = wr(d / "pool.csv", rows_p)
    lc = d / "labels.csv"
    with lc.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dicom_id", "Subject_id", "Study_id", "ViewPosition", "Predict_class"])
        for s, v in lab_p.items():
            # 全阴性的 study 也必须**留一行空标签**，否则它在标签表里整条不存在，
            # 会触发 subject_smooth 的「缺 study → rc=4」保护（这正是坑 #9 的另一面：
            # 全阴性样本是合法的「10 类全 0」，不能因为它没有阳性就把它丢掉）。
            if not any(v):
                w.writerow(["d", "X", s, "PA", ""])
                continue
            for c in range(10):
                if v[c]:
                    w.writerow(["d", "X", s, "PA", c + 1])
    rep = d / "rep.json"
    r = run("--base-csv", src, "--labels-csv", lc, "--grid", "1.0,0.8,0.6,0.4,0.0",
            "--out-dir", d / "out", "--report-json", rep)
    print("    rc =", r.returncode)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-800:])
    check("rc=0", r.returncode == 0)
    check("报告写出", rep.exists())
    if rep.exists():
        j = json.loads(rep.read_text(encoding="utf-8"))
        g = j["grid"]
        check("alpha=1 的 AUC 有值", g[0].get("auc") is not None)
        check("存在比 alpha=1 更优的 alpha",
              max(x["auc"] for x in g if x.get("auc")) > g[0]["auc"] + 1e-6)
        print("    " + "  ".join(f"{x['alpha']:.1f}:{x['auc']:.4f}" for x in g
                                 if x.get("auc")))
    ctrl = d / "out" / "control_alpha1.00.csv"
    check("control 写出", ctrl.exists())
    if ctrl.exists():
        check("control 与底座逐字节相同",
              hashlib.sha256(ctrl.read_bytes()).hexdigest()
              == hashlib.sha256(src.read_bytes()).hexdigest())
    bests = sorted((d / "out").glob("best_alpha*.csv"))
    check("best 写出", len(bests) == 1, str([b.name for b in bests]))


# =============================================================== [11] 换行符必须跟随输入
# 2026-10-28 事故回归测试：工具原来固定写 CRLF，而仓库里的底座在 Linux 检出是 LF，
# 于是「alpha=1 应逐字节等于底座」在服务器上必然失败（差 14,141 B = 行数 × 1）。
print("\n[11] 换行符必须跟随输入（2026-10-28 门卫事故的回归测试）")
with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    raw = BASE.read_bytes() if BASE.exists() else b""
    crlf = d / "crlf.csv"
    lf = d / "lf.csv"
    crlf.write_bytes(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    lf.write_bytes(raw.replace(b"\r\n", b"\n"))
    check("CRLF 版底座含 CR", crlf.read_bytes().count(b"\r") > 0)
    check("LF 版底座不含 CR", lf.read_bytes().count(b"\r") == 0)
    for tag, src in (("CRLF", crlf), ("LF", lf)):
        out = d / f"id_{tag}.csv"
        r = run("--base-csv", src, "--alpha", "1.0", "--out", out)
        if r.returncode != 0:
            check(f"{tag} rc=0", False, r.stdout[-400:])
            continue
        check(f"{tag} 底座 alpha=1 输出逐字节相同",
              out.read_bytes() == src.read_bytes(),
              f"输出 {len(out.read_bytes())}B / 底座 {len(src.read_bytes())}B")
    # 归一化后两种输入必须得到同一批数值
    a = (d / "id_CRLF.csv").read_bytes().replace(b"\r\n", b"\n")
    b = (d / "id_LF.csv").read_bytes().replace(b"\r\n", b"\n")
    check("两种换行符下数值完全一致", a == b)
    # 非恒等的 alpha 也要跟随输入
    for tag, src in (("CRLF", crlf), ("LF", lf)):
        out = d / f"sm_{tag}.csv"
        r = run("--base-csv", src, "--alpha", "0.7", "--out", out)
        if r.returncode != 0:
            check(f"{tag} alpha=0.7 rc=0", False, r.stdout[-400:])
            continue
        o = out.read_bytes()
        has_cr = o.count(b"\r") > 0
        check(f"{tag} alpha=0.7 输出换行符与底座一致",
              has_cr == (src.read_bytes().count(b"\r") > 0),
              f"输出含CR={has_cr}")

# =============================================================== 汇总
print()
if NFAIL:
    print(f"[FAIL] {len(NFAIL)} 项未过：")
    for x in NFAIL:
        print("   -", x)
    sys.exit(1)
print("[OK] subject_smooth 全部通过")
