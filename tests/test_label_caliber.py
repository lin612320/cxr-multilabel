# -*- coding: utf-8 -*-
"""tests/test_label_caliber.py —— 标签口径回归测试（2026-10-28 事故）

事故经过
--------
`ops/subject_smooth.py` 原来的 `load_labels` 只收 `Predict_class` 是纯数字的行，
于是**全阴性 study（标签列为空）根本不会建立条目，被整个丢掉**。
官方 valid 859 study 里丢了 348 个，AUC 只在 511 个上算，得到 0.829468；
而正确口径（`src/dataset.py:load_label_map` + `fuse_search`）是 0.8223656。
差 0.0071，整个平滑实验建立在只剩 59% 的 valid 上。

同一条语句还丢掉了分号多标签串 `'7;6;9'`（`"7;6;9".isdigit()` 是 False）。

这个测试锁四件事：
  1. 全阴性 study 必须保留为「10 类全 0」条目，不能被丢；
  2. 分号多标签串必须解析成多个 1；
  3. 标签表缺 study 时默认 FAIL（与 fuse_search 一致），显式降级才 WARN；
  4. `--expect-auc` 口径锚点：算错就 FAIL，不许出结论。

跑法： py tests/test_label_caliber.py
不依赖任何外部数据，全部现场构造。
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ops" / "subject_smooth.py"
HEAD = ["Subject_id", "Study_id", "Predict_class", "Probability"]
NFAIL = []


def check(name, ok, detail=""):
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  → {detail}" if detail and not ok else ""))
    if not ok:
        NFAIL.append(name)


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *[str(a) for a in args]],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=str(ROOT))


def load_mod():
    spec = importlib.util.spec_from_file_location("ss", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- 构造数据
# 20 个 study / 4 个 subject：
#   s00..s07  全阴性（Predict_class 为空）—— 8 个，占 40%
#   s08..s13  单标签
#   s14..s19  分号多标签
SUBJ_OF = {f"s{i:02d}": f"P{i // 5}" for i in range(20)}
ALLNEG = {f"s{i:02d}" for i in range(8)}
SINGLE = {f"s{i:02d}": (i % 10) + 1 for i in range(8, 14)}
MULTI = {f"s{i:02d}": f"{(i % 10) + 1};{((i + 3) % 10) + 1}" for i in range(14, 20)}


def write_labels(path: Path, drop: set[str] | None = None) -> Path:
    drop = drop or set()
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Dicom_id", "Subject_id", "Study_id", "ViewPosition", "Predict_class"])
        for s in sorted(SUBJ_OF):
            if s in drop:
                continue
            if s in ALLNEG:
                w.writerow([f"d_{s}", SUBJ_OF[s], s, "PA", ""])          # 空标签
            elif s in SINGLE:
                w.writerow([f"d_{s}", SUBJ_OF[s], s, "PA", str(SINGLE[s])])
            else:
                w.writerow([f"d_{s}", SUBJ_OF[s], s, "PA", MULTI[s]])
    return path


def write_probs(path: Path, eol="\n") -> Path:
    rng_seed = [0.11, 0.27, 0.43, 0.58, 0.66, 0.72, 0.81, 0.94]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator=eol)
        w.writerow(HEAD)
        for i, s in enumerate(sorted(SUBJ_OF)):
            for c in range(1, 11):
                v = (rng_seed[i % len(rng_seed)] + c * 0.013) % 0.99 + 0.005
                w.writerow([SUBJ_OF[s], s, c, f"{v:.6f}"])
    return path


TD = Path(tempfile.mkdtemp())
LAB = write_labels(TD / "valid.csv")
PROB = write_probs(TD / "prob.csv")

# =============================================================== [1] load_labels 口径
print("[1] load_labels 必须保留全阴性 study、解析分号多标签")
ss = load_mod()
km = ss.load_labels(LAB)
check(f"条目数 == 20（实得 {len(km)}）", len(km) == 20)
check("全阴性 study 有全 0 向量", all(float(km[s].sum()) == 0.0 for s in ALLNEG),
      str([(s, float(km[s].sum())) for s in list(ALLNEG)[:3]]))
check("单标签 study 解析正确",
      all(km[s][SINGLE[s] - 1] == 1.0 and km[s].sum() == 1.0 for s in SINGLE))
bad = [s for s in MULTI
       if km[s].sum() != 2.0
       or km[s][int(MULTI[s].split(";")[0]) - 1] != 1.0
       or km[s][int(MULTI[s].split(";")[1]) - 1] != 1.0]
check("分号多标签串解析成 2 个 1", not bad, str(bad[:3]))

# =============================================================== [2] AUC 必须覆盖 20 个
print("\n[2] AUC 必须覆盖全部 20 study（旧代码只会覆盖 12）")
rep = TD / "rep.json"
r = run("--base-csv", PROB, "--labels-csv", LAB, "--grid", "1.0,0.8",
        "--out-dir", TD / "o1", "--report-json", rep)
check("rc=0", r.returncode == 0, (r.stdout + r.stderr)[-500:])
if rep.exists():
    j = json.loads(rep.read_text(encoding="utf-8"))
    n = j["grid"][0].get("n_studies")
    check(f"参与 AUC 的 study 数 == 20（实得 {n}）", n == 20)
    check("全阴性 study 被算进去了", n == len(SUBJ_OF))
    if r.returncode == 0:
        check("日志里没有「缺标签」告警", "缺标签 0" in r.stdout or "缺标签" not in r.stdout,
              r.stdout[-400:])

# =============================================================== [3] 缺 study 默认 FAIL
print("\n[3] 标签表缺 study 必须默认 FAIL，显式降级才放行")
LAB2 = write_labels(TD / "valid_drop.csv", drop=ALLNEG)      # 模拟旧代码那种丢法
r = run("--base-csv", PROB, "--labels-csv", LAB2, "--grid", "1.0",
        "--out-dir", TD / "o2")
check("缺 8 个 study 的标签 → rc=4", r.returncode == 4, r.stdout[-400:])
check("报出了缺多少个", "缺 8 个 study 的标签" in r.stdout, r.stdout[-400:])
r = run("--base-csv", PROB, "--labels-csv", LAB2, "--grid", "1.0",
        "--out-dir", TD / "o3", "--allow-missing-labels")
check("--allow-missing-labels → rc=0", r.returncode == 0, r.stdout[-400:])
check("明确 WARN 口径不标准", "口径不标准" in r.stdout or "WARN" in r.stdout)

# =============================================================== [4] 锚点
print("\n[4] --expect-auc 口径锚点：对不上必须 FAIL")
real = None
if rep.exists():
    real = json.loads(rep.read_text(encoding="utf-8"))["grid"][0].get("auc")
if real is None:
    check("拿到 alpha=1 的真实 AUC", False)
else:
    print(f"    本数据 alpha=1 AUC = {real:.6f}")
    r = run("--base-csv", PROB, "--labels-csv", LAB, "--grid", "1.0",
            "--out-dir", TD / "o4", "--expect-auc", f"{real:.6f}")
    check("锚点给对 → rc=0", r.returncode == 0, r.stdout[-400:])
    check("打印锚点通过", "口径锚点通过" in r.stdout, r.stdout[-300:])
    r = run("--base-csv", PROB, "--labels-csv", LAB, "--grid", "1.0",
            "--out-dir", TD / "o5", "--expect-auc", "0.8223656")
    check("锚点给错（0.8223656）→ rc=4", r.returncode == 4, r.stdout[-400:])
    check("说明了这轮结论不可用", "不可用" in r.stdout, r.stdout[-400:])
    # 关键：锚点给错时不能写出 best csv
    check("锚点不符时不产 best csv", not list((TD / "o5").glob("best_alpha*.csv")))

# =============================================================== [5] 官方口径自检
print("\n[5] 与上游 src/dataset.py 的 load_label_map 对拍（同口径）")
sys.path.insert(0, str(ROOT))
try:
    from src.dataset import load_label_map                      # noqa: E402
    up = load_label_map(LAB)
    same_keys = set(up) == set(km)
    same_vec = all(abs(float(up[s][c] - km[s][c])) < 1e-9 for s in up for c in range(10))
    check(f"study 集合一致（上游 {len(up)} / 本地 {len(km)}）", same_keys,
          str(set(up) ^ set(km))[:200])
    check("10 维向量逐位一致", same_vec)
except Exception as exc:                                        # noqa: BLE001
    check("能 import src.dataset.load_label_map 对拍", False, repr(exc))

print()
if NFAIL:
    print(f"[FAIL] {len(NFAIL)} 项未过：")
    for x in NFAIL:
        print("   -", x)
    sys.exit(1)
print("[OK] 标签口径全部通过（全阴性保留 / 多标签解析 / 缺 study 拦截 / 锚点断言）")
