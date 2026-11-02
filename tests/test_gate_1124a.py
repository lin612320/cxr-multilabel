# -*- coding: utf-8 -*-
"""test_gate_1124a.py —— 直接抽取 run_smooth_seed.sh 里的两段门卫 python 代码来跑。

为什么必须这么测
----------------
2026-10-28 的事故不是逻辑错，是**跨平台字节差异**：同一个底座在本机是 CRLF
（538,781 B / e13a0b3f…），在 Linux 检出是 LF（524,640 B / 10ecd803…）。
我当时只在本机验过一次恒等，就以为门卫是对的，结果它给「任何一次 git checkout」
设了一个必然失败的条件。

所以这个测试要证明两件事：
  1. 两段门卫在 CRLF 和 LF 两种底座上都能过（不再依赖平台）；
  2. 底座真被弄坏时它们仍然会拦（不是把门卫改成永远通过）。

跑法： py tmp/test_gate_1124a.py
"""
from __future__ import annotations

import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "batch_20261124_a" / "run_smooth_seed.sh"
BASE = ROOT / "10.27作业" / "提交_20261027" / "submission77.71.csv"
UPLOADED_SHA = "e13a0b3f17f76e265c26400b6f8db34f86550d65b305bd8179d632733ed4d8d6"
UPLOADED_SHA_LF = "10ecd8038cc381c3fa8649fc3db52e2c40e657fcf518a93c5a7048283651fd20"
NFAIL = []


def check(name, ok, detail=""):
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  → {detail}" if detail and not ok else ""))
    if not ok:
        NFAIL.append(name)


def all_heredocs(text: str):
    """逐行解析出所有 <<'PY' ... PY 块，返回 [(命令行, 源码), ...]。

    不能「找 marker 之后的第一个 <<'PY'」：脚本里 heredoc 写在重定向前面
    （`... <<'PY' 2>&1 | tee "$LOGS/base_check.log"`），往后找会抓到下一个块。
    """
    lines = text.splitlines()
    out, i = [], 0
    while i < len(lines):
        if "<<'PY'" in lines[i]:
            cmd, buf, j = lines[i], [], i + 1
            while j < len(lines) and lines[j].strip() != "PY":
                buf.append(lines[j])
                j += 1
            out.append((cmd, "\n".join(buf)))
            i = j + 1
        else:
            i += 1
    return out


def pick_heredoc(text: str, *needles: str) -> str:
    for cmd, src in all_heredocs(text):
        if all(n in cmd for n in needles):
            return src
    raise SystemExit(f"[FAIL] 找不到含 {needles} 的 heredoc")


def run_py(src: str, *args):
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "gate.py"
        f.write_text(src, encoding="utf-8")
        return subprocess.run([sys.executable, str(f), *[str(a) for a in args]],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace")


def make_variant(dest: Path, eol: str, mutate=None) -> Path:
    """从真实底座复制一份，换行符统一成 eol，可选 mutate 改数值。"""
    with BASE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    if mutate == "prob_gt_1":
        body[5] = [body[5][0], body[5][1], body[5][2], "1.42"]
    elif mutate == "drop_one":
        body = body[:-1]
    elif mutate == "class_zero":
        body[7] = [body[7][0], body[7][1], "0", "0.3"]
    elif mutate == "class_bad":
        body[9] = [body[9][0], body[9][1], "11", "0.3"]
    elif mutate == "no_header":
        head = ["Subject_id", "Study_id", "Predict_class"]
        body = [r[:3] for r in body]
    with dest.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator=eol)
        w.writerow(head)
        w.writerows(body)
    return dest


print("=" * 78)
t = SCRIPT.read_text(encoding="utf-8")
GATE_BASE = pick_heredoc(t, "base_check.log", "UPLOADED_SHA_LF")
GATE_CTRL = pick_heredoc(t, "control_check.log")
# 只钉「有一段会判定底座数值与线上上传件是否同一份」这个语义，
# 不钉版本号字面量 —— 底座从 77.71 换到 77.72 时不该让这条挂掉。
check("抽到底座门卫代码",
      "底座数值与线上" in GATE_BASE and "上传件不一致" in GATE_BASE, GATE_BASE[:120])
check("抽到控制组门卫代码", "逐字节 == 底座" in GATE_CTRL, GATE_CTRL[:120])
check("脚本不再用 BASE_SHA_EXPECT 卡门卫", "BASE_SHA_EXPECT" not in t)
check("脚本里有 UPLOADED_SHA_LF", "UPLOADED_SHA_LF=" in t)

TD = Path(tempfile.mkdtemp())

# =============================================================== [1] 两种换行符都要过
print("\n[1] 底座门卫：CRLF 与 LF 都必须通过（事故回归）")
for eol, tag in (("\r\n", "CRLF"), ("\n", "LF")):
    p = make_variant(TD / f"base_{tag}.csv", eol)
    raw = p.read_bytes()
    print(f"    {tag}: {len(raw):,} B  CR={raw.count(bytes([13]))}")
    r = run_py(GATE_BASE, p, UPLOADED_SHA, UPLOADED_SHA_LF)
    check(f"{tag} 底座门卫 rc=0", r.returncode == 0, (r.stdout + r.stderr)[-400:])
    check(f"{tag} 认出了数值是同一份", "数值同一份" in r.stdout or "上传件原样" in r.stdout,
          r.stdout)

# =============================================================== [2] 坏数据必须拦
print("\n[2] 底座门卫：底座真被弄坏时必须 rc=4（不能改成永远通过）")
for m, desc in (("prob_gt_1", "概率 >1"), ("drop_one", "少一行→某 study 不是 10 类"),
                ("class_zero", "类别 0 越界"), ("class_bad", "类别 11 越界"),
                ("no_header", "表头不对")):
    p = make_variant(TD / f"bad_{m}.csv", "\n", m)
    r = run_py(GATE_BASE, p, UPLOADED_SHA, UPLOADED_SHA_LF)
    check(f"{desc} → rc≠0", r.returncode != 0, r.stdout[-200:])

# 数值被改（概率整体篡改）→ 归一化 sha 不匹配上传件，必须拦
p = make_variant(TD / "tampered.csv", "\n")
data = p.read_text(encoding="utf-8").splitlines()
data[3] = data[3].rsplit(",", 1)[0] + ",0.123456"
p.write_text("\n".join(data) + "\n", encoding="utf-8")
r = run_py(GATE_BASE, p, UPLOADED_SHA, UPLOADED_SHA_LF)
check("数值被篡改 → rc≠0", r.returncode != 0, r.stdout[-200:])
check("给出了明确原因", "不一致" in r.stdout, r.stdout)

# =============================================================== [3] 控制组门卫
print("\n[3] 控制组门卫：alpha=1 复现底座必须过，换成别的内容必须拦")
SMOOTH = ROOT / "ops" / "subject_smooth.py"
for eol, tag in (("\r\n", "CRLF"), ("\n", "LF")):
    src = make_variant(TD / f"ctl_base_{tag}.csv", eol)
    out = TD / f"ctl_out_{tag}.csv"
    r0 = subprocess.run([sys.executable, str(SMOOTH), "--base-csv", str(src),
                         "--alpha", "1.0", "--out", str(out)],
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    check(f"{tag} 平滑 alpha=1 rc=0", r0.returncode == 0, r0.stdout[-300:])
    r = run_py(GATE_CTRL, out, src, UPLOADED_SHA_LF)
    check(f"{tag} 控制组门卫 rc=0", r.returncode == 0, (r.stdout + r.stderr)[-400:])
    check(f"{tag} 报出逐字节相等", "逐字节 == 底座" in r.stdout, r.stdout)

# 换一份内容当控制组 → 必须拦
wrong = make_variant(TD / "ctl_wrong.csv", "\n", "prob_gt_1")
r = run_py(GATE_CTRL, wrong, TD / "ctl_base_LF.csv", UPLOADED_SHA_LF)
check("控制组内容不对 → rc≠0", r.returncode != 0, r.stdout[-200:])

# =============================================================== [4] 常量自洽
print("\n[4] 常量自洽：UPLOADED_SHA_LF 必须等于上传件归一化后的 sha")
import hashlib                                                    # noqa: E402
real_crlf = BASE.read_bytes()
check("本机底座 == UPLOADED_SHA", hashlib.sha256(real_crlf).hexdigest() == UPLOADED_SHA,
      hashlib.sha256(real_crlf).hexdigest())
check("归一化 == UPLOADED_SHA_LF",
      hashlib.sha256(real_crlf.replace(b"\r\n", b"\n")).hexdigest() == UPLOADED_SHA_LF)

print()
if NFAIL:
    print(f"[FAIL] {len(NFAIL)} 项未过：")
    for x in NFAIL:
        print("   -", x)
    sys.exit(1)
print("[OK] 1124a 两处门卫在 CRLF/LF 下均可过，且坏数据仍会拦")
