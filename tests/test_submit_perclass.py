# -*- coding: utf-8 -*-
"""tests/test_submit_perclass.py —— 交付代码的成员表必须等于线上 77.71 那一版

背景
----
`submit/code/utils.py:PER_CLASS_MEMBERS` 长期停留在「线上 77.51」的 7 成员
（并集 g04/i04/k01/k04/m02/t02/v02，412.91MB），而 77.71 实际提交的是
w02 版 7 成员（g04/i05/k01/k04/m02/t02/w02，479.11MB）。
用旧表跑 `predict.py` 复现会直接得到错的结果，而且**不会报错**——只是安静地算错。

这个测试把三处钉在一起：`submit/code/utils.py` ⇄ `ops/perclass_w02.json` ⇄ `submit/README.md`。

跑法： py tests/test_submit_perclass.py
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UTILS = ROOT / "submit" / "code" / "utils.py"
PREDICT = ROOT / "submit" / "code" / "predict.py"
AUTH = ROOT / "ops" / "perclass_w02.json"
README = ROOT / "submit" / "README.md"
NFAIL = []


def check(name, ok, detail=""):
    print(f"  {'✅' if ok else '❌'} {name}" + (f"  → {detail}" if detail and not ok else ""))
    if not ok:
        NFAIL.append(name)


def read_per_class(path: Path) -> dict[str, list[str]]:
    """从 utils.py 里静态抽出 PER_CLASS_MEMBERS（只用 ast，不执行模块）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id == "PER_CLASS_MEMBERS":
            return ast.literal_eval(node.value)
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "PER_CLASS_MEMBERS":
                    return ast.literal_eval(node.value)
    raise SystemExit("  [FAIL] utils.py 里找不到 PER_CLASS_MEMBERS")


SIZE_MB = {"g04": 34.55, "i05": 38.51, "k01": 53.08, "k04": 94.34,
           "m02": 53.08, "t02": 38.51, "w02": 167.04}

print("=" * 78)
print("[1] 语法与可解析性")
for f in (UTILS, PREDICT):
    try:
        ast.parse(f.read_text(encoding="utf-8"))
        check(f"{f.name} 语法通过", True)
    except SyntaxError as exc:
        check(f"{f.name} 语法通过", False, repr(exc))

print("\n[2] 交付表 == 权威表（ops/perclass_w02.json）")
got = read_per_class(UTILS)
auth = json.loads(AUTH.read_text(encoding="utf-8"))["per_class_members"]
want = {k: list(v) for k, v in auth.items()}
check("类别键完全一致", set(got) == set(want), f"{sorted(set(got) ^ set(want))}")
diff = {k: (got.get(k), want.get(k)) for k in want if got.get(k) != want.get(k)}
check("每类成员顺序也一致", not diff, str(list(diff.items())[:2]))

print("\n[3] 并集与体积")
union = sorted({m for v in got.values() for m in v})
check(f"并集 7 个成员（实得 {len(union)}）", len(union) == 7,
      str([m.split('_')[0] for m in union]))
short = [m.split("_")[0] for m in union]
check("并集 == g04/i05/k01/k04/m02/t02/w02",
      short == ["g04", "i05", "k01", "k04", "m02", "t02", "w02"], str(short))
tot = sum(SIZE_MB[s] for s in short)
check(f"fp16 合计 479.11 MB（实得 {tot:.2f}）", abs(tot - 479.11) < 0.01, f"{tot:.2f}")
check("旧表成员已全部清掉（v02 / i04 不该出现）",
      not any(m.split("_")[0] in ("v02",) or m.startswith("i04_") for m in union),
      str([m for m in union if m.startswith("i04_") or m.startswith("v02")]))
check("w02 出现在 7 个类里",
      sum(1 for v in got.values() if any(m.startswith("w02") for m in v)) == 7)
check("i05 出现在 2 个类里",
      sum(1 for v in got.values() if any(m.startswith("i05") for m in v)) == 2)

print("\n[4] README 与成员表口径一致")
rt = README.read_text(encoding="utf-8") if README.exists() else ""
check("README 写 479.11 MB", "479.11" in rt, "没找到 479.11")
check("README 不再写旧的 412.91", "412.91" not in rt)
check("README 写 7 个成员", "7 个微调成员" in rt)

print("\n[5] 与历史 npz 的成员名对得上（防止拼错）")
CANDIDATE_NPZS = [ROOT / "results/batch_20261125_a/_probs_all/valid_all20.npz", ROOT / "results/batch_20261118_a/_probs/valid_plain.npz", ROOT / "tmp/fb_118a/server/npz/valid_plain.npz"]
NPZ = next((p for p in CANDIDATE_NPZS if p.exists()), CANDIDATE_NPZS[0])
if NPZ.exists():
    import numpy as np
    d = np.load(NPZ, allow_pickle=False)
    have = {k[: -len("__probs")] for k in d.files if k.endswith("__probs")}
    miss = [m for m in union if m not in have]
    check("7 个成员名在 118a 的 npz 里都存在", not miss, str(miss))
else:
    print("  (跳过：本机没有 118a 的 npz)")

print()
if NFAIL:
    print(f"[FAIL] {len(NFAIL)} 项未过：")
    for x in NFAIL:
        print("   -", x)
    sys.exit(1)
print("[OK] 交付成员表与线上 77.71 一致（utils.py ⇄ perclass_w02.json ⇄ README）")
