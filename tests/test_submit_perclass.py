# -*- coding: utf-8 -*-
"""tests/test_submit_perclass.py —— 交付代码的成员表必须等于交付件 X5P

背景
----
`submit/code/utils.py:PER_CLASS_MEMBERS` 是 `predict.py` / `cost.py` **不带
`--per-class-json` 时的内置回退表**。它历史上长期停留在别的件上（77.51 的 7 成员、
77.71 的 w02 版 7 成员），用旧表跑复现会**安静地**得到错的结果。

2026-11-12 换成本次交付件 X5P（线上 77.32，提交记录 37766）。
这个测试把三处钉在一起：`submit/code/utils.py` ⇄ `ops/perclass_x5p.json` ⇄
`submit/code/predict.py`+`cost.py` 的 argparse 默认值。

顺带钉住**体积口径**（2026-11-12 的教训）：
规则第 8 条按「解压后实际加载的文件字节」算，而项目长期用「参数量 ×2 折算」自评，
两者差一倍。5 成员 fp32 磁盘字节 852.67 MB ⇒ 超限；交付包必须放 fp16 存储副本
（426.33 MB）才能过。这里把两个数都写死在测试里，任何人再想用折算值糊过去都会红。

跑法： py tests/test_submit_perclass.py
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UTILS = ROOT / "submit" / "code" / "utils.py"
PREDICT = ROOT / "submit" / "code" / "predict.py"
COST = ROOT / "submit" / "code" / "cost.py"
AUTH = ROOT / "ops" / "perclass_x5p.json"
NFAIL = []

#: 交付 5 成员 **fp32 磁盘实际字节**（来源：集群 submit/model 逐文件 stat，
#: 见 2026-10-25 的 MANIFEST_submit_model.md；sha256 一并记录在那里）
REAL_BYTES_FP32 = {
    "k01": 111_366_495,
    "k04": 197_953_589,
    "m02": 111_366_559,
    "t02": 81_584_167,
    "w02": 350_394_229,
}
VOLUME_LIMIT_MB = 500.0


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


def argparse_default(path: Path, flags: tuple[str, ...]) -> dict[str, float]:
    """静态抽出 `ap.add_argument("--x", ..., default=...)` 的数值默认值。"""
    src = path.read_text(encoding="utf-8")
    out = {}
    for flag in flags:
        m = re.search(
            r'add_argument\(\s*"--' + flag + r'"[\s\S]{0,400}?default=([A-Za-z0-9_.]+)',
            src)
        out[flag] = m.group(1).strip() if m else "<未找到>"
    return out


print("=" * 78)
print("[1] 语法与可解析性")
for f in (UTILS, PREDICT, COST):
    try:
        ast.parse(f.read_text(encoding="utf-8"))
        check(f"{f.name} 语法通过", True)
    except SyntaxError as exc:
        check(f"{f.name} 语法通过", False, repr(exc))

print("\n[2] 交付表 == 权威表（ops/perclass_x5p.json）")
got = read_per_class(UTILS)
auth = json.loads(AUTH.read_text(encoding="utf-8"))["per_class_members"]
want = {k: list(v) for k, v in auth.items()}
check("类别键完全一致", set(got) == set(want), f"{sorted(set(got) ^ set(want))}")
diff = {k: (got.get(k), want.get(k)) for k in want if got.get(k) != want.get(k)}
check("每类成员顺序也一致", not diff, str(list(diff.items())[:2]))

print("\n[3] 并集与体积")
union = sorted({m for v in got.values() for m in v})
short = [m.split("_")[0] for m in union]
check(f"并集 5 个成员（实得 {len(union)}）", len(union) == 5, str(short))
check("并集 == k01/k04/m02/t02/w02",
      short == ["k01", "k04", "m02", "t02", "w02"], str(short))
check("旧件成员已全部清掉（g04 / i05 / v02 / i04 不该出现）",
      not any(s in ("g04", "i05", "v02", "i04") for s in short), str(short))

real = sum(REAL_BYTES_FP32[s] for s in short)
real_mb = real / 1e6
check(f"fp32 磁盘真实体积 {real_mb:.2f} MB > 500 ⇒ 必须 fp16 交付（口径核对）",
      real_mb > VOLUME_LIMIT_MB, f"{real_mb:.2f}")
fp16_mb = real / 2 / 1e6
check(f"fp16 存储体积 {fp16_mb:.2f} MB ≤ 500", fp16_mb <= VOLUME_LIMIT_MB, f"{fp16_mb:.2f}")

print("\n[4] argparse 默认值必须等于出件时用的值（否则默认命令复现不了）")
for f in (PREDICT, COST):
    d = argparse_default(f, ("blend-w", "alpha"))
    check(f"{f.name} --blend-w 默认 = BLEND_W", d["blend-w"] == "BLEND_W", str(d))
    check(f"{f.name} --alpha 默认 = ALPHA", d["alpha"] == "ALPHA", str(d))
src_p = PREDICT.read_text(encoding="utf-8")
src_c = COST.read_text(encoding="utf-8")
for f, src in ((PREDICT, src_p), (COST, src_c)):
    check(f"{f.name} 会回退到 model/per_class_members.json",
          "per_class_members.json" in src, "没找到默认表路径")
for f, src in ((PREDICT, src_p), (COST, src_c)):
    check(f"{f.name} 有 --accel 且默认 graph（复测件靠它进 100ms）",
          '"--accel"' in src and 'default="graph"' in src, "accel 没接上或默认不是 graph")
check("utils.Inferencer 接受 accel（含 compile / stream 分支）",
      "accel" in UTILS.read_text(encoding="utf-8")
      and "torch.compile" in UTILS.read_text(encoding="utf-8")
      and "cuda.Stream" in UTILS.read_text(encoding="utf-8"))
check("decode-once：predict_one_all 只调一次 load_gray",
      UTILS.read_text(encoding="utf-8").count("gray = load_gray(path, self.draft_size)") == 1)

print("\n[5] 与历史 npz 的成员名对得上（防止拼错）")
NPZ = ROOT / "tmp" / "fb_118a" / "server" / "npz" / "valid_plain.npz"
if NPZ.exists():
    import numpy as np
    d = np.load(NPZ, allow_pickle=True)
    have = {k[: -len("__probs")] for k in d.files if k.endswith("__probs")}
    miss = [m for m in union if m not in have]
    check("5 个成员名在 118a 的 npz 里都存在", not miss, str(miss))
else:
    print("  (跳过：本机没有 118a 的 npz)")

print()
if NFAIL:
    print(f"[FAIL] {len(NFAIL)} 项未过：")
    for x in NFAIL:
        print("   -", x)
    sys.exit(1)
print("[OK] 交付成员表 = X5P（utils.py ⇄ perclass_x5p.json ⇄ predict/cost 默认值）")
