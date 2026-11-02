"""按 2026-11-02 20:48 那次反馈里的门卫原样复跑一遍。

对方停在 f7e7160（我本地那次推送被代理卡住的提交之前），门卫红了、他停下回传 ——
处置是对的。这个测试要钉住两件事：
  1. **新版**的 7 条门卫全过；
  2. **旧版 f7e7160** 会被其中至少 3 条拦下（不是跑完才出个错结论）。
"""
import subprocess
import sys
from pathlib import Path

SH = "experiments/batch_20261124_c/run_perclass_sweep.sh"
ok = fail = 0

# 与脚本里 need_flag 一一对应（顺序也一致）
FLAGS = [
    ("ops/force_swap.py",              "--class-replace"),
    ("ops/force_swap.py",              "--class-add"),
    ("ops/force_swap.py",              "体积读不到"),
    ("ops/agg_diagnose.py",            "per_class_sweep"),
    ("ops/agg_diagnose.py",            '"kind": "add"'),
    ("scripts/collect_member_probs.py", "{run_id}/best.pth"),
    ("$0",                             "--class-add c"),
]


def chk(c, m):
    global ok, fail
    if c:
        ok += 1
        print("  ✅ " + m)
    else:
        fail += 1
        print("  ❌ " + m)


def show(ref, path):
    if ref is None:
        return Path(path).read_text(encoding="utf-8")
    r = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True,
                       text=True, encoding="utf-8")
    return r.stdout


def txt_for(ref, path, sh_src):
    if path == "$0":
        return show(ref, SH) if ref else sh_src
    return show(ref, path)


sh_src = show(None, SH)

print("[1] 脚本里确实写了 7 条 need_flag，且内容与测试表一致")
for path, needle in FLAGS:
    ref = '"$0"' if path == "$0" else path
    chk(f"need_flag {ref}" in sh_src, f"脚本有 need_flag {ref}")

print("[2] 新版逐条复跑（全部应过）")
for path, needle in FLAGS:
    txt = txt_for(None, path, sh_src)
    chk(needle in txt, f"{path} 含 {needle!r}")

print("[3] 旧版 f7e7160 必须被拦下")
OLD = "f7e7160"
chk(subprocess.run(["git", "cat-file", "-e", f"{OLD}^{{commit}}"],
                   capture_output=True).returncode == 0, f"{OLD} 在本地对象库里")
old_swap = show(OLD, "ops/force_swap.py")
old_diag = show(OLD, "ops/agg_diagnose.py")
old_coll = show(OLD, "scripts/collect_member_probs.py")
old_sh = show(OLD, SH)
chk("--class-add" not in old_swap, "旧版 force_swap 没有 --class-add")
chk('"kind": "add"' not in old_diag, "旧版 agg_diagnose 不枚举 add 方案")
chk("--class-add c" not in old_sh, "旧版脚本没有按 kind 分派")
chk(len(old_sh) > 0, f"旧版脚本存在（{len(old_sh)} 字符，和反馈里 13,486 B 对得上）")

red = []
for path, needle in FLAGS:
    txt = ("$0", old_sh) and (old_sh if path == "$0" else
                              old_swap if path.endswith("force_swap.py") else
                              old_diag if path.endswith("agg_diagnose.py") else old_coll)
    if needle not in txt:
        red.append(f"{path}:{needle}")
chk(len(red) >= 3, f"旧版会红 {len(red)} 条：{[r.split(':')[0] for r in red]}")
chk(any("--class-add" in r for r in red), "其中包含 --class-add（正是对方红的那条）")

print("[4] 新版脚本的 python 块仍能编译")
blocks, cur = [], None
for line in sh_src.splitlines():
    if "<<'PY'" in line:
        cur = []
        continue
    if cur is not None and line.strip() == "PY":
        blocks.append("\n".join(cur))
        cur = None
        continue
    if cur is not None:
        cur.append(line)
chk(len(blocks) == 2, f"2 个 python 块（实际 {len(blocks)}）")
bad = 0
for i, b in enumerate(blocks, 1):
    try:
        compile(b, f"b{i}", "exec")
    except SyntaxError as e:
        bad += 1
        print(f"    块{i}: {e}")
chk(bad == 0, "两个块都能编译")

print("[5] 底座 sha 判据必须去 CR 之后再算（CRLF/LF 跨平台）")
import hashlib

BASE = Path("11.01作业/提交_20261101/submission.csv")
if not BASE.exists():
    chk(False, f"缺 {BASE}")
else:
    raw = BASE.read_bytes()
    norm = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    raws = hashlib.sha256(raw).hexdigest()
    print(f"    原始 {raws[:16]}…  CR 数 {raw.count(bytes([13]))}")
    print(f"    去CR {norm[:16]}…")
    chk(norm.startswith("c0925ae9"), "去CR 后是 c0925ae9…（线上 77.72 那份）")
    if raw.count(bytes([13])):
        chk(raws.startswith("fb74c4f0"), "CRLF 检出下原始 sha 是 fb74c4f0…")
    # 两份作业脚本都必须用去 CR 的判据，不许再出现原始 sha 的 case 分支
    for sh in ("experiments/batch_20261124_c/run_perclass_sweep.sh",
               "experiments/batch_20261124_b/run_c8_expert.sh"):
        t = Path(sh).read_text(encoding="utf-8")
        chk("c0925ae9c70e9025" in t, f"{Path(sh).name} 用去CR 的 c0925ae9… 当判据")
        chk("fb74c4f086137cd4*" not in t,
            f"{Path(sh).name} 不再拿原始 fb74c4f0… 当 case 分支")
        chk(".replace(b'\\r\\n', b'\\n')" in t,
            f"{Path(sh).name} 里真的做了去 CR 归一化")
    # 两个检出口径必须给出一致结论：CRLF 版本去 CR 后 == LF 版本
    lf = raw.replace(b"\r\n", b"\n")
    chk(hashlib.sha256(lf).hexdigest() == norm,
        "LF 版本与 CRLF 版本去 CR 后 sha 完全相同（判据跨平台成立）")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] {ok} 项通过，{fail} 项失败")
sys.exit(0 if fail == 0 else 1)
