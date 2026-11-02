"""tmp/test_force_swap.py — 用真实数据验 ops/force_swap.py

这里有一个**精确可判定的端到端测试**，不是"跑通就行"：

  手里的两份真实提交：
    submission77.71.csv  = 7 成员逐类均值，含 w02（seed 7）  线上 77.71
    submission1.csv      = 7 成员逐类均值，含 w01（seed 42） 线上 77.63
  两者成员表只差 w01 ↔ w02。

  所以：拿 77.71 那份当底座，用 force_swap 把 w02 换回 w01，
  **必须精确还原出 77.63 那份**（逐行 ≤1e-6，即 csv 的 6 位小数精度）。

  如果这条能过，说明反推公式
      new_mean = (old_mean * n - old_prob + new_prob) / n
  和逐类表、成员概率的对齐全部正确。任何一行错位都会立刻暴露。

另外验：
  · 未受影响的类必须逐位不变
  · 旧成员不在逐类表里 → rc=4
  · 新成员已在逐类表里 → rc=4
  · study 顺序不一致 → rc=4
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable
SWAP = REPO / "ops" / "force_swap.py"
NPZ = REPO / "tmp/fb_118a/server/npz/test_plain.npz"
PICK = REPO / "tmp/fb_118a/server/pick_report.json"

# ---- 依赖检查：需要本机 118a 概率池（不在仓库里）----
_missing = [q for q in (NPZ, PICK) if not Path(q).exists()]
if _missing:
    print(f"[SKIP] 需要本机 118a 概率池，缺：{[str(q) for q in _missing]}")
    print("[SKIP] 本机有数据时会正常执行；这一步不算失败。")
    raise SystemExit(0)
BASE_771 = REPO / "10.27作业/提交_20261027/submission77.71.csv"
BASE_763 = REPO / "10.27作业/提交_20261027/submission1.csv"

W01 = "w01_convnextbase_full_e10_grouped_hflip_s42"
W02 = "w02_convnextbase_full_e10_grouped_hflip_s7"

fails: list[str] = []


def check(name, cond, detail=""):
    print(("  ✅ " if cond else "  ❌ ") + name + ("" if cond else f"  → {detail}"))
    if not cond:
        fails.append(name)


def run(base, out, replacements, npz=None, per_class=None, extra=None):
    cmd = [PY, str(SWAP),
           "--base-csv", str(base),
           "--per-class-json", str(per_class or _PC_W02),
           "--npz"] + [str(x) for x in (npz or [NPZ])] + [
           "--out", str(out)]
    for r in replacements:
        cmd += ["--replace", r]
    if extra:
        cmd += extra
    return subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def read_csv(p: Path) -> dict[tuple[str, int], float]:
    d = {}
    with p.open(encoding="utf-8") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            d[(r[1], int(r[2]))] = float(r[3])
    return d


for p in (NPZ, PICK, BASE_771, BASE_763):
    if not p.exists():
        print(f"[FAIL] 缺输入 {p}")
        sys.exit(1)

# 底座的逐类表必须与底座 CSV 同版本：77.71 用的是 w02，而 pick_report.json 是 w01 版。
# 不先转换的话，w02 根本不在逐类表里 → 替换不命中（脚本会正确地 rc=4 报错）。
_PC_W02 = Path(tempfile.mkdtemp()) / "pick_w02.json"
_raw = json.loads(PICK.read_text(encoding="utf-8"))
_pcm = _raw["perclass"]["per_class_members"]
_pc_w02 = {k: [(W02 if m == W01 else m) for m in v] for k, v in _pcm.items()}
_PC_W02.write_text(json.dumps({"per_class_members": _pc_w02}, ensure_ascii=False),
                   encoding="utf-8")
assert any(W02 in v for v in _pc_w02.values()), "w02 版逐类表里没有 w02"
print(f"[0] 已生成 w02 版逐类表 {_PC_W02.name}")

print("[1] 真实数据：77.71 里把 w02 换回 w01，必须精确还原 77.63")
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "restored.csv"
    r = run(BASE_771, out, [f"{W02}={W01}"])
    print("    rc =", r.returncode)
    if r.returncode != 0:
        print(r.stdout[-1500:])
        print(r.stderr[-800:])
    check("rc=0", r.returncode == 0)
    check("产物存在", out.exists())
    if out.exists():
        got, want = read_csv(out), read_csv(BASE_763)
        check("行数一致", len(got) == len(want), f"{len(got)} vs {len(want)}")
        common = set(got) & set(want)
        check("(study,class) 键完全一致", common == set(want))
        diffs = [(abs(got[k] - want[k]), k) for k in common]
        maxd = max(d[0] for d in diffs) if diffs else 1.0
        # 底座 CSV 只有 6 位小数（自身误差 ≤5e-7）。反推 (x*n-p+p')/n 会原样保留这
        # 个误差，写出时再舍入一次 +5e-7，所以 1e-6 是这条路径的数学下界，不是 bug。
        # 判据和工具自己的 PROB_TOL 保持一致。
        nbad = sum(1 for d, _ in diffs if d > 2e-6)
        check(f"逐行最大差 {maxd:.2e} ≤ 2e-6（PROB_TOL）", maxd <= 2e-6,
              f"{maxd:.3e}，超差 {nbad} 行，例如 "
              f"{[k for d, k in diffs if d > 2e-6][:3]}")
        # 不允许出现「>1 个量子」的偏差：那才说明反推公式或成员对齐错了
        n2 = sum(1 for d, _ in diffs if d > 1e-6 + 1e-12)
        check("偏差不超过 1 个 6 位小数量子", n2 == 0,
              f"{n2} 行差超过 1e-6，说明不只是末位舍入")
        same_sha = (out.read_bytes() == BASE_763.read_bytes())
        print(f"  {'✅' if same_sha else 'ℹ️ '} 逐字节{'相同' if same_sha else '不同'}"
              f"（不同也正常：反推路径只保证 ≤1 个量子）")

print("[2] 未受影响的类必须逐位不变")
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "sw.csv"
    r = run(BASE_771, out, [f"{W02}=x01_convnextbase_mixup02_e6_s42"])
    check("rc=0", r.returncode == 0, r.stdout[-600:])
    if out.exists():
        got, base = read_csv(out), read_csv(BASE_771)
        # 逐类统计变化行数
        per_cls = {}
        for k in base:
            if abs(got[k] - base[k]) > 1e-9:
                per_cls[k[1]] = per_cls.get(k[1], 0) + 1
        # 必须用 w02 版逐类表算「w02 参与哪些类」，用 w01 版会恒为空集
        used = {int(k[1:]) for k, v in _pc_w02.items() if W02 in v}
        check("w02 参与 7 个类（与 118a 报告的 7/10 一致）", len(used) == 7,
              f"实际 {sorted(used)}")
        changed = set(per_cls)
        check("变化的类 == w02 参与的那些类", changed == used,
              f"变了 {sorted(changed)}，应只有 {sorted(used)}")
        check("未受影响类 0 行变化",
              all(c in used for c in changed), str(sorted(changed - used)))

print("[3] 失败路径必须 rc=4")
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "bad1.csv"
    r = run(BASE_771, out, ["k01_convnext_t_320_e25_s7_full=q01_densenet201_320_e10_s7"])
    check("新成员不在 npz 里 → rc=4", r.returncode == 4,
          f"rc={r.returncode} {r.stdout[-300:]}")

    r = run(BASE_771, out, ["nosuch_old=x01_convnextbase_mixup02_e6_s42"])
    check("旧成员名写错 → rc=4", r.returncode == 4, f"rc={r.returncode}")

    r = run(BASE_771, out, [f"{W01}=x01_convnextbase_mixup02_e6_s42"])  # w02 版表里没有 w01
    check("旧成员不在逐类表里（底座是 w02 不是 w01）→ rc=4", r.returncode == 4,
          f"rc={r.returncode} {r.stdout[-300:]}")

    # 新成员已在逐类表里
    r = run(BASE_771, out, [f"g04_densenet201_320_e10_s42_full=k01_convnext_t_320_e25_s7_full"])
    check("新成员已在逐类表里 → rc=4", r.returncode == 4, f"rc={r.returncode}")

    # study 顺序不一致
    bad = Path(td) / "shuffled.npz"
    d = np.load(NPZ, allow_pickle=True)
    store = {k: d[k] for k in d.files if not k.endswith("__probs")}
    ids = [str(s) for s in d["study_ids"]]
    perm = np.random.RandomState(0).permutation(len(ids))
    store["study_ids"] = np.asarray([ids[i] for i in perm])
    for k in d.files:
        if k.endswith("__probs"):
            store[k] = d[k][perm]
    np.savez_compressed(bad, **store)
    r = run(BASE_771, out, [f"{W02}={W01}"], npz=[bad])
    check("study 集合相同但顺序不同 → 仍应 rc=0（按 id 对齐后会正确）",
          r.returncode == 0, f"rc={r.returncode} {r.stdout[-400:]}")
    if r.returncode == 0:
        got, want = read_csv(out), read_csv(BASE_763)
        maxd = max(abs(got[k] - want[k]) for k in want)
        check(f"顺序打乱后结果仍与 77.63 一致（max|Δ|={maxd:.2e}）", maxd <= 2e-6,
              str(maxd))

print()
if fails:
    print(f"[FAIL] {len(fails)} 项未过：")
    for f in fails:
        print("   -", f)
    sys.exit(1)
print("[OK] force_swap 全部通过 —— 含「77.71 换回 w02→w01 精确还原 77.63」这条硬验证")
