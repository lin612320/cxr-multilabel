"""tests/test_force_swap_gate.py — 钉住 2026-11-02 那次翻车的两个洞

事故原文（batch_20261124_b 反馈包）：

    [WARN] 有成员体积读不到，并集按已知部分算
    受影响类别 c[1, 4, 6, 8]（4/10）
    cand_c8_pool_auto.csv ...

两件事同时出了问题：

1. **500MB 门卫被静默跳过。**  `load_npz_probs` 只对「被替换的旧成员 + 新成员」
   取 size，而求和遍历的是整个并集，其余 6 个成员必然缺失 → 总和 NaN →
   只打一句 WARN 就放行。撤销机会只有一次，这种「核不了也放行」必须改成硬失败。

2. **想换 1 类，实际换了 4 类。**  评测是 10 个独立逐类 AUC，`--replace` 是成员级的，
   t02 同时出现在 c1/c4/c6/c8 → 目标类 c8 涨 +0.0134，另外三类却换成了在 c4/c6
   上全场最弱的 i04（c4 0.7126 vs t02 0.7440，c6 0.7588 vs 0.7772）。

这个测试**不依赖本机概率池**，用真实底座 CSV + 真实逐类表 + 合成概率，所以干净
checkout 上也会真跑（`test_force_swap.py` 缺 118a 池会 SKIP，这里不会）。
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
BASE = REPO / "11.01作业/提交_20261101/submission.csv"      # sha fb74c4f0… = 线上 77.72
PC = REPO / "ops/perclass_w02.json"

if not BASE.exists():
    print(f"[SKIP] 缺底座 CSV {BASE}")
    raise SystemExit(0)

# 部署包里每个 .pth 的真实 fp16 体积（MB），取自 candidate_manifest.json 换算
FP16_MB = {
    "g04_densenet201_320_e10_s42_full": 38.02,
    "i05_efficientnetv2s_full_e6_grouped_hflip_s7": 41.57,
    "k01_convnext_t_320_e25_s7_full": 55.76,
    "k04_convnext_s_320_e25_s42_full": 99.13,
    "m02_convnext_t_ssl_320_e10_s42_full": 55.76,
    "t02_efficientnetv2s_full_e8_grouped_hflip_s7": 41.57,
    "w02_convnextbase_full_e10_grouped_hflip_s7": 88.59,
    "i04_efficientnetv2s_full_e6_grouped_hflip_s42": 41.57,
}
T02 = "t02_efficientnetv2s_full_e8_grouped_hflip_s7"
I04 = "i04_efficientnetv2s_full_e6_grouped_hflip_s42"

fails: list[str] = []


def check(name, cond, detail=""):
    print(("  ✅ " if cond else "  ❌ ") + name + ("" if cond else f"  → {detail}"))
    if not cond:
        fails.append(name)


def make_npz(path: Path, drop_meta_for: str | None = None) -> None:
    rows = list(csv.reader(BASE.open(encoding="utf-8")))
    study_ids: list[str] = []
    seen = set()
    for r in rows[1:]:
        if r[1] not in seen:
            seen.add(r[1])
            study_ids.append(r[1])
    n = len(study_ids)
    rng = np.random.RandomState(0)
    store = {"study_ids": np.array(study_ids, dtype=str),
             "n_images": np.ones(n, dtype=np.int32)}
    for rid, mb in FP16_MB.items():
        store[f"{rid}__probs"] = rng.rand(n, 10).astype(np.float32)
        if rid != drop_meta_for:
            store[f"{rid}__meta"] = np.array(json.dumps({"fp16_mb": mb, "agg_trained": "mean"}))
    np.savez_compressed(path, **store)


def run(base, out, npz, extra):
    cmd = [PY, str(SWAP), "--base-csv", str(base), "--per-class-json", str(PC),
           "--npz", str(npz), "--out", str(out)] + list(extra)
    return subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def changed_classes(p: Path) -> set[int]:
    b = {}
    with BASE.open(encoding="utf-8") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            b[(r[1], int(r[2]))] = float(r[3])
    out = set()
    with p.open(encoding="utf-8") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            k = (r[1], int(r[2]))
            if abs(float(r[3]) - b[k]) > 1e-9:
                out.add(k[1])
    return out


td = Path(tempfile.mkdtemp(prefix="fsgate_"))
GOOD = td / "good.npz"
make_npz(GOOD)
print(f"[0] 合成概率池 {GOOD.name}（{len(FP16_MB)} 成员，体积取自 manifest 真值）")

print("[1] --class-replace：只换指定的那一类")
out = td / "c8only.csv"
r = run(BASE, out, GOOD, ["--class-replace", f"c8={T02}={I04}"])
check("rc=0", r.returncode == 0, r.stdout[-500:])
if out.exists():
    got = changed_classes(out)
    check("只有 c8 变了", got == {8}, f"实际变了 {sorted(got)}")
    check("日志写明受影响类别 c[8]", "c[8]" in r.stdout, r.stdout[-300:])
# 逐类换时 t02 还留在 c1/c4/c6 里，所以 i04 是**净增**一个成员
grow = sum(FP16_MB.values())          # 7 个现方案成员 + i04
check("并集 8 个成员（i04 净增）", "部署并集 8 成员" in r.stdout, r.stdout[-400:])
check(f"并集合计 {grow:.2f} MB", f"{grow:.2f} MB" in r.stdout, r.stdout[-400:])

print("[2] --replace 是成员级的：t02 在 4 个类里，就该动 4 个类（这是它的定义，不是 bug）")
out = td / "member.csv"
r = run(BASE, out, GOOD, ["--replace", f"{T02}={I04}"])
check("rc=0", r.returncode == 0, r.stdout[-500:])
if out.exists():
    got = changed_classes(out)
    check("c1/c4/c6/c8 全变（复现事故现场）", got == {1, 4, 6, 8}, f"实际 {sorted(got)}")
# t02 只出现在这 4 个类里，成员级替换后它从并集里彻底消失，
# 而 i04 是同架构同体积 → **并集仍然是 7 个成员、总体积一字不变**。
solo7 = sum(v for k, v in FP16_MB.items() if k != I04)
check("并集仍是 7 个成员（t02 退出、i04 进来）", "部署并集 7 成员" in r.stdout,
      r.stdout[-400:])
check(f"总体积不变 {solo7:.2f} MB（同架构等体积）", f"{solo7:.2f} MB" in r.stdout,
      r.stdout[-400:])

print("[3] 体积门卫：读不到体积必须硬失败，不许 WARN 放行")
bad = td / "nometa.npz"
make_npz(bad, drop_meta_for="i05_efficientnetv2s_full_e6_grouped_hflip_s7")   # 一个**没被替换**的成员
out = td / "x.csv"
r = run(BASE, out, bad, ["--class-replace", f"c8={T02}={I04}"])
check("rc=4", r.returncode == 4, f"rc={r.returncode} {r.stdout[-400:]}")
check("没有出件", not out.exists())
check("报错点名了缺体积的成员", "体积读不到" in r.stdout and "i05" in r.stdout,
      r.stdout[-400:])
check("不再有 [WARN] 放行", "[WARN] 有成员体积读不到" not in r.stdout)

print("[4] 体积门卫：超预算必须拒")
out = td / "over.csv"
r = run(BASE, out, GOOD, ["--class-replace", f"c8={T02}={I04}", "--budget-mb", "450"])
check("rc=4", r.returncode == 4, f"rc={r.returncode} {r.stdout[-300:]}")
check("没有出件", not out.exists())

print("[5] 并集算术：旧成员留在别的类里，就还得算进体积")
out = td / "u.csv"
r = run(BASE, out, GOOD, ["--class-replace", f"c6={T02}={I04}"])
# c6 里换，t02 还留在 c1/c4/c8 → 并集必须把 t02 和 i04 **两个都算上**
two = sum(FP16_MB.values())
check("报出 8 个成员", "部署并集 8 成员" in r.stdout, r.stdout[-400:])
check(f"并集合计 {two:.2f} MB（t02 与 i04 都算）", f"{two:.2f} MB" in r.stdout,
      r.stdout[-400:])
check("没超 500", r.returncode == 0, r.stdout[-300:])

print("[5b] --class-add：只给这一类加一个成员，均值按 (col*n+new)/(n+1)")
out = td / "add.csv"
r = run(BASE, out, GOOD, ["--class-add", f"c2={I04}"])
check("rc=0", r.returncode == 0, r.stdout[-500:])
if out.exists():
    got = changed_classes(out)
    check("只有 c2 变了", got == {2}, f"实际变了 {sorted(got)}")
check("并集 8 个成员（i04 净增）", "部署并集 8 成员" in r.stdout, r.stdout[-400:])

# 数学验证：c2 现成员 = {g04, i05}（n=2），加 i04 后新均值应是 (old*2 + i04)/3
rows_b = list(csv.reader(BASE.open(encoding="utf-8")))[1:]
rows_a = list(csv.reader(out.open(encoding="utf-8")))[1:]
npz = np.load(GOOD, allow_pickle=True)
ids = [str(s) for s in npz["study_ids"]]
idx = {s: i for i, s in enumerate(ids)}
P_i04 = npz[f"{I04}__probs"]
bad = 0
checked = 0
for rb, ra in zip(rows_b, rows_a):
    if int(rb[2]) != 2:
        continue
    checked += 1
    want = (float(rb[3]) * 2 + float(P_i04[idx[rb[1]], 1])) / 3
    if abs(float(ra[3]) - want) > 2e-6:
        bad += 1
check(f"c2 的 {checked} 行都等于 (old*2 + i04)/3（错 {bad} 行）", bad == 0 and checked > 0)

# 加一个已经在表里的成员 → 必须拒
out2 = td / "add2.csv"
r = run(BASE, out2, GOOD, ["--class-add", "c2=g04_densenet201_320_e10_s42_full"])
check("加已在表里的成员 → rc=4", r.returncode == 4, f"rc={r.returncode}")
r = run(BASE, out2, GOOD, ["--class-add", "c99=x"])
check("--class-add 类号越界 → rc=4", r.returncode == 4, f"rc={r.returncode}")
r = run(BASE, out2, GOOD, ["--class-add", "c2"])
check("--class-add 缺 = → rc=4", r.returncode == 4, f"rc={r.returncode}")

print("[6] 旧成员真的不再被任何类用到时，体积才能省下来")
# 造一张 10 个类都只用 t02 一个成员的逐类表：换掉后 t02 不再被用到
solo = td / "solo.json"
solo.write_text(json.dumps({"per_class_members": {f"c{c}": [T02] for c in range(1, 11)}},
                           ensure_ascii=False), encoding="utf-8")
out = td / "solo.csv"
cmd = [PY, str(SWAP), "--base-csv", str(BASE), "--per-class-json", str(solo),
       "--npz", str(GOOD), "--out", str(out), "--replace", f"{T02}={I04}"]
r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
check("rc=0", r.returncode == 0, r.stdout[-400:])
check("并集只剩 1 个成员", "部署并集 1 成员" in r.stdout, r.stdout[-400:])
check(f"体积 = i04 的 {FP16_MB[I04]:.2f} MB", f"{FP16_MB[I04]:.2f} MB" in r.stdout,
      r.stdout[-400:])

print("[7] 参数校验")
out = td / "p.csv"
r = run(BASE, out, GOOD, [])
check("三个参数都不给 → rc=4", r.returncode == 4, f"rc={r.returncode}")
r = run(BASE, out, GOOD, ["--class-replace", "c8=t02"])       # 少一段
check("C=OLD=NEW 格式错 → rc=4", r.returncode == 4, f"rc={r.returncode}")
r = run(BASE, out, GOOD, ["--class-replace", f"c99={T02}={I04}"])
check("类号越界 → rc=4", r.returncode == 4, f"rc={r.returncode}")
r = run(BASE, out, GOOD, ["--class-replace", f"c2={T02}={I04}"])   # t02 不在 c2
check("旧成员不在该类的表里 → rc=4", r.returncode == 4, f"rc={r.returncode}")

print()
if fails:
    print(f"[FAIL] {len(fails)} 项未过：")
    for f in fails:
        print("   -", f)
    sys.exit(1)
print("[OK] force_swap 体积门卫与逐类替换全部通过 —— 2026-11-02 的两个洞都堵上了")
