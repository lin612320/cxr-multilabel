"""tests/test_view_agg.py —— 钉住 ops/view_agg.py

最要紧的三条：
1. **LATERAL(2) 与 LL(3) 必须合并成同一组**（同体位两种写法），否则同一体位的
   样本被拆散，统计失真。
2. `rule="all"` 必须与现状**逐位相同**（零行为改变），否则线上 77.88 的底座被
   悄悄动了。
3. `view_idx` 全 OTHER 必须**硬失败** —— 那正是 collect_member_probs.py 里
   `view_map` 没传的真 bug 留下的痕迹，不能当正常数据静默跑。
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
PY = sys.executable
TOOL = REPO / "ops" / "view_agg.py"

from ops.view_agg import (  # noqa: E402
    FRONTAL, LATERAL, OTHER, GROUP_NAMES, HEADER,
    columns, macro_auc, study_view_mix, view_group, write_submission_like_base,
)

ok = fail = 0


def chk(c, m):
    global ok, fail
    if c:
        ok += 1
        print("  [OK] " + m)
    else:
        fail += 1
        print("  [NG] " + m)


# ---------------------------------------------------------------- 体位分组
print("[1] 体位分组：LATERAL 与 LL 是同一体位")
vg = view_group(np.array([0, 1, 2, 3, 4]))
chk(list(vg) == [FRONTAL, FRONTAL, LATERAL, LATERAL, OTHER], f"0/1→正位, 2/3→侧位: {list(vg)}")
chk(vg[2] == vg[3], "LATERAL(2) 与 LL(3) 同组（不许拆开）")
chk(vg[0] == vg[1] == FRONTAL, "AP 与 PA 都是正位")
chk(set(GROUP_NAMES) == {FRONTAL, LATERAL, OTHER}, "三组命名齐全")

# ---------------------------------------------------------------- study 构成
print()
print("[2] study 级体位构成")
sidx = np.array([0, 0, 1, 2, 2])
view = np.array([0, 3, 1, 4, 4])
hf, hl, ho, cnt = study_view_mix(sidx, view_group(view), 3)
chk(list(hf) == [True, True, False], f"有正位: {list(hf)}")
chk(list(hl) == [True, False, False], f"有侧位: {list(hl)}")
chk(list(ho) == [False, False, True], f"全 OTHER: {list(ho)}")
chk(list(cnt) == [2, 1, 2], f"图数: {list(cnt)}")

_hf, _hl, _, _ = study_view_mix(np.array([0, 0]), view_group(np.array([3, 3])), 1)
chk(list(_hl) == [True] and list(_hf) == [False], "只有 LL 的 study 记成「有侧位」")


# ---------------------------------------------------------------- 聚合规则
def _toy():
    """4 个 study：两者都有 / 只有正位 / 只有侧位 / 全 OTHER；信号=正位好侧位差。"""
    sidx = np.array([0, 0, 1, 2, 3])
    view = np.array([0, 3, 0, 3, 4])
    sig = np.array([0.9, 0.1, 0.9, 0.1, 0.5])
    img = np.repeat(sig[:, None], 10, axis=1)        # 10 类同信号，便于同时查 c1/c2
    rid_img = {"m1": img}
    per_class = {c: ["m1"] for c in range(1, 11)}
    ids = [f"s{i}" for i in range(4)]
    return rid_img, per_class, ids, sidx, view_group(view), 4


print()
print("[3] rule=all 必须与现状逐位相同")
rid, pc, ids, sidx0, vg0, n0 = _toy()
cols = columns(rid, pc, ids, sidx0, vg0, n0, "all")
chk(np.allclose(cols[1], [0.5, 0.9, 0.1, 0.5]), f"study 内等权均值: {cols[1]}")

print()
print("[4] frontal_only / lateral_only / drop_other")
f = columns(rid, pc, ids, sidx0, vg0, n0, "frontal_only")[1]
chk(np.allclose(f, [0.9, 0.9, 0.1, 0.5]), f"丢掉侧位、无正位则退回全部: {f}")
l = columns(rid, pc, ids, sidx0, vg0, n0, "lateral_only")[1]
chk(np.allclose(l, [0.1, 0.9, 0.1, 0.5]), f"只用侧位（对照）: {l}")
d = columns(rid, pc, ids, sidx0, vg0, n0, "drop_other")[1]
chk(np.allclose(d, [0.5, 0.9, 0.1, 0.5]), f"丢掉 OTHER、全 OTHER 则退回: {d}")

print()
print("[5] 单图 study 在任何规则下都不许动")
allc = columns(rid, pc, ids, sidx0, vg0, n0, "all")[1]
for rule in ("frontal_only", "lateral_only", "drop_other", "blend0.50"):
    c = columns(rid, pc, ids, sidx0, vg0, n0, rule)[1]
    chk(abs(c[1] - allc[1]) < 1e-12 and abs(c[2] - allc[2]) < 1e-12
        and abs(c[3] - allc[3]) < 1e-12, f"{rule} 下单图 study 不变")

print()
print("[6] blend 按体位平衡，不按图数加权")
_s = np.array([0, 0, 0, 0])
_v = np.array([0, 0, 0, 3])                      # 3 张 AP(0.9) + 1 张 LL(0.1)
_r = {"m1": np.repeat(np.array([[0.9], [0.9], [0.9], [0.1]]), 10, axis=1)}
_p = {c: ["m1"] for c in range(1, 11)}
b = columns(_r, _p, ["s0"], _s, view_group(_v), 1, "blend0.50")[1][0]
chk(abs(b - 0.5) < 1e-12, f"blend0.50 = (0.9+0.1)/2 = {b}")
a = columns(_r, _p, ["s0"], _s, view_group(_v), 1, "all")[1][0]
chk(abs(a - 0.7) < 1e-12, f"all = 按图数加权 = {a}")
bw1 = columns(rid, pc, ids, sidx0, vg0, n0, "blend1.00")[1]
chk(abs(bw1[0] - f[0]) < 1e-12 and abs(bw1[1] - f[1]) < 1e-12,
    "w=1 在两者都有的 study 上等于 frontal_only")
bw0 = columns(rid, pc, ids, sidx0, vg0, n0, "blend0.00")[1]
chk(abs(bw0[0] - 0.1) < 1e-12, f"w=0 → 侧位均值 = {bw0[0]}")

print()
print("[7] 逐类只用自己那几名成员")
rid2 = {"m1": rid["m1"].copy(), "m2": np.zeros_like(rid["m1"]) + 0.5}
pc2 = dict(pc)
pc2[1] = ["m2"]
c2 = columns(rid2, pc2, ids, sidx0, vg0, n0, "all")
chk(np.allclose(c2[1], 0.5), f"c1 只认 m2: {c2[1]}")
chk(np.allclose(c2[2], [0.5, 0.9, 0.1, 0.5]), f"c2 仍用 m1: {c2[2]}")

print()
print("[8] macro AUC（10 类等权）")
y1 = np.array([[1.0], [0.0], [0.0], [1.0]])
Y10 = np.tile(y1, (1, 10))
perfect = {c: np.array([0.9, 0.1, 0.2, 0.8]) for c in range(1, 11)}
chk(abs(macro_auc(perfect, Y10) - 1.0) < 1e-12, "完美分离 = 1.0")
chk(abs(macro_auc({c: np.zeros(4) for c in range(1, 11)}, Y10) - 0.5) < 1e-12, "常量 = 0.5")
half = dict(perfect)
half[1] = np.array([0.5, 0.5, 0.5, 0.5])         # c1 掉到随机 → 9 类 1.0 + 1 类 0.5
chk(abs(macro_auc(half, Y10) - 0.95) < 1e-12, f"逐类等权平均 = 0.95（{macro_auc(half, Y10):.4f}）")

# ---------------------------------------------------------------- 门卫
print()
print("[9] 缺 view_idx / 全 OTHER 必须硬失败")
tmp = Path(tempfile.mkdtemp(prefix="va_"))
np.random.RandomState(0).rand(4, 10)
base_d = {"study_idx": np.array([0, 0, 1, 1]),
          "study_ids": np.array(["s0", "s1", "s2", "s3"]),
          "m1__img": np.random.RandomState(0).rand(4, 10)}
np.savez(tmp / "no_view.npz", **base_d)
np.savez(tmp / "all_other.npz", **base_d, view_idx=np.array([4, 4, 4, 4]))
np.savez(tmp / "good.npz", **base_d, view_idx=np.array([0, 3, 0, 4]))
lab = tmp / "labels.csv"
with lab.open("w", encoding="utf-8", newline="") as _f:
    _w = csv.writer(_f)
    _w.writerow(["Subject_id", "Study_id", "Predict_class"])
    for i in range(4):
        _w.writerow([f"p{i}", f"s{i}", "1" if i % 2 == 0 else ""])
pj = tmp / "pc.json"
pj.write_text(json.dumps({"per_class_members": {f"c{c}": ["m1"] for c in range(1, 11)}}),
              encoding="utf-8")


def _run(npz):
    return subprocess.run([PY, str(TOOL), "--valid-npz", str(npz),
                           "--per-class-json", str(pj), "--labels-csv", str(lab),
                           "--out-dir", str(tmp / "o")],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


r = _run(tmp / "no_view.npz")
chk(r.returncode == 4, f"缺 view_idx → rc=4（实际 {r.returncode}）")
chk("view_idx" in r.stdout, "报错点名 view_idx")
r = _run(tmp / "all_other.npz")
chk(r.returncode == 4, f"全 OTHER → rc=4（实际 {r.returncode}）")
chk("view_map" in r.stdout, "报错点名 view_map（采集时没传）")

print()
print("[10] 正常跑通并落报告")
r = _run(tmp / "good.npz")
chk(r.returncode == 0, f"rc=0（实际 {r.returncode}）{r.stdout[-300:] if r.returncode else ''}")
rep = json.loads((tmp / "o" / "view_agg_report.json").read_text(encoding="utf-8"))
chk(rep["rules"][0]["rule"] == "all" and rep["rules"][0]["delta"] == 0.0, "基线行是 all 且 delta=0")
chk(len(rep["rules"]) == 1 + 3 + 5, f"all + 3 规则 + 5 档 blend = {len(rep['rules'])}")
chk(rep["test_composition"] is None, "没给 test 时 test_composition 为 null")

# ---------------------------------------------------------------- 出件
print()
print("[11] 出件跟随底座的 study 顺序与换行符")
bpath = tmp / "base.csv"
with bpath.open("w", encoding="utf-8", newline="") as _f:
    _w = csv.writer(_f, lineterminator="\r\n")
    _w.writerow(HEADER)
    for s, p in (("s1", "p0"), ("s0", "p0")):          # 顺序故意与 ids 相反
        for c in range(1, 11):
            _w.writerow([p, s, c, "0.100000"])
out = write_submission_like_base(bpath, np.full((2, 10), 0.7), ["s0", "s1"], tmp / "o.csv")
raw = out.read_bytes()
chk(b"\r\n" in raw and raw.count(b"\r\n") == 21, f"CRLF 跟随底座（{raw.count(b'\r\n')} 行）")
rows = list(csv.reader(out.open(encoding="utf-8")))
chk(rows[1][1] == "s1" and rows[1][3] == "0.700000", "第 1 行是 s1 且值已更新")
chk(rows[11][1] == "s0", "第 11 行是 s0")

bad = tmp / "b2.csv"
with bad.open("w", encoding="utf-8", newline="") as _f:
    _w = csv.writer(_f)
    _w.writerow(HEADER)
    for c in range(1, 11):
        _w.writerow(["p9", "sZ", c, "0.1"])
rc = None
try:
    write_submission_like_base(bad, np.zeros((1, 10)), ["s0"], tmp / "o2.csv")
except SystemExit as e:
    rc = e.code
chk(rc == 4, f"底座里有缺失 study → SystemExit(4)（实际 {rc}）")

print()
print("[12] csv_diff：复现校验的比较器")
from ops.view_agg import csv_diff  # noqa: E402


def _mk_sub(p: Path, val: float, study="s0"):
    with p.open("w", encoding="utf-8", newline="") as _f:
        _w = csv.writer(_f)
        _w.writerow(HEADER)
        for c in range(1, 11):
            _w.writerow(["p0", study, c, f"{val:.6f}"])


_mk_sub(tmp / "x1.csv", 0.5)
_mk_sub(tmp / "x2.csv", 0.5)
chk(csv_diff(tmp / "x1.csv", tmp / "x2.csv")["max_abs"] == 0.0, "同一份 = 0")
_mk_sub(tmp / "x3.csv", 0.500001)
chk(abs(csv_diff(tmp / "x1.csv", tmp / "x3.csv")["max_abs"] - 1e-6) < 1e-12,
    "差 1e-6 能测出来")
_mk_sub(tmp / "x4.csv", 0.5, study="sZ")
_d4 = csv_diff(tmp / "x1.csv", tmp / "x4.csv")
chk(_d4["n"] == 0 and _d4["only_a"] == 10, f"study 对不上时不硬算（{_d4}）")

print()
print("[13] --valid-suffix __img_tta 走 TTA 那一份")
base_d2 = {k: v for k, v in base_d.items() if k not in ("view_idx", "m1__img")}
np.savez(tmp / "tta.npz", **base_d2, view_idx=np.array([0, 3, 0, 4]),
         m1__img_tta=np.random.RandomState(1).rand(4, 10))
r = subprocess.run([PY, str(TOOL), "--valid-npz", str(tmp / "tta.npz"),
                    "--per-class-json", str(pj), "--labels-csv", str(lab),
                    "--valid-suffix", "__img_tta", "--out-dir", str(tmp / "o_tta")],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
chk(r.returncode == 0, f"__img_tta 可读（rc={r.returncode}）{r.stdout[-200:] if r.returncode else ''}")
rep2 = json.loads((tmp / "o_tta" / "view_agg_report.json").read_text(encoding="utf-8"))
chk(rep2["valid_suffix"] == "__img_tta", "报告里记下了用的哪一份")
r = subprocess.run([PY, str(TOOL), "--valid-npz", str(tmp / "tta.npz"),
                    "--per-class-json", str(pj), "--labels-csv", str(lab),
                    "--out-dir", str(tmp / "o_bad")],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
chk(r.returncode == 4, "拿 __img 去读只有 __img_tta 的文件要硬失败")

print()
print("[14] 多成员类不许被放大成员数倍（2026-11-03 的真实 bug）")
# 第一版把「成员的和」直接除以图数、忘了再除成员数 ⇒ 每类被放大 len(members) 倍。
# valid 上完全看不出来（每类乘常数是保序变换、AUC 一位不变，0.821252 照样对），
# 只有落到 CSV 才暴露：mean 0.79 vs 底座 0.42。
_s3 = np.array([0, 0, 1])                 # study0 两图，study1 一图
_v3 = np.array([0, 3, 0])
_r3 = {f"m{i}": np.repeat(np.array([[0.6], [0.2], [0.4]]), 10, axis=1) for i in range(1, 4)}
_p3 = {c: ["m1", "m2", "m3"] for c in range(1, 11)}
c3 = columns(_r3, _p3, ["s0", "s1"], _s3, view_group(_v3), 2, "all")
chk(np.allclose(c3[1], [0.4, 0.4]), f"3 成员同值 → 均值不变（{c3[1]}）")
chk(c3[1].max() <= 1.0 + 1e-12, "多成员类仍在 [0,1] 内")

_r4 = {"a": np.repeat(np.array([[0.8], [0.4], [0.6]]), 10, axis=1),
       "b": np.repeat(np.array([[0.2], [0.0], [0.2]]), 10, axis=1)}
_p4 = {c: ["a", "b"] for c in range(1, 11)}
c4 = columns(_r4, _p4, ["s0", "s1"], _s3, view_group(_v3), 2, "all")
# study0: a 均值 0.6、b 均值 0.1 → (0.6+0.1)/2 = 0.35；study1: (0.6+0.2)/2 = 0.4
chk(np.allclose(c4[1], [0.35, 0.4]), f"成员等权平均（{c4[1]}）")

for rule in ("frontal_only", "lateral_only", "drop_other", "blend0.50", "blend1.00"):
    v = columns(_r4, _p4, ["s0", "s1"], _s3, view_group(_v3), 2, rule)[1]
    chk(v.max() <= 1.0 + 1e-12 and v.min() >= -1e-12, f"{rule} 落在 [0,1]（max {v.max():.3f}）")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] view_agg {ok} 项通过，{fail} 项失败")
sys.exit(0 if fail == 0 else 1)
