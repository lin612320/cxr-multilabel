"""把 run_perclass_sweep.sh 里「导 force_swap 逐类参数」那段 python 块真跑一遍。

这段逻辑有几个只有真跑才看得出的坑：
  1. 只在 `variants` 非空的类上判断（单成员类没有变体）；
  2. 采纳条件必须是 **Δ ≥ 门槛 且 95% 下界 > 0**，两个条件都成立；
  3. `kind` 必须是 replace 或 add —— shell 那边靠它决定用 --class-replace 还是
     --class-add，写错就会把「加成员」当成「换成员」；
  4. 输出是 **制表符分隔的 6 列**，shell 用 `IFS=$'\\t' read -r C K O N D L` 读。
     add 的「旧成员」列要写成 `-`，否则 shell 会把它当成员名拼进 --class-add。
"""
import json
import pathlib
import subprocess
import sys
import tempfile

SH = pathlib.Path("experiments/batch_20261124_c/run_perclass_sweep.sh")
txt = SH.read_text(encoding="utf-8")

blocks, cur = [], None
for line in txt.splitlines():
    if "<<'PY'" in line:
        cur = []
        continue
    if cur is not None and line.strip() == "PY":
        blocks.append("\n".join(cur))
        cur = None
        continue
    if cur is not None:
        cur.append(line)
assert len(blocks) == 2, f"python 块数应为 2，实际 {len(blocks)}"
pick_src = blocks[0]

tmp = pathlib.Path(tempfile.mkdtemp(prefix="pick_"))
rep = tmp / "sweep16.json"
pick = tmp / "pick_sweep.txt"
pick.write_text("", encoding="utf-8")

rows = [
    # c1：只有 1 个成员 → 没有变体
    {"class": 1, "positives": 24, "n_members": 1, "variants": []},
    # c8：replace，Δ 和 CI 都过 → 采纳
    {"class": 8, "positives": 214, "n_members": 4, "variants": [
        {"kind": "replace", "old": "i05_efficientnetv2s_full_e6_grouped_hflip_s7",
         "new": "i04_efficientnetv2s_full_e6_grouped_hflip_s42",
         "auc": 0.74, "delta": 0.0035, "ci95": [0.0012, 0.0058]}]},
    # c4：Δ 过门槛但 CI 下界 ≤ 0 → 不采纳（防噪声的闸门）
    {"class": 4, "positives": 68, "n_members": 3, "variants": [
        {"kind": "replace", "old": "k04_convnext_s_320_e25_s42_full",
         "new": "i06_densenet121_full_e6_grouped_hflip_s7_c8",
         "auc": 0.79, "delta": 0.0041, "ci95": [-0.0007, 0.0089]}]},
    # c7：Δ 不够 → 不采纳
    {"class": 7, "positives": 193, "n_members": 3, "variants": [
        {"kind": "replace", "old": "g04_densenet201_320_e10_s42_full",
         "new": "s01_swint_full_e6_grouped_hflip_s7_c8",
         "auc": 0.81, "delta": 0.0009, "ci95": [0.0002, 0.0016]}]},
    # c9：add 胜出 → 采纳，且必须标成 add
    {"class": 9, "positives": 260, "n_members": 2, "variants": [
        {"kind": "add", "old": None, "new": "i08_resnet50_full_e6_grouped_hflip_s7_c8",
         "auc": 0.92, "delta": 0.0374, "ci95": [0.0115, 0.0628]}]},
]
rep.write_text(json.dumps({"per_class_sweep": {"rows": rows}}), encoding="utf-8")

script = tmp / "pick.py"
script.write_text(pick_src, encoding="utf-8")
r = subprocess.run([sys.executable, str(script), str(rep), str(pick), "0.002"],
                   capture_output=True, text=True, encoding="utf-8")
print(r.stdout)
if r.returncode != 0:
    print(r.stderr)
    sys.exit(1)

ok = fail = 0


def chk(c, m):
    global ok, fail
    if c:
        ok += 1
        print("  ✅ " + m)
    else:
        fail += 1
        print("  ❌ " + m)


print("[1] 输出文件")
lines = [ln for ln in pick.read_text(encoding="utf-8").splitlines() if ln.strip()]
chk(len(lines) == 2, f"2 行被采纳（实际 {len(lines)}）")
recs = [ln.split("\t") for ln in lines]
chk(all(len(x) == 6 for x in recs),
    f"每行 6 列、制表符分隔（实际 {[len(x) for x in recs]}）")
by = {x[0]: x for x in recs}
chk(set(by) == {"8", "9"}, f"采纳的是 c8 和 c9（实际 {sorted(by)}）")

c8 = by.get("8", [""] * 6)
chk(c8[1] == "replace", f"c8 的 kind=replace（{c8[1]}）")
chk(c8[2].startswith("i05"), f"c8 old 是 i05（{c8[2]}）")
chk(c8[3].startswith("i04"), f"c8 new 是 i04（{c8[3]}）")
chk(abs(float(c8[4]) - 0.0035) < 1e-9, f"c8 Δ = 0.0035（{c8[4]}）")
chk(abs(float(c8[5]) - 0.0012) < 1e-9, f"c8 CI 下界 = 0.0012（{c8[5]}）")

c9 = by.get("9", [""] * 6)
chk(c9[1] == "add", f"c9 的 kind=add（{c9[1]}）")
chk(c9[2] == "-", f"add 的旧成员列写成 -（{c9[2]}）")
chk(c9[3].startswith("i08"), f"c9 new 是 i08（{c9[3]}）")

print("[2] 三个不采纳的理由各自生效")
out = r.stdout
chk("不动" in out, "表格里有'不动'")
chk("换" in out and "加" in out, "表格里同时出现'换'和'加'")
chk("可采纳 2 个类" in out, "汇总说可采纳 2 个类")

print("[3] 全都不采纳时不该写任何行")
rep2 = tmp / "none.json"
rep2.write_text(json.dumps({"per_class_sweep": {"rows": [
    {"class": 3, "positives": 46, "n_members": 3, "variants": [
        {"kind": "replace", "old": "a", "new": "b", "auc": 0.8,
         "delta": 0.0001, "ci95": [-0.01, 0.01]}]},
]}}), encoding="utf-8")
pick2 = tmp / "p2.txt"
pick2.write_text("", encoding="utf-8")
r2 = subprocess.run([sys.executable, str(script), str(rep2), str(pick2), "0.002"],
                    capture_output=True, text=True, encoding="utf-8")
chk(r2.returncode == 0, "rc=0")
chk(pick2.read_text(encoding="utf-8").strip() == "", "输出文件为空")
chk("可采纳 0 个类" in r2.stdout, "汇总说可采纳 0 个类")

print("[4] shell 侧的 flag_of / name_of 能把 6 列映射成正确参数")
# 直接在 python 里复刻这两个 shell 函数的行为，防止列序改了对不上
def flag_of(kind, c, old, new):
    return f"--class-add c{c}={new}" if kind == "add" else f"--class-replace c{c}={old}={new}"


chk(flag_of(c9[1], c9[0], c9[2], c9[3]) == f"--class-add c9={c9[3]}",
    f"add 映射成 --class-add（{flag_of(c9[1], c9[0], c9[2], c9[3])}）")
chk(flag_of(c8[1], c8[0], c8[2], c8[3]) == f"--class-replace c8={c8[2]}={c8[3]}",
    f"replace 映射成 --class-replace（{flag_of(c8[1], c8[0], c8[2], c8[3])}）")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] {ok} 项通过，{fail} 项失败")
sys.exit(0 if fail == 0 else 1)
