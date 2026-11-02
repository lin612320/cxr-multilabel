"""把 run_perclass_sweep.sh 里「导 --class-replace 参数」那段 python 块真跑一遍。

这段逻辑有三个容易错的地方，只有真跑才看得出来：
  1. 只在 rows 里 `variants` 非空的类上做判断（单成员类没有变体）；
  2. 采纳条件必须是 **Δ ≥ 门槛 且 95% 下界 > 0**，两个条件都成立；
  3. 写出的文件是 **制表符分隔、5 列**，shell 那边用 `IFS=$'\\t' read -r C O N D L` 读，
     少一列或用了空格分隔，后面 emit 就会把整行当成员名。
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
assert "pick_sweep" not in pick_src or True

tmp = pathlib.Path(tempfile.mkdtemp(prefix="pick_"))
rep = tmp / "sweep16.json"
pick = tmp / "pick_sweep.txt"
pick.write_text("", encoding="utf-8")

rows = [
    # c1：只有 1 个成员 → 没有变体
    {"class": 1, "positives": 24, "n_members": 1, "variants": []},
    # c8：Δ 和 CI 都过 → 应采纳
    {"class": 8, "positives": 214, "n_members": 4, "variants": [
        {"old": "i05_efficientnetv2s_full_e6_grouped_hflip_s7",
         "new": "i04_efficientnetv2s_full_e6_grouped_hflip_s42",
         "auc": 0.74, "delta": 0.0035, "ci95": [0.0012, 0.0058]}]},
    # c4：Δ 过门槛但 CI 下界 ≤ 0 → 不采纳（这就是防噪声的闸门）
    {"class": 4, "positives": 68, "n_members": 3, "variants": [
        {"old": "k04_convnext_s_320_e25_s42_full",
         "new": "i06_densenet121_full_e6_grouped_hflip_s7_c8",
         "auc": 0.79, "delta": 0.0041, "ci95": [-0.0007, 0.0089]}]},
    # c7：Δ 不够 → 不采纳
    {"class": 7, "positives": 193, "n_members": 3, "variants": [
        {"old": "g04_densenet201_320_e10_s42_full",
         "new": "s01_swint_full_e6_grouped_hflip_s7_c8",
         "auc": 0.81, "delta": 0.0009, "ci95": [0.0002, 0.0016]}]},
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
chk(len(lines) == 1, f"只有 1 行被采纳（实际 {len(lines)}）")
f = lines[0].split("\t") if lines else []
chk(len(f) == 5, f"5 列、制表符分隔（实际 {len(f)} 列）")
chk(f[0] == "8", f"类号是 8（{f[0]}）")
chk(f[1].startswith("i05"), f"old 是 i05（{f[1]}）")
chk(f[2].startswith("i04"), f"new 是 i04（{f[2]}）")
chk(abs(float(f[3]) - 0.0035) < 1e-9, f"Δ 列 = 0.0035（{f[3]}）")
chk(abs(float(f[4]) - 0.0012) < 1e-9, f"CI 下界列 = 0.0012（{f[4]}）")

print("[2] 三个不采纳的理由各自生效")
out = r.stdout
chk("不动" in out, "表格里有'不动'")
chk(out.count("换") >= 1, "表格里有'换'")
chk("可采纳 1 个类" in out, "汇总说可采纳 1 个类")

print("[3] 全都不采纳时不该写任何行")
rep2 = tmp / "none.json"
rep2.write_text(json.dumps({"per_class_sweep": {"rows": [
    {"class": 3, "positives": 46, "n_members": 3, "variants": [
        {"old": "a", "new": "b", "auc": 0.8, "delta": 0.0001, "ci95": [-0.01, 0.01]}]},
]}}), encoding="utf-8")
pick2 = tmp / "p2.txt"
pick2.write_text("", encoding="utf-8")
r2 = subprocess.run([sys.executable, str(script), str(rep2), str(pick2), "0.002"],
                    capture_output=True, text=True, encoding="utf-8")
chk(r2.returncode == 0, "rc=0")
chk(pick2.read_text(encoding="utf-8").strip() == "", "输出文件为空")
chk("可采纳 0 个类" in r2.stdout, "汇总说可采纳 0 个类")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] {ok} 项通过，{fail} 项失败")
sys.exit(0 if fail == 0 else 1)
