"""tests/test_seed_gate.py — 钉住 1124_a 那个真 bug：判据只打在屏幕上，拦不住下游

事故（2026-11-02 21:34 那一轮，作业 127824 的反馈原文）：

    任务 4：r01 Δ=−0.013116 判死、r02 Δ=−0.008310 判死，成立 0 份
    任务 6：**仍然生成了 cand_swap_r01.csv / cand_swap_r02.csv**
    ⚠️ 脚本缺陷：任务 6/7 出 cand_swap_*.csv 时没有读取任务 4 的 Δ 门控

根因：任务 4 的 python 块只把「通过名单」print 到 stdout，没落盘；
任务 6 用的是 `$TRAIN_OK`（所有训练成功的成员），于是判死也照样出件。

这个测试不跑 bash，只钉三件事：
  1. 脚本里任务 4 必须把名单写进 pass_auc.txt；
  2. 任务 6 必须真的读这个文件做 `grep -qxF` 式校验；
  3. 复刻那一刻的真实输入，确认门控结论是「0 份。
"""
import pathlib
import re
import sys

SH = pathlib.Path("experiments/batch_20261124_a/run_smooth_seed.sh")
ok = fail = 0


def chk(c, m):
    global ok, fail
    if c:
        ok += 1
        print("  ✅ " + m)
    else:
        fail += 1
        print("  ❌ " + m)


if not SH.exists():
    print(f"[SKIP] 缺 {SH}")
    raise SystemExit(0)

txt = SH.read_text(encoding="utf-8")

print("[1] 任务 4 必须把通过名单落盘")
chk("pass_auc.txt" in txt, "脚本里出现 pass_auc.txt")
chk(re.search(r'pass_file\s*=\s*out\s*/\s*"pass_auc\.txt"', txt) is not None,
    "任务 4 用 out / 'pass_auc.txt' 构造路径")
chk("pass_file.write_text" in txt, "任务 4 真的写文件（不是只 print）")
chk(re.search(r'good\s*=\s*\[n for n,\s*dd in rows if dd >= thr\]', txt) is not None,
    "通过名单 = Δ ≥ thr 的那些（与判据同源，不是另算一遍）")

print("[2] 任务 6 必须读它，而不是用 TRAIN_OK")
chk('PASS_FILE=$OUT/pass_auc.txt' in txt, "任务 6 定义了 PASS_FILE")
chk(re.search(r'grep -qxF "\$TAG" "\$PASS_FILE"', txt) is not None,
    "任务 6 用 grep -qxF 逐份校验（名单为空时 grep 非零 → 自然跳过）")
# 关键：判死成员不能再走到 force_swap。
# 用 `echo "===== 任务 6` 定位（`===== 任务 6` 在 `# ====…==== 任务 6` 的分隔注释里也会命中）
i6 = txt.index('echo "===== 任务 6')
i7 = txt.index('echo "===== 任务 7', i6)
blk = txt[i6:i7]
chk("force_swap.py" in blk, "任务 6 里确实有 force_swap 调用")
chk(blk.find("grep -qxF") < blk.find("force_swap.py"),
    "grep 校验在 force_swap 之前（顺序对了才拦得住）")
chk("不生成替换 CSV" in blk, "跳过的分支有明确日志")

print("[3] 复刻那一刻的输入，门控结论必须是 0 份")
# 作业 127824 的真实数字
TRAIN_OK = ["r01_densenet201_320_e10_s7_full", "r02_convnextt_ssl_320_e10_s7_full"]
DELTA = {"r01_densenet201_320_e10_s7_full": -0.013116,
         "r02_convnextt_ssl_320_e10_s7_full": -0.008310}
THR = 0.002


def gate(train_ok, delta, thr):
    """复刻：任务 4 写名单 → 任务 6 逐份 grep -qxF。"""
    pas = [n for n in train_ok if delta.get(n, float("-inf")) >= thr]
    return [n for n in train_ok if n in set(pas)]


got = gate(TRAIN_OK, DELTA, THR)
chk(got == [], f"判死时通过名单为空（实际 {got}）")
chk(len(got) != len(TRAIN_OK), "旧写法（直接用 TRAIN_OK）会出 2 份，新写法 0 份 —— 差异被钉住")

print("[4] 正常情况仍要能通过")
d2 = dict(DELTA, **{"r01_densenet201_320_e10_s7_full": +0.004})
got2 = gate(TRAIN_OK, d2, THR)
chk(got2 == ["r01_densenet201_320_e10_s7_full"], f"只有 r01 过门槛时只出 r01（实际 {got2}）")
d3 = {k: +0.005 for k in TRAIN_OK}
chk(gate(TRAIN_OK, d3, THR) == TRAIN_OK, "两份都过时两份都出（门控不是一刀切关死）")
d4 = {k: +0.001 for k in TRAIN_OK}
chk(gate(TRAIN_OK, d4, THR) == [], "±0.002 区间内（+0.001）也不出 —— 与判据 B 一致")

print("[5] 脚本的 6 个 python 块仍能编译")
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
chk(len(blocks) == 6, f"6 个 python 块（实际 {len(blocks)}）")
bad = 0
for i, b in enumerate(blocks, 1):
    try:
        compile(b, f"b{i}", "exec")
    except SyntaxError as e:
        bad += 1
        print(f"    块{i}: {e}")
chk(bad == 0, "全部可编译")

print()
print(f"[{'OK' if fail == 0 else 'FAIL'}] seed 门控 {ok} 项通过，{fail} 项失败")
sys.exit(0 if fail == 0 else 1)
