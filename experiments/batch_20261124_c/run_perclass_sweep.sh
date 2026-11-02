#!/bin/bash
# batch_20261124_c —— 逐类换成员：从"猜单模谁强"改成"直接量融合 AUC"
#
# ============================ 上一批（1124_b）发生了什么 ============================
#
# 结论先说：**c8 打不动。** 13 个成员在 c8 上的单模 AUC 全部落在 0.6974~0.7317，
# 而现方案的 4 成员融合已经 0.7306 —— 离池里最强的单模只差 0.0011。
# 新训的三个池外架构（swin_t / densenet121 / resnet50）在 c8 上更差：
#   0.7116 / 0.7128 / 0.7201
# 也就是说 c8 是这类片子本身的难点，不是"模型池没配好"。**"c8 从 0.7306 冲到 0.78"
# 这条路走不通，之前那句 +0.49 分的预期作废。**
#
# 而且上一批暴露了两个真 bug（都在本批前修完了）：
#   1. `--replace` 是**成员级**的：想换 c8 的一格，实际把 t02 在 c1/c4/c6/c8
#      四个类里一起换掉了。c8 涨 +0.0134，但 c4/c6 换上的 i04 恰恰是那两类里
#      全场最弱的（c4 0.7126 vs 0.7440，c6 0.7588 vs 0.7772）→ 净亏。
#      → ops/force_swap.py 新增 `--class-replace C=OLD=NEW`，只动指定的那一类。
#   2. 500MB 门卫被静默跳过（只对被替换的两个成员取体积，其余取不到 → 总和 NaN
#      → 只打一句 WARN 就放行）。→ 改成按**整个并集**取体积，取不到就**硬失败**。
#
# ============================ 这一批要回答什么 ============================
#
# 只有一个问题：**10 个类里，有没有哪个类换个成员能真的涨？**
# 判据不再是"单模逐类 AUC 谁高"（那个已经证明不等价），而是：
#   ops/agg_diagnose.py --per-class-sweep
#   → 逐类枚举所有「换掉一个成员」的方案，用 study-mean 口径**直接算融合 AUC**
#   → 每个类 Top5 再做 1000 轮 **配对 patient-cluster bootstrap**
#   → 只有「Δ ≥ +0.002 且 95% 区间下界 > 0」才算可采纳
#
# +0.002 这个门槛的意思：macro +0.002 ⇒ 展示分 +0.2，而九次线上实测里
# 幅度 0.03 级的改动是安全的、0.18 级以上的大改动必掉。所以本批只交
# 「单类、单成员、小幅度」的候选，不做跨类大改。
#
# 时间：16 成员概率 ~6min + 逐类枚举与 bootstrap ~8min + 出 CSV/校验 ~5min ≈ 20 分钟。
#   （本批是纯评测，不训模型。用户要求"每轮 ≥40 分钟"是给训练轮定的；
#    这一轮是决策轮，把 20 分钟能定的事拖成 40 分钟只是浪费队列。）
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=1:00:00 \
#     --wrap="bash experiments/batch_20261124_c/run_perclass_sweep.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_c
LOGS=$OUT/logs
PROBS=$OUT/_probs
mkdir -p "$LOGS" "$PROBS"

CACHE_ROOTS="$HOME/projects/cxr-cache $HOME/projects/cxr-cache/pad_aspect"
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
PERCLASS=ops/perclass_w02.json
POOLLIST=experiments/batch_20261109_a/ensemble_members.txt

# 上一批训好的三个池外架构（在 results/batch_20261124_b/ 下，run_id 带 _c8 后缀）
NEW3="s01_swint_full_e6_grouped_hflip_s7_c8
i06_densenet121_full_e6_grouped_hflip_s7_c8
i08_resnet50_full_e6_grouped_hflip_s7_c8"

MIN_GAIN=0.002       # macro +0.002 ⇒ 展示分 +0.2
BOOT=1000

ts () { date '+%H:%M:%S'; }

echo "===== b1124c PER-CLASS SWEEP ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：环境、前置、落盘门卫 ====="
nvidia-smi -L 2>/dev/null | grep -q '^GPU' || { echo "[FAIL] 无 GPU，必须 sbatch"; exit 4; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

"$CXR_PYTHON" ops/check_cache.py "$CXR_CACHE_320" --expect-size 320 2>&1 | tee "$LOGS/check_cache.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[FAIL] 缓存校验没过"; exit 4; }

if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
MD5=$(md5sum "$SPLIT" | awk '{print $1}')
[ "$MD5" = "bb6f3d283154c2aee6cf898dd9db33cd" ] || { echo "[FAIL] split md5 不符"; exit 4; }
echo "[OK] split md5 $MD5"

for f in ops/agg_diagnose.py ops/force_swap.py "$PERCLASS" "$VALID_LABELS" "$POOLLIST"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done

# 本批依赖前面几批的修复，缺一个就跑不出正确结论。
# 2026-11-02 20:48 那次就是这里漏了一条：对方 checkout 到 f7e7160（还没有
# --class-add 的那个提交），脚本自己能过门卫，但任务 2 根本不会枚举 add、
# 任务 3 也导不出 add 的 CSV —— 白占一次队列还得出错结论。
# 所以门卫必须**把这一批用到的每个开关都查一遍**，宁可开跑前就红。
need_flag () {   # $1=文件  $2=必须出现的字符串  $3=说明
  grep -qF -- "$2" "$1" || { echo "[FAIL] $1 里找不到「$3」，是旧版，先 git pull 到最新"; exit 4; }
  echo "  [OK] $1 含「$3」"
}
need_flag ops/force_swap.py    '--class-replace'      '--class-replace'
need_flag ops/force_swap.py    '--class-add'          '--class-add'
need_flag ops/force_swap.py    '体积读不到'            '体积门卫硬失败'
need_flag ops/agg_diagnose.py  'per_class_sweep'      '--per-class-sweep'
need_flag ops/agg_diagnose.py  '"kind": "add"'        'sweep 枚举 add 方案'
need_flag scripts/collect_member_probs.py '{run_id}/best.pth' 'find_ckpt 认 <root>/<run_id> 布局'
# 这条查的是**本脚本自己**：`flag_of` 里那句 `--class-add c` 只有按 kind 分派的
# 新版才有，旧版（f7e7160）整份都不含它 —— 拿它当版本戳，别用会被自己满足的串。
need_flag "$0"                 '--class-add c'        '本脚本按 kind 分派 --class-add'
echo "[OK] 依赖的修复全在（7 条）"

BASE_CSV=""
for c in "11.01作业/提交_20261101/submission.csv" \
         "11.01作业/提交_20261101/cand_control_backup.csv" \
         "results/gpt_20261101_q/deploy_v1/q_control_backup/submission.csv"; do
  [ -s "$c" ] && { BASE_CSV=$c; break; }
done
[ -n "$BASE_CSV" ] || { echo "[FAIL] 找不到底座 CSV（线上 77.72 那份）"; exit 4; }
B_SHA=$(sha256sum "$BASE_CSV" | awk '{print $1}')
# ⚠️ 认 sha 必须**先去 CR 再算**：仓库里 .gitattributes 是 `* text=auto eol=lf`，
#    所以同一个文件在 Windows 检出是 CRLF、在 Linux 检出是 LF：
#        Windows 原始 sha256 = fb74c4f086137cd4…（= 线上提交那份）
#        Linux   原始 sha256 = c0925ae9c70e9025…
#    去 CR 之后两者都是 c0925ae9c70e9025… —— 拿它当判据才跨平台稳定。
#    2026-10-28 和 2026-11-02 两次都是被这条坑掉的，别再写原始 sha。
B_SHA_NORM=$("$CXR_PYTHON" -c "
import hashlib, sys
b = open(sys.argv[1], 'rb').read().replace(b'\r\n', b'\n')
print(hashlib.sha256(b).hexdigest())
" "$BASE_CSV")
echo "[OK] 底座 $BASE_CSV"
echo "     原始 sha256 $B_SHA"
echo "     去CR sha256 $B_SHA_NORM"
case "$B_SHA_NORM" in
  c0925ae9c70e9025*) echo "     [OK] 去CR 前缀 c0925ae9 与线上 77.72 一致（= Windows 侧 fb74c4f0）" ;;
  *) echo "[FAIL] 去CR sha 不是 c0925ae9…，取错文件了，停下"; exit 4 ;;
esac

grep -v pad320 "$POOLLIST" | grep -v '^$' > "$OUT/m13.txt"
N13=$(wc -l < "$OUT/m13.txt")
[ "$N13" -eq 13 ] || { echo "[FAIL] 池清单不是 13 行（实际 $N13）"; exit 4; }
mapfile -t IDS13 < "$OUT/m13.txt"
echo "[OK] 池 $N13 成员"

# 三个新成员的 best.pth 必须真的在 —— 上一批就是在这里 0 命中，
# 而根因是我把 --results-root 传多套了一层（已修，find_ckpt 现在两种布局都认）。
mapfile -t IDS3 < <(printf '%s\n' $NEW3)
for r in "${IDS3[@]}"; do
  hit=$(ls -1 results/*/"$r"/best.pth 2>/dev/null | head -1)
  if [ -z "$hit" ]; then echo "[FAIL] 找不到 $r/best.pth"; exit 4; fi
  echo "  [OK] $r  $(du -h "$hit" | cut -f1)"
done

echo "[OK] 逐类表 c8 一列："
"$CXR_PYTHON" -c "
import json
d=json.load(open('$PERCLASS',encoding='utf-8'))
pc=d.get('per_class_members') or d['perclass']['per_class_members']
print('     c8 =',[m.split('_')[0] for m in pc['c8']])
print('     并集', len({m for v in pc.values() for m in v}),'成员')
"

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：16 成员概率（13 池 + 3 新架构）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" scripts/collect_member_probs.py \
  --run-ids "${IDS13[@]}" "${IDS3[@]}" --split valid \
  --data-dir "$CXR_DATA" --cache-root $CACHE_ROOTS \
  --batch-size 64 --workers 4 --save-image-level \
  --out "$PROBS/valid16_img.npz" 2>&1 | tee "$LOGS/collect_valid16.log"
RC_V=${PIPESTATUS[0]}
echo "  valid rc=$RC_V $(ts)"
[ "$RC_V" -eq 0 ] || { echo "[FAIL] valid 概率没采全，后面的 sweep 全废"; exit 4; }

"$CXR_PYTHON" scripts/collect_member_probs.py \
  --run-ids "${IDS13[@]}" "${IDS3[@]}" --split test \
  --data-dir "$CXR_DATA" --cache-root $CACHE_ROOTS \
  --batch-size 64 --workers 4 \
  --out "$PROBS/test16.npz" 2>&1 | tee "$LOGS/collect_test16.log"
RC_T=${PIPESTATUS[0]}
echo "  test  rc=$RC_T $(ts)"
[ "$RC_T" -eq 0 ] || { echo "[FAIL] test 概率没采全，出不了 CSV"; exit 4; }

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：逐类换成员实测（每类全枚举 + 1000 轮配对 bootstrap）====="
echo "  → 判据：Δ ≥ +$MIN_GAIN 且 95% 区间下界 > 0 才算可采纳"
"$CXR_PYTHON" ops/agg_diagnose.py \
  --npz "$PROBS/valid16_img.npz" --labels-csv "$VALID_LABELS" \
  --per-class-json "$PERCLASS" \
  --per-class-sweep --sweep-bootstrap "$BOOT" --sweep-min-gain "$MIN_GAIN" --sweep-topk 5 \
  --out "$OUT/sweep16.json" 2>&1 | tee "$LOGS/sweep16.log"
echo "  sweep rc=${PIPESTATUS[0]} $(ts)"
[ -s "$OUT/sweep16.json" ] || { echo "[FAIL] sweep 没写报告"; exit 4; }

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：把可采纳的改动导成 --class-replace 参数 ====="
PICK=$OUT/pick_sweep.txt
: > "$PICK"
"$CXR_PYTHON" - "$OUT/sweep16.json" "$PICK" "$MIN_GAIN" <<'PY' 2>&1 | tee "$LOGS/pick_sweep.log"
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))["per_class_sweep"]
out = sys.argv[2]; need = float(sys.argv[3])
n = 0
print(f"{'类':>4}{'阳性':>6}{'改动':>22}{'Δ':>10}{'95% 下界':>11}{'采纳':>6}")
print("-" * 62)
for r in d["rows"]:
    if r.get("skipped") or not r.get("variants"):
        continue
    v = r["variants"][0]
    lo = v.get("ci95", (float("nan"), float("nan")))[0]
    ok = v["delta"] >= need and lo == lo and lo > 0
    act = ("+ " + v["new"].split("_")[0]) if v["kind"] == "add" \
        else f"{v['old'].split('_')[0]}→{v['new'].split('_')[0]}"
    print(f"c{r['class']:<3}{r['positives']:>6}{act:>22}"
          f"{v['delta']:>+10.4f}{(lo if lo == lo else float('nan')):>11.4f}"
          f"{('换' if v['kind'] != 'add' else '加') if ok else '不动':>6}")
    if ok:
        n += 1
        old = v["old"] or "-"
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"{r['class']}\t{v['kind']}\t{old}\t{v['new']}"
                    f"\t{v['delta']:.6f}\t{lo:.6f}\n")
print("")
print(f"→ 可采纳 {n} 个类" + ("（0 个是正常结果，说明现方案在这 10 个类上已经到位）" if n == 0 else ""))
PY

NCSV=0
CANDS=$OUT/candidates.txt
: > "$CANDS"

emit () {   # $1=输出名  $2..=force_swap 的逐类参数
  local name=$1; shift
  echo "  --- $name"
  "$CXR_PYTHON" ops/force_swap.py \
    --base-csv "$BASE_CSV" --per-class-json "$PERCLASS" \
    --npz "$PROBS/test16.npz" \
    "$@" \
    --out "$PROBS/$name.csv" --budget-mb 500 2>&1 | tee "$LOGS/swap_$name.log"
  local rc=${PIPESTATUS[0]}
  return "$rc"
}

# pick_sweep.txt 每行 6 列：类号 \t kind(replace|add) \t 旧(或 -) \t 新 \t Δ \t CI下界
flag_of () {   # $1=kind $2=类号 $3=旧 $4=新  → 打出 force_swap 的对应参数
  if [ "$1" = "add" ]; then echo "--class-add c$2=$4"; else echo "--class-replace c$2=$3=$4"; fi
}
name_of () {   # 给候选起个能自解释的名字
  if [ "$1" = "add" ]; then echo "cand_cls_c$2_add_$(echo "$4" | cut -d_ -f1)"
  else echo "cand_cls_c$2_$(echo "$3" | cut -d_ -f1)to$(echo "$4" | cut -d_ -f1)"; fi
}

if [ -s "$PICK" ]; then
  # ① 每类单独一份：改动面最小，最容易判因
  while IFS=$'\t' read -r C K O N D L; do
    [ -n "${C:-}" ] || continue
    NAME=$(name_of "$K" "$C" "$O" "$N")
    if emit "$NAME" $(flag_of "$K" "$C" "$O" "$N"); then
      echo "${NAME}	$PROBS/${NAME}.csv	Δ=$D	CI下界=$L	kind=$K	c${C}" >> "$CANDS"
      NCSV=$((NCSV+1))
    else
      echo "  [WARN] c${C} 没出 CSV（体积超 500 或概率缺失，看上面 FAIL）"
    fi
  done < "$PICK"

  # ② 全部采纳合成一份（改动面更大，只在体积也过得去时才出）
  ARGS=""
  DESC=""
  while IFS=$'\t' read -r C K O N D L; do
    [ -n "${C:-}" ] || continue
    ARGS="$ARGS $(flag_of "$K" "$C" "$O" "$N")"
    DESC="$DESC c${C}:$K($(echo "$N" | cut -d_ -f1))"
  done < "$PICK"
  if emit "cand_cls_all" $ARGS; then
    echo "cls_all	$PROBS/cand_cls_all.csv	全部采纳	$DESC" >> "$CANDS"
    NCSV=$((NCSV+1))
  else
    echo "  [WARN] 合并那份没出（多半是体积超 500）—— 单类那几份仍然有效"
  fi
else
  echo "  没有可采纳的类，本批不出 CSV（不硬造）"
fi

echo ""
echo "候选数 $NCSV"

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：汇总 ====="
{
  echo "# batch_20261124_c — 逐类换成员实测"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 底座（线上 77.72）"
  echo "  $BASE_CSV  sha256 $B_SHA"
  echo ""
  echo "## 逐类 sweep（原文）"
  sed -n '/逐类换成员实测/,$p' "$LOGS/sweep16.log" 2>/dev/null
  echo ""
  echo "## 可采纳"
  cat "$LOGS/pick_sweep.log" 2>/dev/null || echo "(未跑)"
  echo ""
  echo "## 候选"
  cat "$CANDS" 2>/dev/null || echo "(无)"
} > "$OUT/REPORT_batch20261124c.md"

echo ""
echo "--- 候选清单 ---"
cat "$CANDS" 2>/dev/null || true

echo ""
echo "--- CSV 校验 ---"
for f in "$PROBS"/cand_cls_*.csv; do
  [ -s "$f" ] || continue
  "$CXR_PYTHON" - "$f" <<'PY'
import csv, hashlib, sys
from pathlib import Path
p = Path(sys.argv[1]); raw = p.read_bytes()
rows = list(csv.reader(p.open(encoding="utf-8")))
per, study = {}, []
for r in rows[1:]:
    sid = r[1]
    if sid not in per: study.append(sid); per[sid] = 0
    per[sid] += 1
assert rows[0] == ["Subject_id","Study_id","Predict_class","Probability"], rows[0]
assert len(rows) == 14141 and len(study) == 1414
assert all(v == 10 for v in per.values())
vals = [float(r[3]) for r in rows[1:]]
assert all(0.0 <= x <= 1.0 for x in vals)
print(f"  {p.name:<26} {len(raw)} B  CR={raw.count(bytes([13]))}  "
      f"sha={hashlib.sha256(raw).hexdigest()[:16]}  OK")
PY
done

echo ""
echo "===== 回传清单（就这些，不要打包、不要写报告）====="
echo "  $LOGS/sweep16.log          ← 逐类 sweep 表（本批最重要）"
echo "  $OUT/sweep16.json"
echo "  $LOGS/pick_sweep.log       ← 每类裁决（换 / 不动）"
echo "  $LOGS/swap_*.log           ← 每个候选的体积与逐行差异"
echo "  $CANDS + $PROBS/cand_cls_*.csv"
echo "  失败才贴报错最后 30 行"
sha256sum "$PROBS"/*.csv 2>/dev/null | tee "$OUT/SHA256SUMS.txt" || true
echo "===== b1124c DONE $(date '+%F %T') ====="
