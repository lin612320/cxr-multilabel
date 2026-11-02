#!/bin/bash
# batch_20261124_e —— 用注意力的原理做两级聚合（study 内 + subject 内）
#
# ============================ 这一批和前面六批不是一个性质 ============================
#
# 前面六批都在做同一件事：**在现有 7 个成员里重新排列组合**。
#   1101a 逐类聚合      → OOF −0.000256
#   1102a 等价重训替换   → Δ −0.000000
#   1124b 成员级换成员   → 净亏（一次动了 4 个类）
#   1124c 逐类换/加成员  → 10 个类 95% CI 全部跨 0
#   1124a seed 双胞胎    → Δ −0.013116 / −0.008310，判死
# 组合空间已经榨干。这一批换的是**聚合函数本身**。
#
# 而 `attention` 在整个仓库里零命中 —— 我们训过 swin/vit 当**骨干**，却从没用
# 注意力做过**聚合**，而聚合恰好是唯一量级对得上的空隙：
#     图级融合 0.826171  vs  study-mean 0.821238  =  +0.004938
#
# 两级，对应两个真实结构：
#   A. study 内：1 个 study 有 1~5 张图，现在只会 mean/max。
#      换成逐类门控注意力池化（ABMIL）：让模型自己决定「这一类该看哪张图」。
#      弥漫性病变要几张都高、局灶性病变只要一张拍到 —— mean/max 表达不了这个。
#   B. subject 内：线上 test 是 1,414 study / 136 患者 = **10.40 study/患者**，
#      官方 valid 只有 3.77。同患者多个 study 互为证据（组内概率 std 0.1293
#      vs 全局 0.2368）。我们只有手工等权平滑（α=0.80，valid Δ=+0.000822 已实测成立），
#      现在把等权换成学出来的注意力权重。
#
# 为什么这一批值得赌（而前六批不值得）
#   α 网格是**光滑单峰、峰在 0.80**（α=0 时 −0.045），不是噪声该有的形状 ——
#   患者级信息真实存在，第一次有了直接证据。等权 α 是「学习式聚合」的最简退化形式。
#
# 不碰骨干、不加预训练权重 ⇒ 第 1 条规则与 500MB 都不受影响；新增参数几百个（几十 KB）。
#
# ============================ 三条纪律 ============================
# 1. 训练只在 **train split**；官方 valid 只用来**评估**（规则第 3 条）。
# 2. 训练前断言 **train 与 valid 患者不重叠**，重叠就 exit 4。
# 3. 成员只用**部署里那 7 个**（perclass_w02.json 的并集）—— 交上去的 CSV
#    必须与交付包实际加载的成员一致，否则分数和报告对不上。
#
# 时间：train 图级概率采集 ~40min + valid/test ~10min + 训练 ~6min + 出件 ~4min
#       ≈ 60 分钟。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=2:30:00 \
#     --wrap="bash experiments/batch_20261124_e/run_attn_agg.sh"
#   ⚠️ --mem 必须 16G（qos_stu_default 上限）。

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_e
LOGS=$OUT/logs
PROBS=$OUT/_probs
mkdir -p "$LOGS" "$PROBS"

CACHE_ROOTS="$HOME/projects/cxr-cache $HOME/projects/cxr-cache/pad_aspect"
TRAIN_LABELS=$CXR_DATA/cxr_first/train.csv
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
PERCLASS=ops/perclass_w02.json

BASE_AUC=0.821238      # 现方案 study-mean macro（与 0.8212526 差 2e-5，图级 float32 往返）
MIN_GAIN=0.0           # valid 上 Δ > 0 才出件（注意力是新东西，先看正负，不设虚高门槛）

ts () { date '+%H:%M:%S'; }

echo "===== b1124e ATTENTION AGGREGATION ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：环境与前置门卫 ====="
nvidia-smi -L 2>/dev/null | grep -q '^GPU' || { echo "[FAIL] 无 GPU，必须 sbatch"; exit 4; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

"$CXR_PYTHON" ops/check_cache.py "$CXR_CACHE_320" --expect-size 320 2>&1 | tee "$LOGS/check_cache.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[FAIL] 缓存校验没过"; exit 4; }

if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
MD5=$(md5sum "$SPLIT" | awk '{print $1}')
[ "$MD5" = "bb6f3d283154c2aee6cf898dd9db33cd" ] || { echo "[FAIL] split md5 不符"; exit 4; }
echo "[OK] split md5 $MD5"

for f in ops/attn_agg.py ops/force_swap.py "$PERCLASS" "$TRAIN_LABELS" "$VALID_LABELS"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done

# 依赖门卫：把这一批用到的每个机制都查一遍，缺一条就 exit 4 并点名（1124_c 的教训）
need_flag () {
  grep -qF -- "$2" "$1" || { echo "[FAIL] $1 里找不到「$3」，是旧版，先 git pull"; exit 4; }
  echo "  [OK] $1 含「$3」"
}
need_flag ops/attn_agg.py 'class AttnPool'      'study 内注意力池化'
need_flag ops/attn_agg.py 'class SubjRefine'    'subject 内注意力'
need_flag ops/attn_agg.py 'assert_disjoint'     '患者不重叠断言'
need_flag ops/attn_agg.py 'write_submission_like_base' '按底座写法写 CSV'
need_flag "$0"           'attn_agg.py'          '本脚本调用 attn_agg'
echo "[OK] 依赖全在（5 条）"

BASE_CSV=""
for c in "11.01作业/提交_20261101/submission.csv" \
         "11.01作业/提交_20261101/cand_control_backup.csv" \
         "results/gpt_20261101_q/deploy_v1/q_control_backup/submission.csv"; do
  [ -s "$c" ] && { BASE_CSV=$c; break; }
done
[ -n "$BASE_CSV" ] || { echo "[FAIL] 找不到底座 CSV（线上 77.72 那份）"; exit 4; }
# 认 sha 必须**先去 CR 再算**：.gitattributes 是 eol=lf，同一份文件 Windows 检出 CRLF
# （原始 fb74c4f0…）、Linux 检出 LF（原始 c0925ae9…），去 CR 后两边都是 c0925ae9…
B_SHA=$("$CXR_PYTHON" -c "
import hashlib, sys
b = open(sys.argv[1], 'rb').read()
print(hashlib.sha256(b).hexdigest(), hashlib.sha256(b.replace(b'\r\n', b'\n')).hexdigest())
" "$BASE_CSV")
B_RAW=${B_SHA%% *}; B_NORM=${B_SHA##* }
echo "[OK] 底座 $BASE_CSV"
echo "     原始 sha $B_RAW"
echo "     去CR sha $B_NORM"
case "$B_NORM" in
  c0925ae9c70e9025*) echo "     [OK] 去CR 前缀 c0925ae9 与线上 77.72 一致" ;;
  *) echo "[FAIL] 去CR sha 不是 c0925ae9…，取错文件了"; exit 4 ;;
esac

"$CXR_PYTHON" - "$PERCLASS" <<'PY' || exit 4
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
pc = d.get("per_class_members") or d["perclass"]["per_class_members"]
mem = sorted({m for v in pc.values() for m in v})
print(f"[OK] 逐类表 {len(pc)} 类 / 并集 {len(mem)} 成员：{[m.split('_')[0] for m in mem]}")
assert len(mem) == 7, f"并集应为 7，实际 {len(mem)}"
PY

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：采 train split 图级概率（部署 7 成员）====="
# 这是三条方案的唯一数据前提：现在手上只有 valid/test 的图级概率，train 没有。
# 18,513 study / 30,344 图 × 7 成员，预计 35~45 分钟。
mapfile -t IDS7 < <("$CXR_PYTHON" -c "
import json,sys
d=json.load(open('$PERCLASS',encoding='utf-8'))
pc=d.get('per_class_members') or d['perclass']['per_class_members']
seen=[]
for v in pc.values():
    for m in v:
        if m not in seen: seen.append(m)
print('\n'.join(seen))
")
echo "  7 成员：${IDS7[*]}"
echo "  开始 $(ts)"
"$CXR_PYTHON" scripts/collect_member_probs.py \
  --run-ids "${IDS7[@]}" --split train \
  --data-dir "$CXR_DATA" --cache-root $CACHE_ROOTS \
  --batch-size 64 --workers 4 --save-image-level \
  --out "$PROBS/train7_img.npz" 2>&1 | tee "$LOGS/collect_train.log"
RC_T=${PIPESTATUS[0]}
echo "  train rc=$RC_T $(ts)"
[ "$RC_T" -eq 0 ] || { echo "[FAIL] train 概率没采全，后面全废"; exit 4; }

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：valid / test 图级概率（同一批 7 成员）====="
for split in valid test; do
  "$CXR_PYTHON" scripts/collect_member_probs.py \
    --run-ids "${IDS7[@]}" --split "$split" \
    --data-dir "$CXR_DATA" --cache-root $CACHE_ROOTS \
    --batch-size 64 --workers 4 --save-image-level \
    --out "$PROBS/${split}7_img.npz" 2>&1 | tee "$LOGS/collect_$split.log"
  echo "  $split rc=${PIPESTATUS[0]} $(ts)"
done
[ -s "$PROBS/valid7_img.npz" ] && [ -s "$PROBS/test7_img.npz" ] \
  || { echo "[FAIL] valid/test 图级概率缺"; exit 4; }

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：训练 + 评估 + 出件 ====="
"$CXR_PYTHON" ops/attn_agg.py \
  --train-npz "$PROBS/train7_img.npz" \
  --valid-npz "$PROBS/valid7_img.npz" \
  --test-npz  "$PROBS/test7_img.npz" \
  --train-labels "$TRAIN_LABELS" --valid-labels "$VALID_LABELS" \
  --test-subject-csv "$BASE_CSV" \
  --per-class-json "$PERCLASS" --base-csv "$BASE_CSV" \
  --out-dir "$OUT" --expect-baseline "$BASE_AUC" --min-gain "$MIN_GAIN" --emit auto \
  2>&1 | tee "$LOGS/attn_agg.log"
RC_A=${PIPESTATUS[0]}
echo "  attn_agg rc=$RC_A $(ts)"
if [ "$RC_A" -ne 0 ]; then
  echo "[FAIL] attn_agg 非零退出，把上面日志整段回传，不要手工绕"
  exit 4
fi

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：候选校验（有几份校几份）====="
CANDS="$OUT/candidates.txt"
: > "$CANDS"
for f in "$OUT"/attn_*.csv; do
  [ -s "$f" ] || continue
  "$CXR_PYTHON" - "$f" "$BASE_CSV" <<'PY'
import csv, hashlib, sys
from pathlib import Path
p, base = Path(sys.argv[1]), Path(sys.argv[2])
raw = p.read_bytes()
braw = base.read_bytes()
eol_ok = raw.count(bytes([13])) == braw.count(bytes([13]))
rows = list(csv.reader(p.open(encoding="utf-8")))
per, study = {}, []
for r in rows[1:]:
    sid = r[1]
    if sid not in per: study.append(sid); per[sid] = 0
    per[sid] += 1
assert rows[0] == ["Subject_id","Study_id","Predict_class","Probability"], rows[0]
assert len(rows) == 14141 and len(study) == 1414, (len(rows), len(study))
assert all(v == 10 for v in per.values())
vals = [float(r[3]) for r in rows[1:]]
assert all(0.0 <= x <= 1.0 for x in vals)
brow = list(csv.reader(base.open(encoding="utf-8")))
bmap = {(r[1], int(r[2])): float(r[3]) for r in brow[1:]}
chg = sum(1 for r in rows[1:] if abs(float(r[3]) - bmap[(r[1], int(r[2]))]) > 1e-9)
mx = max(abs(float(r[3]) - bmap[(r[1], int(r[2]))]) for r in rows[1:])
print(f"  {p.name:<22} {len(raw):,} B  CR={raw.count(bytes([13]))}  "
      f"换行符与底座一致={eol_ok}  改动 {chg:,} 行  max|Δ|={mx:.4f}  "
      f"sha={hashlib.sha256(raw).hexdigest()[:16]}")
assert eol_ok, "换行符与底座不一致"
assert chg > 0, "一行都没改，等于没生效"
PY
  [ $? -eq 0 ] || { echo "  [FAIL] $f 校验没过"; exit 4; }
  echo "$(basename "$f" .csv)	$f	见 attn_agg_report.json" >> "$CANDS"
done
echo "候选数 $(wc -l < "$CANDS" 2>/dev/null || echo 0)"

# ================================================================ 任务 5
echo ""
echo "===== 任务 5：汇总 ====="
{
  echo "# batch_20261124_e — 注意力聚合（study 内 + subject 内）"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 底座（线上 77.72）"
  echo "  $BASE_CSV  去CR sha $B_NORM"
  echo ""
  echo "## attn_agg 全文"
  cat "$LOGS/attn_agg.log" 2>/dev/null
  echo ""
  echo "## 候选"
  cat "$CANDS" 2>/dev/null || echo "(无)"
} > "$OUT/REPORT_batch20261124e.md"

echo ""
echo "--- 候选清单 ---"
cat "$CANDS" 2>/dev/null || true

echo ""
echo "===== 回传清单（就这些，不要打包、不要写报告、不要贴整段日志）====="
echo "  $LOGS/attn_agg.log        ← 本批最重要（基线锚点 / A / B / A+B 四组数 + 学到的 α）"
echo "  $OUT/attn_agg_report.json"
echo "  $LOGS/collect_train.log 的最后 20 行（7 成员是否都采到）"
echo "  $OUT/candidates.txt + attn_*.csv（有几份回几份，0 份就说 0 份）"
echo "  失败才贴报错最后 30 行 + 是哪一步"
sha256sum "$OUT"/*.csv 2>/dev/null | tee "$OUT/SHA256SUMS.txt" || true
echo "===== b1124e DONE $(date '+%F %T') ====="
