#!/bin/bash
# batch_20261124_f —— 聚合轴的**结算批**：先证明上一批的测量无效，再用 OOF 重测一次
#
# ============================ 上一批（1124_e）出了什么 ============================
#
# 三档全负，0 份 CSV（按写死的 Δ>0 才出件，这是设计行为，不是跑失败）：
#     基线 0.821233    A 0.810847 (−0.010385)    B 0.774253 (−0.046980)
#     A+B 0.798306 (−0.022926)
#
# 但**「注意力不成立」这个结论不成立** —— 是实验本身无效，我的设计错了：
#   7 个部署成员**就是在 train split 上训出来的**（valid_official: true，
#   train_images = 30,344）。所以它们在 train 上的预测是 **in-sample** 的，
#   在 valid 上才是诚实的。我拿 in-sample 预测去训聚合器，学到的是
#   「哪个成员在训练集上最像标准答案」，那不是泛化能力。
#
# 一个旁证（来自 1124_e 的逐类 Δ）：掉得最狠的三类恰好是含 k01/k04 的
#     c3 (g04,k01,k04) −0.0265   c4 (k04,t02,w02) −0.0214   c5 (g04,k01,m02,w02) −0.0163
#   而 k01 在整个池里单模 valid AUC 最低（0.791569）—— 被 in-sample 拟合挑中了。
#   唯一含 k01/k04 之外的两成员类 c9 (g04,w02) 是 +0.0006，正的那一个。
#   （这条只是相关，不是证明；证明要靠下面的诊断 1。）
#
# ============================ 这一批做三件事 ============================
#
#   诊断 1  prob-stats：直接比 train / valid 各成员图级概率的分布。
#           若 train 的 frac(>0.99) 明显更高，in-sample 污染当场坐实。
#
#   诊断 2  agg-forms：**零参数**的 study 内聚合（mean / max / top2 /
#           blend0.25 / blend0.50 / blend0.75），逐类选、按患者分折 OOF。
#           没有参数 ⇒ 不可能被 in-sample 污染 ⇒ 这是唯一能干净取到
#           「图级 0.826171 vs study-mean 0.821238 = +0.004938」那个空隙的办法。
#
#   诊断 3  oof-folds：把 A / B 改成**按患者分折的折外**重测（在 valid 内部折外，
#           完全不碰 train 的 in-sample 预测）。这才是 A / B 的真实成绩。
#
# 三件都不训练骨干、只重算聚合 ⇒ 复用 1124_e 已采好的三段 npz，**不重新采集**。
# 时间：读 npz + 三件诊断 ≈ 10~15 分钟。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=0:40:00 \
#     --wrap="bash experiments/batch_20261124_f/run_agg_diag.sh"
#   ⚠️ --mem 必须 16G（qos_stu_default 上限）。

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_f
LOGS=$OUT/logs
mkdir -p "$LOGS"

PREV=results/batch_20261124_e
CACHE_ROOTS="$HOME/projects/cxr-cache $HOME/projects/cxr-cache/pad_aspect"
TRAIN_LABELS=$CXR_DATA/cxr_first/train.csv
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
PERCLASS=ops/perclass_w02.json
BASE_AUC=0.821238
OOF_FOLDS=5

ts () { date '+%H:%M:%S'; }

echo "===== b1124f AGG DIAGNOSIS / OOF RECHECK ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：环境与前置 ====="
nvidia-smi -L 2>/dev/null | grep -q '^GPU' || { echo "[FAIL] 无 GPU，必须 sbatch"; exit 4; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
MD5=$(md5sum "$SPLIT" | awk '{print $1}')
[ "$MD5" = "bb6f3d283154c2aee6cf898dd9db33cd" ] || { echo "[FAIL] split md5 不符"; exit 4; }
echo "[OK] split md5 $MD5"

for f in ops/attn_agg.py "$PERCLASS" "$TRAIN_LABELS" "$VALID_LABELS"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done

need_flag () {
  grep -qF -- "$2" "$1" || { echo "[FAIL] $1 里找不到「$3」，是旧版，先 git pull"; exit 4; }
  echo "  [OK] $1 含「$3」"
}
# 这一批的三个诊断开关必须都在，否则白跑
need_flag ops/attn_agg.py 'def prob_stats'        'prob_stats（诊断 1）'
need_flag ops/attn_agg.py 'def agg_forms_oof'     'agg_forms_oof（诊断 2）'
need_flag ops/attn_agg.py 'def patient_folds'     'patient_folds（按患者分折）'
need_flag ops/attn_agg.py '--oof-folds'           '--oof-folds（诊断 3）'
echo "[OK] 依赖全在（4 条）"

BASE_CSV=""
for c in "11.01作业/提交_20261101/submission.csv" \
         "11.01作业/提交_20261101/cand_control_backup.csv" \
         "results/gpt_20261101_q/deploy_v1/q_control_backup/submission.csv"; do
  [ -s "$c" ] && { BASE_CSV=$c; break; }
done
[ -n "$BASE_CSV" ] || { echo "[FAIL] 找不到底座 CSV（线上 77.72 那份）"; exit 4; }
B_SHA=$("$CXR_PYTHON" -c "
import hashlib, sys
b = open(sys.argv[1], 'rb').read()
print(hashlib.sha256(b).hexdigest(), hashlib.sha256(b.replace(b'\r\n', b'\n')).hexdigest())
" "$BASE_CSV")
B_RAW=${B_SHA%% *}; B_NORM=${B_SHA##* }
echo "[OK] 底座 $BASE_CSV  原始 $B_RAW  去CR $B_NORM"
case "$B_NORM" in
  c0925ae9c70e9025*) echo "     [OK] 去CR 前缀 c0925ae9 与线上 77.72 一致" ;;
  *) echo "[FAIL] 去CR sha 不是 c0925ae9…，取错文件了"; exit 4 ;;
esac

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：复用 1124_e 的三段图级概率（不重采）====="
# 诊断只需要概率，采一次能用很多批；重采一遍要 45 分钟，没有意义。
TRAIN_NPZ=$PREV/_probs/train7_img.npz
VALID_NPZ=$PREV/_probs/valid7_img.npz
TEST_NPZ=$PREV/_probs/test7_img.npz
# 1124_e 若被清理过，退回本地备份路径
[ -s "$TRAIN_NPZ" ] || TRAIN_NPZ=$OUT/_probs/train7_img.npz
[ -s "$VALID_NPZ" ] || VALID_NPZ=$OUT/_probs/valid7_img.npz
[ -s "$TEST_NPZ" ]  || TEST_NPZ=$OUT/_probs/test7_img.npz

MISS=""
for f in "$TRAIN_NPZ" "$VALID_NPZ"; do
  [ -s "$f" ] && echo "  [OK] $f ($(du -h "$f" | cut -f1))" || MISS="$MISS $f"
done
if [ -s "$TEST_NPZ" ]; then echo "  [OK] $TEST_NPZ ($(du -h "$TEST_NPZ" | cut -f1))"
else echo "  [注] 没有 test npz，本批不出件（诊断不需要它）"; fi

if [ -n "$MISS" ]; then
  echo "  [INFO] 1124_e 的概率不在了，重采三段（这一步约 45 分钟）"
  mkdir -p "$OUT/_probs"
  mapfile -t IDS7 < <("$CXR_PYTHON" -c "
import json
d=json.load(open('$PERCLASS',encoding='utf-8'))
pc=d.get('per_class_members') or d['perclass']['per_class_members']
seen=[]
for v in pc.values():
    for m in v:
        if m not in seen: seen.append(m)
print('\n'.join(seen))
")
  echo "  7 成员：${IDS7[*]}"
  for split in train valid test; do
    "$CXR_PYTHON" scripts/collect_member_probs.py \
      --run-ids "${IDS7[@]}" --split "$split" \
      --data-dir "$CXR_DATA" --cache-root $CACHE_ROOTS \
      --batch-size 64 --workers 4 --save-image-level \
      --out "$OUT/_probs/${split}7_img.npz" 2>&1 | tee "$LOGS/collect_$split.log"
    echo "  $split rc=${PIPESTATUS[0]} $(ts)"
  done
  TRAIN_NPZ=$OUT/_probs/train7_img.npz
  VALID_NPZ=$OUT/_probs/valid7_img.npz
  TEST_NPZ=$OUT/_probs/test7_img.npz
fi
[ -s "$TRAIN_NPZ" ] && [ -s "$VALID_NPZ" ] || { echo "[FAIL] 概率还是缺，停"; exit 4; }

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：三个诊断一起跑（prob-stats / agg-forms / oof-folds）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/attn_agg.py \
  --train-npz "$TRAIN_NPZ" \
  --valid-npz "$VALID_NPZ" \
  --test-npz  "$TEST_NPZ" \
  --train-labels "$TRAIN_LABELS" --valid-labels "$VALID_LABELS" \
  --test-subject-csv "$BASE_CSV" \
  --per-class-json "$PERCLASS" --base-csv "$BASE_CSV" \
  --out-dir "$OUT" --expect-baseline "$BASE_AUC" \
  --prob-stats --agg-forms --oof-folds "$OOF_FOLDS" \
  --min-gain 0.0 --emit none \
  2>&1 | tee "$LOGS/attn_diag.log"
RC=${PIPESTATUS[0]}
echo "  attn_agg rc=$RC 结束 $(ts)"
if [ "$RC" -ne 0 ]; then
  echo "[FAIL] attn_agg 非零退出，把上面日志整段回传，不要手工绕"
  exit 4
fi

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：把结论摘成一张表 ====="
"$CXR_PYTHON" - "$OUT/attn_agg_report.json" "$BASE_AUC" <<'PY' 2>&1 | tee "$LOGS/summary.log"
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
base = r["baseline_valid"]
print(f"基线（现管线 study-mean）        {base:.6f}   （期望 {float(sys.argv[2]):.6f}）")
print("")
print(f"{'档':<28}{'valid macro':>12}{'Δ':>12}")
print("-" * 52)
for k, name in (("A_valid", "A train→valid"), ("B_valid", "B train→valid"),
                ("AB_valid", "A+B train→valid")):
    print(f"{name:<28}{r[k]:>12.6f}{r[k]-base:>+12.6f}")
o = r.get("oof") or {}
if o:
    print("")
    print(f"{'档（按患者分折 OOF）':<28}{'valid macro':>12}{'Δ':>12}")
    print("-" * 52)
    print(f"{'A OOF':<28}{o['A_oof']:>12.6f}{o['A_oof_delta']:>+12.6f}")
    print(f"{'B OOF':<28}{o['B_oof']:>12.6f}{o['B_oof_delta']:>+12.6f}")
af = r.get("agg_forms") or {}
if af:
    print("")
    print(f"零参数聚合：OOF 全 mean {af['oof_baseline_allmean']:.6f}"
          f"　逐类最优 {af['oof_per_class_best']:.6f}"
          f"　增益 {af['oof_gain']:+.6f}（{af['folds']} 折）")
    print(f"  {'类':>4}{'选中的方案':>12}{'OOF':>10}{'OOF(mean)':>11}")
    for row in af["rows"]:
        print(f"  c{row['class']:<3}{row['best']:>12}{row['best_oof']:>10.4f}"
              f"{row['oof_mean']:>11.4f}")
print("")
print("学到的 α（逐类）：", r["alpha"])
PY

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：汇总 ====="
{
  echo "# batch_20261124_f — 聚合轴结算（in-sample 诊断 + 零参数聚合 + OOF 重测）"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 底座"
  echo "  $BASE_CSV  去CR sha $B_NORM"
  echo ""
  echo "## 摘要"
  cat "$LOGS/summary.log" 2>/dev/null
  echo ""
  echo "## 全文"
  cat "$LOGS/attn_diag.log" 2>/dev/null
} > "$OUT/REPORT_batch20261124f.md"

echo ""
echo "===== 回传清单（就这些，不要打包、不要写报告、不要贴整段日志）====="
echo "  $LOGS/attn_diag.log        ← 本批最重要（诊断 1/2/3 全文）"
echo "  $LOGS/summary.log          ← 一张表"
echo "  $OUT/attn_agg_report.json"
echo "  失败才贴报错最后 30 行 + 是哪一步"
echo "注：本批 --emit none，**故意不出 CSV**。确认 OOF 增益为正、且三份诊断互相印证后，"
echo "    再单独出一批带 CSV 的；一张 OOF 表就出件等于又拿一次抽签当证据。"
echo "===== b1124f DONE $(date '+%F %T') ====="
