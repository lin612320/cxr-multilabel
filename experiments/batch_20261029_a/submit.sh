#!/bin/bash
# submit.sh — 一次提交两个作业：
#   作业 1（LDAM 训练）  : batch_20261028_a 的 4 个 run，约 40 分钟
#   作业 2（纯推理）     : batch_20261029_a 的 mean 聚合提交 + TTA 验证，约 30 分钟
#
#   cd <仓库根>
#   bash experiments/batch_20261029_a/submit.sh
#
# Slurm 每用户只能同时占 1 张卡，所以两个作业会自动串行，合计约 70 分钟。
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"
LDAM_DIR="$REPO/experiments/batch_20261028_a"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

mkdir -p "$HERE/logs" "$HERE/out" "$LDAM_DIR/logs"
mkdir -p "$REPO/results/batch_20261028_a" "$REPO/results/batch_20261029_a"

echo "=============================================================="
echo " 本次提交两个作业（Slurm 会自动串行，合计约 70 分钟）"
echo ""
echo " [作业 1] LDAM/DRW 训练（4 个 run，约 40 分钟）"
echo "    L1 ConvNeXt-T + LDAM + DRW      主实验"
echo "    L2 ConvNeXt-Small + LDAM + DRW  换大容量"
echo "    L3 ConvNeXt-T + BCE + DRW       只加类权重"
echo "    L4 ConvNeXt-T + LDAM            只加 margin"
echo "    基线 old01 = 0.796802"
echo ""
echo " [作业 2] 纯推理（约 30 分钟，不训练）"
echo "    任务 1: 用 mean 聚合重出提交 CSV"
echo "    任务 2~4: 3 个 fold-0 模型上的 TTA 验证"
echo "=============================================================="

# ================= 前置检查 =================
FAIL=0

# --- 训练侧：train.py 必须支持 LDAM/DRW
if ! grep -q "class MultiLabelLoss" "$REPO/src/train.py" 2>/dev/null; then
  cat >&2 <<'EOF'

[FAIL] src/train.py 没有 MultiLabelLoss，LDAM 那批跑不了（会报 "未知 loss: ldam"）。
       先 git pull，并确认：
         grep -c "class MultiLabelLoss" src/train.py   # 必须 >= 1
         grep -c "compute_ldam_margins" src/train.py   # 必须 >= 2
         grep -c "drw_epoch" src/train.py              # 必须 >= 2
EOF
  FAIL=1
else
  echo "✅ train.py 支持 LDAM / DRW"
fi

# --- 推理侧：eval_tta.py 必须是最新版
if ! grep -q "def rotate" "$REPO/src/eval_tta.py" 2>/dev/null; then
  cat >&2 <<'EOF'

[FAIL] src/eval_tta.py 不存在或不是最新版。先 git pull，并确认：
         grep -c "def rotate" src/eval_tta.py   # 必须 >= 1
         grep -c "make_views" src/eval_tta.py   # 必须 >= 2
EOF
  FAIL=1
else
  echo "✅ eval_tta.py 存在"
fi

# --- 推理侧：make_submission 必须支持 --agg
if ! grep -q '"--agg"' "$REPO/src/make_submission.py" 2>/dev/null; then
  echo "[FAIL] make_submission.py 不支持 --agg，出不了 mean 聚合的提交" >&2
  FAIL=1
else
  echo "✅ make_submission.py 支持 --agg"
fi

# --- 缓存与切分
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在: $CXR_SPLIT" >&2; FAIL=1; }

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交任何作业" >&2; exit 2; }

# ================= 列出要用的权重 =================
echo ""
echo "推理任务要用的权重："
for c in \
  "results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth" \
  "results/batch_20261026_a/f02_convnext_s_320_e10_s42_full/best.pth" \
  "results/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth" \
  "results/batch_20261026_a/f04_resnet50_moco_320_e10_s7_full/best.pth" \
  "results/batch_20261018_a/01_convnext_t_320_e10_lr1e4/best.pth" \
  "results/batch_20261018_a/08_convnext_t_320_e10_lr1e4_seed7/best.pth" \
  "results/batch_20261025_a/b01_convnext_s_320_e10_s42/best.pth" ; do
  if [ -f "$REPO/$c" ]; then
    echo "  ✅ $(du -h "$REPO/$c" | cut -f1)  $c"
  else
    echo "  ❌ 缺失  $c（对应任务会被跳过）"
  fi
done

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"

# ================= 提交作业 1：LDAM 训练 =================
NL=$(ls "$LDAM_DIR"/configs/*.yaml 2>/dev/null | wc -l)
if [ "$NL" -eq 0 ]; then
  echo "[FAIL] $LDAM_DIR/configs 下没有 yaml" >&2; exit 2
fi

echo ""
echo "----- 提交作业 1：LDAM/DRW（$NL 个 run）-----"
export BATCH_DIR="$LDAM_DIR"
export BATCH_ID="batch_20261028_a"

sbatch \
  --job-name="cxrLDAM" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --array="0-$((NL - 1))%1" \
  --output="$LDAM_DIR/logs/%x_%A_%a.log" \
  --export=ALL \
  "$LDAM_DIR/job.sh"

# ================= 提交作业 2：纯推理 =================
echo ""
echo "----- 提交作业 2：mean 聚合 + TTA（纯推理）-----"
export BATCH_DIR="$HERE"
export BATCH_ID="batch_20261029_a"

sbatch \
  --job-name="cxrINF" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=1:00:00 \
  --output="$HERE/logs/%x_%A.log" \
  --export=ALL \
  --wrap="bash $HERE/run_all.sh"

cat <<EOF

两个作业都已提交（Slurm 串行，合计约 70 分钟）。监控：squeue -u \$USER

======================= 作业 1：LDAM 的检查 =======================
LOGDIR=$LDAM_DIR/logs

grep -h "每类 margin" \$LOGDIR/*.log
    # L1/L2/L4 应有 10 行 c1..c10，c1 最大 0.500、c10 最小 0.276
    # L3 是纯 DRW，没有这张表，正常

grep -h "类平衡权重" \$LOGDIR/*.log
    # L1/L2/L3 有，L4 没有

grep -h "未知 loss" \$LOGDIR/*.log
    # 应该无输出

跑过中段再看一次（epoch 7 前后）：
grep -h "\[DRW\]" \$LOGDIR/*.log
    # L1/L2/L3 各有一行 "epoch 7: 已切换到类平衡权重"，L4 没有

======================= 作业 2：推理的检查 =======================
LOGDIR2=$HERE/logs

grep -h "A100\|无可用 GPU" \$LOGDIR2/*.log | head
    # 必须是 A100

grep -h "任务 " \$LOGDIR2/*.log        # 应依次看到 任务 1/4 ~ 4/4

grep -h "额外视图" \$LOGDIR2/*.log     # 每个模型两行 three / five 的 ms/图

======================= 回传 =======================
cd $LDAM_DIR/../..  # 回到仓库根
for r in results/batch_20261028_a/*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/pack/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/pack/"\$n"/ 2>/dev/null
done
tar czf /tmp/batch28_results.tar.gz -C /tmp/pack .

cd $HERE/out && tar czf /tmp/batch_h_out.tar.gz .

判据：
  · LDAM 的 L1 >= 0.802（基线 0.796802）才算有效
  · TTA 的 3 个模型「3 视图 vs 无 TTA」全部为正才算有效
EOF
