#!/bin/bash
# submit.sh — 批次 I（batch_20261030_a）：LDAM 重跑 + 蒸馏 + MIL + mean 聚合
#
#   cd <仓库根>
#   bash experiments/batch_20261030_a/submit.sh
#
# 两个作业，Slurm 会自动串行（每用户限 1 张卡）：
#   作业 1 cxr30 : 6 个训练 run，约 80 分钟
#   作业 2 cxrINF: mean/max 聚合对照 + 可选的 TTA 复算，约 10 分钟
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"
INF_DIR="$REPO/experiments/batch_20261029_a"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

mkdir -p "$HERE/logs" "$INF_DIR/out"
mkdir -p "$REPO/results/$BATCH_ID"

echo "=============================================================="
echo " 提交 $BATCH_ID （6 个训练 run，约 80 分钟）"
echo ""
echo "  A 组 · 重跑上次崩溃的"
echo "    a01 ConvNeXt-T + LDAM + DRW      （上次 epoch 7 崩在 device 不匹配）"
echo "    a02 ConvNeXt-T + BCE + DRW       （上次 pending 时被取消，从没跑过）"
echo ""
echo "  B 组 · 知识蒸馏（新）"
echo "    b01 ConvNeXt-Tiny ← 4 模型集成，α=0.5 T=2"
echo "    b02 同上，α=0.7"
echo ""
echo "  C 组 · study-level MIL（新）"
echo "    c01 ConvNeXt-T + MIL（mean 聚合，16 study/batch）"
echo "    c02 ConvNeXt-Small + MIL"
echo "=============================================================="

FAIL=0

# ---- 前置 1：train.py 必须支持蒸馏与 MIL
if ! grep -q "def load_teachers" "$REPO/src/train.py" 2>/dev/null; then
  echo "[FAIL] src/train.py 没有 load_teachers，蒸馏跑不了" >&2; FAIL=1
else
  echo "✅ train.py 支持蒸馏（load_teachers / teacher_soft_targets）"
fi
if ! grep -q "class StudyBatchSampler" "$REPO/src/train.py" 2>/dev/null; then
  echo "[FAIL] src/train.py 没有 StudyBatchSampler，MIL 跑不了" >&2; FAIL=1
else
  echo "✅ train.py 支持 MIL（StudyBatchSampler / study_level_aggregate）"
fi
if ! grep -q "class MultiLabelLoss" "$REPO/src/train.py" 2>/dev/null; then
  echo "[FAIL] src/train.py 没有 MultiLabelLoss，LDAM 跑不了" >&2; FAIL=1
else
  echo "✅ train.py 支持 LDAM / DRW"
fi

# ---- 前置 2：上次的 device bug 必须已修
if ! grep -q "MultiLabelLoss(margins=margins," "$REPO/src/train.py" 2>/dev/null \
   || ! grep -A2 "MultiLabelLoss(margins=margins," "$REPO/src/train.py" | grep -q "to(device)"; then
  cat >&2 <<'EOF'

[FAIL] MultiLabelLoss 似乎仍未 .to(device)。
       上次就是这里崩的：RuntimeError: found at least two devices, cuda:0 and cpu
       确认修复已生效：
         grep -A2 "MultiLabelLoss(margins=margins," src/train.py
       应当能看到 .to(device)
EOF
  FAIL=1
else
  echo "✅ MultiLabelLoss 已 .to(device)（上次的崩溃点已修）"
fi

# ---- 前置 3：蒸馏的 teacher 权重必须都在
echo ""
echo "蒸馏要用的 4 个 teacher："
for t in \
  "results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth" \
  "results/batch_20261026_a/f02_convnext_s_320_e10_s42_full/best.pth" \
  "results/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth" \
  "results/batch_20261026_a/f04_resnet50_moco_320_e10_s7_full/best.pth" ; do
  if [ -f "$REPO/$t" ]; then
    echo "  ✅ $(du -h "$REPO/$t" | cut -f1)  $t"
  else
    echo "  ❌ 缺失  $t"
    FAIL=1
  fi
done
[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }
echo ""
echo "（4 个 teacher 合计约 495MB，显存和提交体积都不冲突 ——"
echo " 500MB 只约束提交的模型，不约束训练时加载的模型）"

# ---- 前置 4：缓存与切分
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; exit 2; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; exit 2; }
echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"

N=$(ls "$HERE"/configs/*.yaml | wc -l)

# ================= 作业 1：训练 =================
echo ""
echo "----- 提交作业 1：$N 个训练 run -----"
export BATCH_DIR="$HERE"
export BATCH_ID

sbatch \
  --job-name="cxr30" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --array="0-$((N - 1))%1" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh"

# ================= 作业 2：mean 聚合提交 =================
echo ""
echo "----- 提交作业 2：mean vs max 聚合对照（纯推理）-----"
export BATCH_DIR="$INF_DIR"
export BATCH_ID="batch_20261029_a"

sbatch \
  --job-name="cxrINF2" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=1:00:00 \
  --output="$INF_DIR/logs/%x_%A.log" \
  --export=ALL \
  --wrap="bash $INF_DIR/run_all.sh"

cat <<EOF

两个作业已提交。监控：squeue -u \$USER

============ 作业 1（训练）的检查 ============
LOGDIR=$HERE/logs

# 1) 蒸馏：teacher 加载和 loss 公式
grep -h "知识蒸馏" \$LOGDIR/*.log
grep -h "teacher:" \$LOGDIR/*.log | head
    # b01/b02 应各有 4 行 teacher，含 model@size e<epoch> val=<score>

# 2) MIL：batch 结构和聚合方式
grep -h "study-level MIL" \$LOGDIR/*.log
grep -h "聚合方式=" \$LOGDIR/*.log
    # c01/c02 应有：聚合方式=mean，batch 数约 900+

# 3) LDAM / DRW：这次 epoch 7 不能再崩
grep -h "每类 margin" \$LOGDIR/*.log      # a01 有
grep -h "\[DRW\]" \$LOGDIR/*.log          # a01/a02 各应有一行 epoch 7
grep -h "RuntimeError\|Traceback" \$LOGDIR/*.log
    # 必须无输出。尤其是 device 不匹配那个

============ 作业 2（推理）的检查 ============
LOGDIR2=$INF_DIR/logs
grep -h "max 与 mean 输出" \$LOGDIR2/*.log
    # 必须是「不同」。如果输出「完全相同」说明 --agg 又没生效，脚本会 exit 2

============ 回传 ============
for r in results/batch_20261030_a/*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/pack30/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/pack30/"\$n"/ 2>/dev/null
done
tar czf /tmp/batch30_results.tar.gz -C /tmp/pack30 .
cd $INF_DIR/out && tar czf /tmp/batch_i_out.tar.gz .

============ 判据 ============
  a01/a02  fold-0 ≥ 0.802（基线 0.796802）
  b01/b02  ≥ 0.8018（同架构基线 +0.005）
  c01/c02  ≥ 0.8018
EOF
