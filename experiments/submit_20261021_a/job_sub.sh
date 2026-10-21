#!/bin/bash
# job_sub.sh — 一个作业干两件事：出提交 CSV，然后按官方口径量延迟。
#
# 为什么合成一个作业：L2 每用户只能占 1 张卡，分两个作业只会多排一次队。
set -euo pipefail

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${BATCH_ID:?缺少 BATCH_ID}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"

PY="${CXR_PYTHON:-python3}"
OUT="$REPO/results/$BATCH_ID"
mkdir -p "$OUT"

# 2026-10-21 在官方 valid 859 上搜出的最优 ≤500MB 组合（460.9MB）
#   官方 valid macro AUC = 0.813258（mean 聚合），比当前提交 0.808404 高 +0.004854
CKPTS=(
  "$REPO/results/batch_20261021_b/g02_effv2s_320_e10_s42_full/best.pth"
  "$REPO/results/batch_20261021_b/g03_densenet121_320_e10_s7_full/best.pth"
  "$REPO/results/batch_20261021_b/g04_densenet201_320_e10_s42_full/best.pth"
  "$REPO/results/batch_20261022_b/i01_effv2s_distill5_320_e10_s42_full/best.pth"
  "$REPO/results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth"
  "$REPO/results/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth"
)

echo "=============================================================="
echo "[sub] batch = $BATCH_ID"
echo "[sub] host  = $(hostname)"
echo "[sub] start = $(date '+%F %T')"
echo "[sub] 成员 $(  for c in "${CKPTS[@]}"; do basename "$(dirname "$c")"; done | tr '\n' ' ')"
nvidia-smi -L 2>/dev/null || echo "[sub] ⚠️ 无可用 GPU"
echo "=============================================================="

# ---- 1) 生成提交 CSV（mean 聚合）
TC=()
if [ -f "$CXR_DATA/cxr_first/test.csv" ]; then
  TC=(--test-csv "$CXR_DATA/cxr_first/test.csv")
  echo "[sub] 发现 test.csv，将做交叉核对"
else
  echo "[sub] ⚠️ 没找到 $CXR_DATA/cxr_first/test.csv，跳过交叉核对"
fi

"$PY" "$REPO/src/make_submission.py" \
  --ckpt "${CKPTS[@]}" \
  --cache-dir "$CXR_CACHE_320" \
  --out "$OUT/sub_20261021_6ens.csv" \
  --agg mean \
  "${TC[@]}"

echo ""
echo "[sub] CSV 写出完成：$OUT/sub_20261021_6ens.csv"
wc -l "$OUT/sub_20261021_6ens.csv"
sha256sum "$OUT/sub_20261021_6ens.csv"

# ---- 2) 按官方口径量端到端单图延迟（100ms 硬门槛）
echo ""
echo "=============================================================="
echo "[sub] 开始延迟测量（官方口径：读图到出结果，不含 batch）"
echo "=============================================================="
"$PY" "$REPO/scripts/bench_latency.py" \
  --ckpt "${CKPTS[@]}" \
  --data-dir "$CXR_DATA/cxr_first" \
  --n 60 || echo "[sub] ⚠️ 延迟超过预算，见上面的读数"

echo ""
echo "[sub] end = $(date '+%F %T')  exit=0"
