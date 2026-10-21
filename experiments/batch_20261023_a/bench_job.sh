#!/bin/bash
# bench_job.sh — 只测延迟，先跑，15 分钟出读数。
#
# 要回答的问题：228.75ms 到底花在哪、draft 能不能压进 100ms、
# 以及「现在线上 77.02 那一版 4 成员」是不是也超预算。
set -euo pipefail

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${BATCH_ID:?缺少 BATCH_ID}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"
PY="${CXR_PYTHON:-python3}"
OUT="$REPO/results/$BATCH_ID"
mkdir -p "$OUT"

DATA="${CXR_DATA}/cxr_first"
BENCH="$REPO/scripts/bench_latency.py"

CK6=(
  "$REPO/results/batch_20261021_b/g02_effv2s_320_e10_s42_full/best.pth"
  "$REPO/results/batch_20261021_b/g03_densenet121_320_e10_s7_full/best.pth"
  "$REPO/results/batch_20261021_b/g04_densenet201_320_e10_s42_full/best.pth"
  "$REPO/results/batch_20261022_b/i01_effv2s_distill5_320_e10_s42_full/best.pth"
  "$REPO/results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth"
  "$REPO/results/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth"
)
CK4=(
  "$REPO/results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth"
  "$REPO/results/batch_20261026_a/f02_convnext_s_320_e10_s42_full/best.pth"
  "$REPO/results/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth"
  "$REPO/results/batch_20261026_a/f04_resnet50_moco_320_e10_s7_full/best.pth"
)

echo "=============================================================="
echo "[bench] host  = $(hostname)"
echo "[bench] start = $(date '+%F %T')"
nvidia-smi -L 2>/dev/null || echo "[bench] ⚠️ 无可用 GPU"
echo "=============================================================="

echo ""
echo "############ A) 6 成员：分阶段 + full/draft + 成员数 6/4/2/1 ############"
"$PY" "$BENCH" --ckpt "${CK6[@]}" --data-dir "$DATA" \
  --n 40 --warmup 6 --modes full draft --nmodels 6 4 2 1 \
  2>&1 | tee "$OUT/bench6.txt" || true

echo ""
echo "############ B) 4 成员：现在线上 77.02 那一版 ############"
"$PY" "$BENCH" --ckpt "${CK4[@]}" --data-dir "$DATA" \
  --n 30 --warmup 6 --modes full draft \
  2>&1 | tee "$OUT/bench4.txt" || true

echo ""
echo "[bench] end = $(date '+%F %T')  exit=0"
