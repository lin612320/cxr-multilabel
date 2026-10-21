#!/bin/bash
# job.sh — 只测延迟，不训练、不出 CSV。
#
# 2026-10-21 的 6 成员方案 p90 = 228.75ms，超 100ms 预算 2.3 倍。
# 原图平均 6.67 百万像素（中位 2780x2544），而第一版基准是「全解码再缩到 320」，
# 所以怀疑瓶颈在解码而非模型。本作业要回答三件事：
#   1. 时间到底花在哪一段（读文件 / 解码 / resize / 上卡 / 前向）
#   2. PIL draft（JPEG 缩尺度解码）能省多少，够不够进 100ms
#   3. 已经提交的 4 成员方案是不是同样超预算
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

# 6 成员：2026-10-21 搜出的最优 ≤500MB 组合（官方 valid 0.813258）
CK6=(
  "$REPO/results/batch_20261021_b/g02_effv2s_320_e10_s42_full/best.pth"
  "$REPO/results/batch_20261021_b/g03_densenet121_320_e10_s7_full/best.pth"
  "$REPO/results/batch_20261021_b/g04_densenet201_320_e10_s42_full/best.pth"
  "$REPO/results/batch_20261022_b/i01_effv2s_distill5_320_e10_s42_full/best.pth"
  "$REPO/results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth"
  "$REPO/results/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth"
)

# 4 成员：现在线上 77.02 那一版（用来确认它是否也违反 100ms）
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
echo "############ A) 6 成员方案（候选提交）############"
"$PY" "$BENCH" --ckpt "${CK6[@]}" --data-dir "$DATA" \
  --n 40 --warmup 6 --modes full draft --nmodels 6 4 2 1 \
  2>&1 | tee "$OUT/bench6.txt" || true

echo ""
echo "############ B) 4 成员方案（现在线上 77.02 那一版）############"
"$PY" "$BENCH" --ckpt "${CK4[@]}" --data-dir "$DATA" \
  --n 30 --warmup 6 --modes full draft \
  2>&1 | tee "$OUT/bench4.txt" || true

echo ""
echo "[bench] end = $(date '+%F %T')  exit=0"
