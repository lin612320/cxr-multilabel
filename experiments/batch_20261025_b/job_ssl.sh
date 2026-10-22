#!/bin/bash
# job_ssl.sh — 官方训练集自监督预训练（SimCLR），只跑一个配置。
#
# 为什么单独一个作业体：ssl_pretrain.py 有独立的 CLI，不吃 configs/*.yaml，
# 所以不能复用 job.sh 的数组逻辑。
set -euo pipefail

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${BATCH_ID:?缺少 BATCH_ID}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"
PY="${CXR_PYTHON:-python3}"
OUT="$REPO/results/$BATCH_ID"
mkdir -p "$OUT" "$REPO/results/ssl"

echo "=============================================================="
echo "[ssl] host  = $(hostname)"
echo "[ssl] start = $(date '+%F %T')"
nvidia-smi -L 2>/dev/null || echo "[ssl] ⚠️ 无可用 GPU"
echo "=============================================================="

# 上一次跑到 3.5 小时上限会留下断点，这里自动续训
"$PY" "$REPO/src/ssl_pretrain.py" \
  --cache-dir "$CXR_CACHE_320" \
  --model convnext_tiny \
  --crop 224 \
  --epochs 100 \
  --batch-size 96 \
  --lr 2.0e-4 \
  --wd 0.05 \
  --temp 0.2 \
  --warmup-epochs 5 \
  --workers 3 \
  --max-hours 3.5 \
  --out "$REPO/results/ssl/cnx_t_ssl.pth" \
  2>&1 | tee "$OUT/ssl_train.log"

echo ""
echo "[ssl] end = $(date '+%F %T')  exit=0"
ls -la "$REPO/results/ssl/" 2>/dev/null || true
