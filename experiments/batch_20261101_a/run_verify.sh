#!/bin/bash
# run_verify.sh — 批次 K 的推理验证（不训练）
#
# 任务：在官方 valid（859 study）上重评批次31 的三个 α
#   d01 α=0.85 / d02 α=0.90 / d03 α=0.95
#
# 目的：fold-0 上的 0.8425 可疑（teacher 见过 fold-0 验证集），
#      换官方 valid 再看一次。注意 teacher 用官方 valid 早停过，
#      所以这个口径也有轻微泄漏，只能当交叉检查，不能当定论。
set -euo pipefail

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${CXR_SPLIT:?缺少 CXR_SPLIT}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"
PY="${CXR_PYTHON:-python3}"
OUT="$BATCH_DIR/out"
mkdir -p "$OUT"

echo "=============================================================="
echo "[K] 在官方 valid 上重评批次31 的三个 α"
echo "[K] host = $(hostname)   start = $(date '+%F %T')"
echo "=============================================================="
nvidia-smi -L 2>/dev/null || echo "[K] ⚠️ 无 GPU"

declare -A MODELS=(
  ["d01_a085"]="results/batch_20261031_a/d01_distill_a085_T2/best.pth"
  ["d02_a090"]="results/batch_20261031_a/d02_distill_a090_T2/best.pth"
  ["d03_a095"]="results/batch_20261031_a/d03_distill_a095_T2/best.pth"
  ["b02_a070"]="results/batch_20261030_a/b02_distill_cnx_t_a07_T2/best.pth"
)

i=1
for name in b02_a070 d01_a085 d02_a090 d03_a095; do
  ck="${MODELS[$name]}"
  echo ""
  echo "===== 任务 $i/4：官方 valid 上评 $name ====="
  if [ ! -f "$REPO/$ck" ]; then
    echo "[K] ⚠️ 缺 $ck，跳过"
  else
    "$PY" src/eval_official_valid.py \
      --ckpt "$REPO/$ck" \
      --cache-dir "$CXR_CACHE_320" \
      --data-dir "$CXR_DATA" \
      --workers 3 \
      --out "$OUT/official_${name}.json"
  fi
  i=$((i + 1))
done

echo ""
echo "=============================================================="
echo "[K] end = $(date '+%F %T')"
ls -lh "$OUT" | sed 's/^/  /'
echo "=============================================================="
