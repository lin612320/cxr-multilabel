#!/bin/bash
# run_all.sh — 批次 H 的全部任务（纯推理，不训练）
#
# 任务 1：用 mean 聚合重新生成提交文件（对比线上跑的 max 版本）
# 任务 2~4：在 3 个 fold-0 模型上验证 TTA 收益
#
# 全部是推理，不改权重、不改训练。预计 30 分钟。
set -euo pipefail

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${CXR_SPLIT:?缺少 CXR_SPLIT}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"
PY="${CXR_PYTHON:-python3}"
OUT="$BATCH_DIR/out"
mkdir -p "$OUT"

echo "=============================================================="
echo "[H] 批次 H —— mean 聚合提交 + TTA 验证（纯推理）"
echo "[H] host = $(hostname)   start = $(date '+%F %T')"
echo "=============================================================="
nvidia-smi -L 2>/dev/null || echo "[H] ⚠️ 无 GPU（会用 CPU，会慢很多）"

# ---------- 任务 1：mean 聚合出提交 ----------
echo ""
echo "===== 任务 1/4：make_submission --agg mean ====="
CKPTS=(
  "$REPO/results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth"
  "$REPO/results/batch_20261026_a/f02_convnext_s_320_e10_s42_full/best.pth"
  "$REPO/results/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth"
  "$REPO/results/batch_20261026_a/f04_resnet50_moco_320_e10_s7_full/best.pth"
)
MISS=0
for c in "${CKPTS[@]}"; do
  [ -f "$c" ] || { echo "[MISSING] $c"; MISS=$((MISS + 1)); }
done
if [ "$MISS" -gt 0 ]; then
  echo "[H] ⚠️ 缺 $MISS 个权重，跳过任务 1" >&2
else
  "$PY" src/make_submission.py \
    --ckpt "${CKPTS[@]}" \
    --cache-dir "$CXR_CACHE_320" \
    --test-csv "$CXR_DATA/cxr_first/test.csv" \
    --out "$OUT/sub_20261020_mean.csv" \
    --agg mean
  ROWS=$(wc -l < "$OUT/sub_20261020_mean.csv")
  HEAD1=$(head -1 "$OUT/sub_20261020_mean.csv")
  echo "[H] 行数=$ROWS  表头=$HEAD1"
  [ "$ROWS" -eq 14141 ] || { echo "[H] ❌ 行数不对" >&2; exit 2; }
  [ "$HEAD1" = "Subject_id,Study_id,Predict_class,Probability" ] || {
    echo "[H] ❌ 表头不对" >&2; exit 2; }
  echo "[H] ✅ 任务 1 完成"
fi

# ---------- 任务 2~4：TTA 验证 ----------
# 用 fold-0 口径的模型（3,703 study，噪声 ±0.005），比官方 valid 的 859 study 可靠
declare -A MODELS=(
  ["old01_cnxT_s42"]="results/batch_20261018_a/01_convnext_t_320_e10_lr1e4/best.pth"
  ["old08_cnxT_s7"]="results/batch_20261018_a/08_convnext_t_320_e10_lr1e4_seed7/best.pth"
  ["b01_cnxS_s42"]="results/batch_20261025_a/b01_convnext_s_320_e10_s42/best.pth"
)

i=2
for name in old01_cnxT_s42 old08_cnxT_s7 b01_cnxS_s42; do
  ck="${MODELS[$name]}"
  echo ""
  echo "===== 任务 $i/4：TTA @ $name ====="
  if [ ! -f "$REPO/$ck" ]; then
    echo "[H] ⚠️ 缺 $ck，跳过" >&2
  else
    "$PY" src/eval_tta.py \
      --ckpt "$REPO/$ck" \
      --cache-dir "$CXR_CACHE_320" \
      --data-dir "$CXR_DATA" \
      --data-split "$CXR_SPLIT" \
      --fold 0 \
      --agg max \
      --mode both \
      --workers 3 \
      --out "$OUT/tta_${name}.json"
  fi
  i=$((i + 1))
done

echo ""
echo "=============================================================="
echo "[H] end = $(date '+%F %T')"
echo "[H] 产物："
ls -lh "$OUT" | sed 's/^/  /'
echo "=============================================================="
