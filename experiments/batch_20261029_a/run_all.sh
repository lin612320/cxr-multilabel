#!/bin/bash
# run_all.sh — 批次 H 的推理任务（不训练）
#
# 任务 1：用 mean 聚合重新生成提交文件（同时出 max 做对照）
# 任务 2~4：在 3 个 fold-0 模型上验证 TTA 收益
#
# ⚠️ 本文件必须保持 UTF-8 无 BOM。2026-10-20 曾因编辑器写入 BOM，
#    导致首行变成 "<BOM>#!/bin/bash"，Slurm 日志报 "No such file or directory"。
#    提交前可用 `od -An -tx1 -N3 run_all.sh` 检查，不应出现 ef bb bf。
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

# ---------- 任务 1：聚合方式对照 ----------
echo ""
echo "===== 任务 1/4：make_submission 的 max vs mean ====="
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
  echo "[H] ⚠️ 缺 $MISS 个权重，跳过任务 1"
else
  echo "--- 1a: --agg max（对照） ---"
  "$PY" src/make_submission.py \
    --ckpt "${CKPTS[@]}" \
    --cache-dir "$CXR_CACHE_320" \
    --test-csv "$CXR_DATA/cxr_first/test.csv" \
    --out "$OUT/sub_agg_max.csv" \
    --agg max

  echo "--- 1b: --agg mean ---"
  "$PY" src/make_submission.py \
    --ckpt "${CKPTS[@]}" \
    --cache-dir "$CXR_CACHE_320" \
    --test-csv "$CXR_DATA/cxr_first/test.csv" \
    --out "$OUT/sub_agg_mean.csv" \
    --agg mean

  for f in sub_agg_max.csv sub_agg_mean.csv; do
    ROWS=$(wc -l < "$OUT/$f")
    HEAD1=$(head -1 "$OUT/$f")
    echo "[H] $f  行数=$ROWS  md5=$(md5sum "$OUT/$f" | cut -d' ' -f1)"
    [ "$ROWS" -eq 14141 ] || { echo "[H] ❌ $f 行数不对"; exit 2; }
    [ "$HEAD1" = "Subject_id,Study_id,Predict_class,Probability" ] || {
      echo "[H] ❌ $f 表头不对"; exit 2; }
  done

  if cmp -s "$OUT/sub_agg_max.csv" "$OUT/sub_agg_mean.csv"; then
    echo "[H] ❌ max 与 mean 输出完全相同 —— --agg 仍是死参数，停止"
    exit 2
  else
    echo "[H] ✅ max 与 mean 输出不同（说明 --agg 真的生效了）"
  fi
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
    echo "[H] ⚠️ 缺 $ck，跳过"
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
