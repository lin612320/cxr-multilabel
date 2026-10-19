#!/bin/bash
# make_submission.sh — 用 4 个全量重训模型做集成提交（batch_20261026_a）
#
#   cd <仓库根>
#   bash experiments/batch_20261026_a/make_submission.sh
#
# 4 个模型全是 @320，共用 CXR_CACHE_320，make_submission.py 直接支持多 --ckpt 平均。
# 权重合计 495MB，符合 500MB 上限。
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

R="$REPO/results"
C1="$R/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth"
C2="$R/batch_20261026_a/f02_convnext_s_320_e10_s42_full/best.pth"
C3="$R/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth"
C4="$R/batch_20261026_a/f04_resnet50_moco_320_e10_s7_full/best.pth"

OUTDIR="$REPO/10.19作业/${BATCH_ID}_submission"
mkdir -p "$OUTDIR"
OUT="$OUTDIR/sub_20261026_full4.csv"

MISS=0
for c in "$C1" "$C2" "$C3" "$C4"; do
  if [ ! -f "$c" ]; then echo "[MISSING] $c" >&2; MISS=$((MISS + 1)); fi
done
if [ "$MISS" -gt 0 ]; then
  echo "" >&2
  echo "[FAIL] 缺 $MISS 个权重，先确认 batch_20261026_a 的 4 个 run 都跑完了。" >&2
  echo "       若 f04 因为 MoCo 权重缺失没跑，可以只用前 3 个（399MB）：" >&2
  echo "       bash $HERE/make_submission.sh --only3" >&2
  exit 2
fi

CKPTS=("$C1" "$C2" "$C3" "$C4")
if [ "${1:-}" = "--only3" ]; then
  CKPTS=("$C1" "$C2" "$C3")
  OUT="$OUTDIR/sub_20261026_full3.csv"
fi

echo "=============================================================="
echo " 生成提交文件"
echo "   run 数    : ${#CKPTS[@]}"
echo "   集成方式  : 概率平均（make_submission.py 内部）"
echo "   聚合      : max（study 内取最大）"
echo "   输出      : $OUT"
echo "=============================================================="
for c in "${CKPTS[@]}"; do
  echo "   $(du -h "$c" | cut -f1)  $c"
done
echo ""

"${CXR_PYTHON:-python3}" "$REPO/src/make_submission.py" \
  --ckpt "${CKPTS[@]}" \
  --cache-dir "$CXR_CACHE_320" \
  --test-csv "$CXR_DATA/cxr_first/test.csv" \
  --out "$OUT" \
  --agg max

echo ""
echo "---- 格式自检 ----"
ROWS=$(wc -l < "$OUT")
HEAD1=$(head -1 "$OUT")
echo "  表头: $HEAD1"
echo "  行数: $ROWS （期望 14141 = 1 表头 + 1414 study × 10 类）"
echo "  大小: $(du -h "$OUT" | cut -f1)"

if [ "$ROWS" -ne 14141 ]; then
  echo "[FAIL] 行数不对，不要上传" >&2; exit 2
fi
if [ "$HEAD1" != "Subject_id,Study_id,Predict_class,Probability" ]; then
  echo "[FAIL] 表头不对，不要上传" >&2; exit 2
fi
echo "  ✅ 格式通过，可以上传：$OUT"
