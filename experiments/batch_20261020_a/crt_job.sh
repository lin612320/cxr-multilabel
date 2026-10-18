#!/bin/bash
# crt_job.sh — 阶段 2：单个 cRT 作业体。由 crt_submit.sh 通过 sbatch --array 提交。
#
# 按 SLURM_ARRAY_TASK_ID 从 crt_pairs.tsv 取第 N 行（第 1 行 = task 0）：
#   第 1 列 = 阶段 1 的 run 目录名 → 取其 best.pth
#   第 2 列 = cRT 输出目录名
set -euo pipefail

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${BATCH_ID:?缺少 BATCH_ID}"
: "${CXR_SPLIT:?缺少 CXR_SPLIT（l2_paths.env 没 source？）}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
# ⚠️ 必须排除 # 注释行与空行再按序号取，否则 task 0 会读到注释行。
LINE="$(grep -v '^[[:space:]]*#' "$BATCH_DIR/crt_pairs.tsv" \
        | grep -v '^[[:space:]]*$' \
        | sed -n "$((TASK_ID + 1))p")"
if [ -z "${LINE:-}" ]; then
  echo "[crt] 找不到 task ${TASK_ID} 对应的映射行" >&2
  exit 2
fi

SRC="$(printf '%s' "$LINE" | cut -f1)"
DST="$(printf '%s' "$LINE" | cut -f2)"
CKPT="$REPO/results/$BATCH_ID/$SRC/best.pth"
OUT="$REPO/results/$BATCH_ID/$DST"
PY="${CXR_PYTHON:-python3}"

if [ ! -f "$CKPT" ]; then
  echo "[crt] 找不到源权重 $CKPT" >&2
  echo "[crt] 阶段 1 还没跑完，不要提交阶段 2。" >&2
  exit 2
fi

echo "=============================================================="
echo "[crt] batch  = $BATCH_ID"
echo "[crt] task   = $TASK_ID"
echo "[crt] src    = $SRC"
echo "[crt] ckpt   = $CKPT"
echo "[crt] out    = $OUT"
echo "[crt] host   = $(hostname)"
echo "[crt] start  = $(date '+%F %T')"
echo "=============================================================="
nvidia-smi -L 2>/dev/null || echo "[crt] ⚠️ 无可用 GPU"

mkdir -p "$OUT"

"$PY" "$REPO/src/crt.py" \
  --ckpt "$CKPT" \
  --data-split "$CXR_SPLIT" \
  --fold 0 \
  --cache-dir "$CXR_CACHE_320" \
  --data-dir "$CXR_DATA" \
  --epochs 5 \
  --lr 1e-3 \
  --mode weighted \
  --batch-size 32 \
  --workers 3 \
  --out "$OUT"

RC=$?
echo "[crt] end = $(date '+%F %T')  exit=$RC"
exit $RC
