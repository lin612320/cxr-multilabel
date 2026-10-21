#!/bin/bash
# job.sh — 单个 run 的作业体。由 submit.sh 通过 sbatch --array 批量提交。
# 与 batch_20261024_a/job.sh 通用（按 configs/*.yaml 排序取第 TASK_ID 个）。
set -euo pipefail

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${BATCH_ID:?缺少 BATCH_ID}"
: "${CXR_SPLIT:?缺少 CXR_SPLIT（l2_paths.env 没 source？）}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
CONFIG="$(ls "$BATCH_DIR"/configs/*.yaml | sort | sed -n "$((TASK_ID + 1))p")"
if [ -z "$CONFIG" ]; then
  echo "[job] 找不到 task ${TASK_ID} 对应的 config" >&2
  exit 2
fi

RUN_ID="$(basename "$CONFIG" .yaml)"
OUT="$REPO/results/$BATCH_ID/$RUN_ID"
PY="${CXR_PYTHON:-python3}"

echo "=============================================================="
echo "[job] batch   = $BATCH_ID"
echo "[job] task    = $TASK_ID"
echo "[job] run_id  = $RUN_ID"
echo "[job] host    = $(hostname)"
echo "[job] start   = $(date '+%F %T')"
echo "[job] config  = $CONFIG"
echo "[job] out     = $OUT"
echo "[job] python  = $PY"
echo "=============================================================="
nvidia-smi -L 2>/dev/null || echo "[job] ⚠️ 无可用 GPU（没申请 gres 或节点异常）"

mkdir -p "$OUT"

"$PY" "$REPO/src/train.py" \
  --config "$CONFIG" \
  --out "$OUT" \
  --run-id "$RUN_ID" \
  --data-split "$CXR_SPLIT"

RC=$?
echo "[job] end = $(date '+%F %T')  exit=$RC"
exit $RC
