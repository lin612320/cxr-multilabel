#!/bin/bash
# job.sh — 一个作业里干两件事：
#   TASK_ID 0..N-1  → 第 TASK_ID 个训练 config
#   TASK_ID == N    → 合规集成搜索（排在最后，因为 --array 是 %1 串行）
#
# 这样「集成搜索 + 训练批」是**同一个作业**，只有一条 sbatch，
# 不需要人工盯着"训练跑完没有"再去提集成。
set -euo pipefail

trap 'rc=$?; echo "" >&2; echo "[FAIL] job.sh 在第 $LINENO 行异常退出（RC=${rc}）task=${SLURM_ARRAY_TASK_ID:-?}" >&2' ERR

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${BATCH_ID:?缺少 BATCH_ID}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
N_TRAIN=$(ls "$BATCH_DIR"/configs/*.yaml | wc -l)

echo "=============================================================="
echo "[job] batch   = $BATCH_ID"
echo "[job] task    = $TASK_ID / 共 $((N_TRAIN + 1)) 个（0..$((N_TRAIN - 1)) 训练，$N_TRAIN 集成）"
echo "[job] host    = $(hostname)"
echo "[job] start   = $(date '+%F %T')"
echo "=============================================================="
nvidia-smi -L 2>/dev/null || echo "[job] ⚠️ 无可用 GPU"

# ---- 最后一个任务：合规集成搜索 ----
if [ "$TASK_ID" -ge "$N_TRAIN" ]; then
  echo "[job] 这是集成搜索任务"
  exec bash "$BATCH_DIR/run_ensemble.sh"
fi

# ---- 其余任务：训练 ----
CONFIG="$(ls "$BATCH_DIR"/configs/*.yaml | sort | sed -n "$((TASK_ID + 1))p")"
if [ -z "$CONFIG" ]; then
  echo "[job] 找不到 task ${TASK_ID} 对应的 config" >&2
  exit 2
fi

RUN_ID="$(basename "$CONFIG" .yaml)"
OUT="$REPO/results/$BATCH_ID/$RUN_ID"
PY="${CXR_PYTHON:-python3}"

echo "[job] run_id  = $RUN_ID"
echo "[job] config  = $CONFIG"
echo "[job] out     = $OUT"
echo "[job] python  = $PY"

mkdir -p "$OUT"

"$PY" "$REPO/src/train.py" \
  --config "$CONFIG" \
  --out "$OUT" \
  --run-id "$RUN_ID" \
  --data-split "${CXR_SPLIT:?缺少 CXR_SPLIT（l2_paths.env 没 source？）}"

RC=$?
echo "[job] end = $(date '+%F %T')  exit=$RC"
exit $RC
