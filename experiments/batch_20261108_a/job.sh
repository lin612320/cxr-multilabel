#!/bin/bash
# job.sh — 一个作业里干四件事（--array %1 串行）：
#   TASK_ID 0..N-1  → 训练（N = configs/*.yaml 个数 = 6）
#   TASK_ID == N    → 收集概率（valid + test，各带 hflip-TTA）
#   TASK_ID == N+1  → 离线决策 + **出 submission.csv**
#   TASK_ID == N+2  → 单图 batch=1 延迟实测（唯一还欠着的合规项）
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
echo "[job] task    = $TASK_ID / 共 $((N_TRAIN + 3)) 个"
echo "[job]           0..$((N_TRAIN - 1)) 训练 | $N_TRAIN 收集 | $((N_TRAIN + 1)) 决策 | $((N_TRAIN + 2)) 延迟"
echo "[job] host    = $(hostname)"
echo "[job] start   = $(date '+%F %T')"
echo "=============================================================="
nvidia-smi -L 2>/dev/null || echo "[job] ⚠️ 无可用 GPU"

if [ "$TASK_ID" -eq "$N_TRAIN" ]; then
  echo "[job] 这是概率收集任务（valid + test，含 TTA）"
  exec bash "$BATCH_DIR/run_collect.sh"
fi
if [ "$TASK_ID" -eq "$((N_TRAIN + 1))" ]; then
  echo "[job] 这是决策任务"
  exec bash "$BATCH_DIR/run_decide.sh"
fi
if [ "$TASK_ID" -gt "$((N_TRAIN + 1))" ]; then
  echo "[job] 这是延迟实测任务"
  exec bash "$BATCH_DIR/run_latency.sh"
fi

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

mkdir -p "$OUT"

"$PY" "$REPO/src/train.py" \
  --config "$CONFIG" \
  --out "$OUT" \
  --run-id "$RUN_ID" \
  --data-split "${CXR_SPLIT:?缺少 CXR_SPLIT（l2_paths.env 没 source？）}"

RC=$?
echo "[job] end = $(date '+%F %T')  exit=$RC"
exit $RC
