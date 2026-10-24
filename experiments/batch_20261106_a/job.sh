#!/bin/bash
# job.sh — 一个作业里干三件事（--array %1 串行，所以天然按序执行）：
#   TASK_ID 0..N-1  → 第 TASK_ID 个训练 config（N = configs/*.yaml 个数 = 6）
#   TASK_ID == N    → 给 14 个候选成员跑 test 推理，缓存概率到 _infer/
#   TASK_ID == N+1  → 合规集成搜索 + **出 submission.csv**
#
# 为什么三件事必须同一个作业：L2 只有一个 GPU，串行排队等两次作业的墙钟
# 比一次作业里串起来长得多；而且「训练完 → 收集 → 出 CSV」中间任何一步
# 手动介入都会多一个出错点（2026-10-24 就是漏了收集那一步，整批 15,340 个
# 子集白搜、CSV 一个都没出）。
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
echo "[job] task    = $TASK_ID / 共 $((N_TRAIN + 2)) 个"
echo "[job]           0..$((N_TRAIN - 1)) 训练 | $N_TRAIN 收集 test 概率 | $((N_TRAIN + 1)) 集成+出 CSV"
echo "[job] host    = $(hostname)"
echo "[job] start   = $(date '+%F %T')"
echo "=============================================================="
nvidia-smi -L 2>/dev/null || echo "[job] ⚠️ 无可用 GPU"

# ---- 收集 test 概率 ----
if [ "$TASK_ID" -eq "$N_TRAIN" ]; then
  echo "[job] 这是 test 概率收集任务"
  exec bash "$BATCH_DIR/run_collect.sh"
fi

# ---- 集成搜索 + 出 submission.csv ----
if [ "$TASK_ID" -gt "$N_TRAIN" ]; then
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
