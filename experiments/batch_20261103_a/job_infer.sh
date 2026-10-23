#!/bin/bash
# job_infer.sh — 合规集成：把 17 个干净成员在 **test** 上的预测一次性缓存下来。
#
# 为什么单独一个作业、而且只做推理：
#   换掉带医学权重的成员之后，要在剩下 17 个干净成员里重新挑集成。
#   如果每试一个组合就重新前向一遍，代价大且反复占卡。
#   一次性把 study 级概率存成 npz，之后任意组合都能在 CPU 上秒级复算。
#
# 这个作业不训练任何东西，所以不受"训练相关合规"影响，也很快（约 15~25 分钟）。
set -euo pipefail

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${BATCH_ID:?缺少 BATCH_ID}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"

OUT="$REPO/results/$BATCH_ID/_infer"
mkdir -p "$OUT"
PY="${CXR_PYTHON:-python3}"

# ---- 干净成员清单（与 clean_members.md 保持一致；加成员就往这里追加）----
MEMBERS=(
  g01_effv2s_320_e10_s7_full
  g02_effv2s_320_e10_s42_full
  g03_densenet121_320_e10_s7_full
  g04_densenet201_320_e10_s42_full
  g06_swinv2t_320_e10_s7_full
  h01_densenet121_384_e10_s7_full
  h02_effv2s_384_e10_s42_full
  h03_convnext_t_384_e10_s7_full
  k01_convnext_t_320_e25_s7_full
  k02_effv2s_320_e25_s42_full
  k03_densenet201_320_e25_s42_full
  k04_convnext_s_320_e25_s42_full
  f01_convnext_t_320_e10_s7_full
  f02_convnext_s_320_e10_s42_full
  n01_resnet50_imagenet_320_e10_s7_full
  m01_convnext_t_ssl_320_e10_s7_full
  m02_convnext_t_ssl_320_e10_s42_full
)

echo "=============================================================="
echo "[infer] batch  = $BATCH_ID"
echo "[infer] host   = $(hostname)"
echo "[infer] start  = $(date '+%F %T')"
echo "[infer] 成员数 = ${#MEMBERS[@]}"
echo "[infer] 缓存根 = $(dirname "${CXR_CACHE_320:?CXR_CACHE_320 未定义}")"
echo "=============================================================="
nvidia-smi -L 2>/dev/null || echo "[infer] ⚠️ 无可用 GPU"

# ---- 先确认代码在位（否则会静默只收到一半成员）----
[ -f "$REPO/scripts/collect_member_probs.py" ] \
  || { echo "[FAIL] 缺 scripts/collect_member_probs.py" >&2; exit 2; }
grep -q "agg" "$REPO/src/make_submission.py" \
  || { echo "[FAIL] make_submission.py 异常" >&2; exit 2; }

"$PY" "$REPO/scripts/collect_member_probs.py" \
  --run-ids "${MEMBERS[@]}" \
  --split test \
  --data-dir "${CXR_DATA:?CXR_DATA 未定义}" \
  --cache-root "$(dirname "$CXR_CACHE_320")" \
  --results-root "$REPO/results" \
  --out "$OUT/test_probs_clean.npz" \
  --batch-size 64 \
  --workers 4

RC=$?
echo "[infer] end = $(date '+%F %T')  exit=$RC"
exit $RC
