#!/bin/bash
# crt_submit.sh — 阶段 2：对阶段 1 的 4 个模型做 cRT。
#
#   cd <仓库根>
#   bash experiments/batch_20261020_a/crt_submit.sh
#
# ⚠️ 必须先等阶段 1 全部跑完。本脚本会前置检查 4 个 best.pth 是否都在，
#    缺任何一个就拒绝提交 —— 不要绕过这个检查。
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

export BATCH_DIR="$HERE"
export BATCH_ID

PAIRS="$HERE/crt_pairs.tsv"
if [ ! -f "$PAIRS" ]; then
  echo "[FAIL] 缺少 $PAIRS" >&2
  exit 2
fi
# ⚠️ 必须排除 # 注释行与空行：tsv 头部有说明块，按原始行号取会把注释当数据。
PAIRS_DATA="$(grep -v '^[[:space:]]*#' "$PAIRS" | grep -v '^[[:space:]]*$')"
N=$(printf '%s\n' "$PAIRS_DATA" | grep -c . || true)
if [ "$N" -eq 0 ]; then
  echo "[FAIL] $PAIRS 去掉注释后是空的" >&2
  exit 2
fi

echo "=============================================================="
echo " 提交 $BATCH_ID （阶段 2：cRT 分类器重训）"
echo "   run 数     : $N（已排除注释行）"
echo "=============================================================="

# ---- 前置检查：每个源 run 的 best.pth 都要在
MISSING=0
while IFS=$'\t' read -r SRC DST; do
  [ -z "${SRC:-}" ] && continue
  case "$SRC" in \#*) continue ;; esac
  if [ ! -f "$REPO/results/$BATCH_ID/$SRC/best.pth" ]; then
    echo "[MISSING] results/$BATCH_ID/$SRC/best.pth" >&2
    MISSING=$((MISSING + 1))
  fi
done <<< "$PAIRS_DATA"

if [ "$MISSING" -gt 0 ]; then
  echo "" >&2
  echo "[FAIL] 有 $MISSING 个源权重不存在 —— 阶段 1 还没跑完。" >&2
  echo "       先确认阶段 1 全部 exit=0，再跑本脚本。" >&2
  exit 2
fi
echo "前置检查通过：全部 $N 个源权重都在。"
echo ""

mkdir -p "$HERE/logs" "$REPO/results/$BATCH_ID"

sbatch \
  --job-name="cxrcrt" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --array="0-$((N - 1))%${CXR_CONCURRENCY:-1}" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/crt_job.sh"

cat <<EOF

已提交阶段 2。预计约 34 分钟（2×11.5 + 2×5.5）。

  # 看进度
  squeue -u \$USER

全部跑完后，逐个确认产物（缺任何一项都算未完成）：
$(printf '%s\n' "$PAIRS_DATA" | while IFS=$'\t' read -r SRC DST; do
    [ -z "${SRC:-}" ] && continue
    echo "  results/$BATCH_ID/$DST/   -> crt.pth 或 crt_no_gain.pth + crt_metrics.json + crt.log + val_pred/$DST.npz"
  done)

然后回到提示词第 3 阶段（生成 2 个候选提交文件）。
EOF
