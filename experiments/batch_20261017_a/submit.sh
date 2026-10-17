#!/bin/bash
# submit.sh — 提交整个实验包到 Slurm。
#
#   cd <仓库根>
#   bash experiments/batch_20261017_a/submit.sh
#
# 会用 sbatch --array=0-N%1 一次性提交全部 run，Slurm 自动限流。
# ⚠️ 并发必须是 1：MaxTRESPU 是每用户 1 张卡，%4 只会让作业排队。
# ⚠️ GPU 型号钉死 A100（实测 gres 名为 gpu:A100），否则可能落到 5090。
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$HERE/l2_paths.env"

export BATCH_DIR="$HERE"
export BATCH_ID

N=$(ls "$HERE"/configs/*.yaml 2>/dev/null | wc -l)
if [ "$N" -eq 0 ]; then
  echo "[FAIL] configs/ 下没有 yaml" >&2
  exit 2
fi

mkdir -p "$HERE/logs" "$REPO/results/$BATCH_ID"

echo "=============================================================="
echo " 提交 $BATCH_ID"
echo "   run 数     : $N"
echo "   分区       : ${CXR_PARTITION:-Students}"
echo "   每作业资源 : ${CXR_CPUS:-4} CPU / ${CXR_MEM:-16G} / ${CXR_GRES:-gpu:A100:1} / 4:00:00"
echo "   并发上限   : ${CXR_CONCURRENCY:-1}（sbatch --array 的 %N，每用户只有 1 卡）"
echo "   python     : ${CXR_PYTHON:-python3}"
echo "   切分文件   : $CXR_SPLIT"
echo "=============================================================="

if [ ! -f "$CXR_SPLIT" ]; then
  echo "[FAIL] 切分文件不存在: $CXR_SPLIT" >&2
  exit 2
fi

echo "切分文件 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)"
echo "期望     md5: bb6f3d283154c2aee6cf898dd9db33cd"

sbatch \
  --job-name="cxr" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --array="0-$((N - 1))%${CXR_CONCURRENCY:-1}" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh"

cat <<EOF

已提交。下一步：

  # 看进度
  squeue -u \$USER

  # 全部跑完后，把产物同步回 state.json（Slurm 作业不会自己回写）
  python ops/scripts/sync_state.py --batch experiments/$BATCH_ID

  # 审计（必须由另一个 agent 执行，不能是执行员自己）
  python ops/scripts/audit.py --batch experiments/$BATCH_ID

  # 汇总
  python ops/scripts/report.py --batch experiments/$BATCH_ID
EOF
