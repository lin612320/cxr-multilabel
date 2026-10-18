#!/bin/bash
# submit.sh — 阶段 1：提交 4 个重采样 run 到 Slurm。
#
#   cd <仓库根>
#   bash experiments/batch_20261020_a/submit.sh
#
# 会用 sbatch --array=0-3%1 一次性提交全部 run，Slurm 自动限流（并发 1）。
#
# ⚠️ 本批次**不自带 l2_paths.env**，故意复用批次C 的那份 ——
#    因为服务器上已把其中的 CXR_DATA 改成 $HOME/projects/cxr-data/extracted，
#    新建一份会覆盖掉这个本地修改。
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

export BATCH_DIR="$HERE"
export BATCH_ID

N=$(ls "$HERE"/configs/*.yaml 2>/dev/null | wc -l)
if [ "$N" -eq 0 ]; then
  echo "[FAIL] configs/ 下没有 yaml" >&2
  exit 2
fi

mkdir -p "$HERE/logs" "$REPO/results/$BATCH_ID"

echo "=============================================================="
echo " 提交 $BATCH_ID （阶段 1：体位重采样）"
echo "   run 数     : $N"
echo "   分区       : ${CXR_PARTITION:-Students}"
echo "   每作业资源 : ${CXR_CPUS:-4} CPU / ${CXR_MEM:-16G} / ${CXR_GRES:-gpu:A100:1} / 4:00:00"
echo "   并发上限   : ${CXR_CONCURRENCY:-1}（每用户只有 1 卡）"
echo "   python     : ${CXR_PYTHON:-python3}"
echo "   数据目录   : $CXR_DATA"
echo "   320 缓存   : $CXR_CACHE_320"
echo "   切分文件   : $CXR_SPLIT"
echo "=============================================================="

if [ ! -f "$CXR_SPLIT" ]; then
  echo "[FAIL] 切分文件不存在: $CXR_SPLIT" >&2
  exit 2
fi
if [ ! -d "$CXR_CACHE_320" ]; then
  echo "[FAIL] 320 缓存目录不存在: $CXR_CACHE_320" >&2
  exit 2
fi
if [ ! -f "$CXR_DATA/cxr_first/train.csv" ]; then
  echo "[FAIL] 找不到 $CXR_DATA/cxr_first/train.csv" >&2
  exit 2
fi

echo "切分文件 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)"
echo "期望     md5: bb6f3d283154c2aee6cf898dd9db33cd"
echo ""
echo "configs:"
ls -1 "$HERE"/configs/*.yaml | sort | sed 's/^/  /'
echo ""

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

已提交阶段 1。预计总耗时约 49 分钟（2×15.8 + 2×8.6）。

  # 看进度
  squeue -u \$USER

阶段 1 全部跑完后，再提交阶段 2：
  bash experiments/batch_20261020_a/crt_submit.sh
EOF
