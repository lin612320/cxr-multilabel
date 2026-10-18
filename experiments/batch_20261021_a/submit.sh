#!/bin/bash
# submit.sh — batch_20261021_a：容量 / 分辨率 / 重采样 三方向联合批量（10 个 run）
#
#   cd <仓库根>
#   bash experiments/batch_20261021_a/submit.sh
#
# ⚠️ 本批次不自带 l2_paths.env，故意复用批次C 的那份 ——
#    服务器上已把 CXR_DATA 改成 $HOME/projects/cxr-data/extracted。
#
# ⚠️ 并发必须是 1（每用户只有 1 张 A100）。10 个 run 串行约 4.5 小时。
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
echo " 提交 $BATCH_ID （容量 / 分辨率 / 重采样，$N 个 run）"
echo "   分区       : ${CXR_PARTITION:-Students}"
echo "   每作业资源 : ${CXR_CPUS:-4} CPU / ${CXR_MEM:-16G} / ${CXR_GRES:-gpu:A100:1} / 4:00:00"
echo "   并发上限   : ${CXR_CONCURRENCY:-1}（每用户只有 1 卡）"
echo "   python     : ${CXR_PYTHON:-python3}"
echo "   数据目录   : $CXR_DATA"
echo "   320 缓存   : $CXR_CACHE_320"
echo "   384 缓存   : ${CXR_CACHE_384:-<未定义>}"
echo "   切分文件   : $CXR_SPLIT"
echo "=============================================================="

# ---- 前置检查
if [ ! -f "$CXR_SPLIT" ]; then
  echo "[FAIL] 切分文件不存在: $CXR_SPLIT" >&2; exit 2
fi
if [ ! -d "$CXR_CACHE_320" ]; then
  echo "[FAIL] 320 缓存不存在: $CXR_CACHE_320" >&2; exit 2
fi
if [ ! -f "$CXR_DATA/cxr_first/train.csv" ]; then
  echo "[FAIL] 找不到 $CXR_DATA/cxr_first/train.csv" >&2; exit 2
fi

# 本批有 2 个 run 用 384 缓存（05、06），必须存在且 size 对
NEED384=$(grep -l 'size: 384' "$HERE"/configs/*.yaml 2>/dev/null | wc -l || true)
if [ "$NEED384" -gt 0 ]; then
  : "${CXR_CACHE_384:?有 $NEED384 个 384 的 run，但 CXR_CACHE_384 未定义}"
  if [ ! -d "$CXR_CACHE_384" ]; then
    echo "[FAIL] 384 缓存不存在: $CXR_CACHE_384（有 $NEED384 个 run 需要它）" >&2; exit 2
  fi
  echo "384 缓存 meta: $("${CXR_PYTHON:-python3}" -c "import json;print(json.load(open('$CXR_CACHE_384/meta.json'))['size'])" 2>/dev/null || echo '<读不到>')"
fi

echo "切分文件 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)"
echo "期望     md5: bb6f3d283154c2aee6cf898dd9db33cd"
echo ""
echo "configs（按提交顺序）:"
ls -1 "$HERE"/configs/*.yaml | sort | sed 's/^/  /'
echo ""
echo "预计耗时（串行）: 约 270 分钟（4.5 小时）"
echo ""

sbatch \
  --job-name="cxr21" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=6:00:00 \
  --array="0-$((N - 1))%${CXR_CONCURRENCY:-1}" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh"

cat <<EOF

已提交。监控：
  squeue -u \$USER

⚠️ 第一个 run 启动后先确认没有 OOM：
  grep -i "out of memory\|CUDA out of memory" "$HERE"/logs/*.log || echo "无 OOM"

⚠️ 有 3 个 run 带 resample，日志里应有：
  ⚠️  resample=test_matched：按 test 的体位×图数组成重采样训练集

全部跑完后打包回传 results/$BATCH_ID/ 下 10 个目录的
{best.pth, metrics.json, train.log, val_pred.npz}。
EOF
