#!/bin/bash
# submit.sh — batch_20261022_a：torchxrayvision 胸片预训练 DenseNet121，10 个 run
#
#   cd <仓库根>
#   bash experiments/batch_20261022_a/submit.sh
#
# ⚠️ 前置：必须先跑 scripts/convert_xrv_weights.py 生成 4 个权重
#    （权重是 .pth，被 .gitignore 排除、且项目规定不进 git，所以在服务器本地生成）
#
# ⚠️ 本批次不自带 l2_paths.env，故意复用批次C 那份。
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
echo " 提交 $BATCH_ID （胸片预训练 DenseNet121，$N 个 run）"
echo "   分区       : ${CXR_PARTITION:-Students}"
echo "   每作业资源 : ${CXR_CPUS:-4} CPU / ${CXR_MEM:-16G} / ${CXR_GRES:-gpu:A100:1} / 4:00:00"
echo "   并发上限   : ${CXR_CONCURRENCY:-1}"
echo "   python     : ${CXR_PYTHON:-python3}"
echo "   数据目录   : $CXR_DATA"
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

# ⭐ 4 个 xrv 权重必须已经在 weights/ 下
MISSING=0
for w in all chex nih pc; do
  if [ ! -f "$REPO/weights/xrv_densenet121_$w.pth" ]; then
    echo "[MISSING] weights/xrv_densenet121_$w.pth" >&2
    MISSING=$((MISSING + 1))
  fi
done
if [ "$MISSING" -gt 0 ]; then
  cat >&2 <<EOF

[FAIL] 缺 $MISSING 个 xrv 权重。先跑转换（在各 30 秒，含下载）：

  source experiments/batch_20261019_a/l2_paths.env
  "\$CXR_PYTHON" -m pip install torchxrayvision
  for w in all chex nih pc; do
    "\$CXR_PYTHON" scripts/convert_xrv_weights.py --weights densenet121-res224-\$w
  done
  ls -l weights/

如果 pip 装不上 torchxrayvision（网络受限），停下报告，不要绕过。
EOF
  exit 2
fi
echo "4 个 xrv 权重都在："
ls -l "$REPO/weights"/xrv_densenet121_*.pth | sed 's/^/  /'

# 384 缓存（03/09/10 需要）
NEED384=$(grep -l 'size: 384' "$HERE"/configs/*.yaml 2>/dev/null | wc -l || true)
if [ "$NEED384" -gt 0 ]; then
  : "${CXR_CACHE_384:?有 $NEED384 个 384 的 run，但 CXR_CACHE_384 未定义}"
  if [ ! -d "$CXR_CACHE_384" ]; then
    echo "[FAIL] 384 缓存不存在: $CXR_CACHE_384" >&2; exit 2
  fi
fi

echo ""
echo "切分文件 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)"
echo "期望     md5: bb6f3d283154c2aee6cf898dd9db33cd"
echo ""
echo "configs（按提交顺序）:"
ls -1 "$HERE"/configs/*.yaml | sort | sed 's/^/  /'
echo ""
echo "预计耗时（串行，densenet121 很小）: 约 120 分钟（2 小时）"
echo ""

sbatch \
  --job-name="cxr22" \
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

已提交。监控：
  squeue -u \$USER

⚠️ 第一个 run 启动后确认 init_from 生效，日志里应有：
  来源：torchxrayvision / densenet121-res224-all（胸片预训练）
  missing(骨干) = 无

⚠️ 有 1 个 run 带 resample（08），日志里应有：
  ⚠️  resample=test_matched：按 test 的体位×图数组成重采样训练集

全部跑完后打包回传 results/$BATCH_ID/ 下 10 个目录的
{best.pth, metrics.json, train.log, val_pred.npz}
EOF
