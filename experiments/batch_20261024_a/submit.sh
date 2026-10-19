#!/bin/bash
# submit.sh — batch_20261024_a（批次 D）：胸片预训练值多少分 + 容量曲线
#
#   cd <仓库根>
#   bash experiments/batch_20261024_a/submit.sh
#
# ⚠️ 前置：5 个胸片预训练权重必须在 weights/ 下。
#    权重是 .pth（.gitignore 排除、项目规定不入 git），需在服务器本地生成：
#      · MoCo-CXR：下载 3 个 checkpoint（共约 800MB）后转换
#      · torchxrayvision：装库后自动下载并转换
#    本脚本会检查；缺失时打印完整生成命令并以 exit 2 退出。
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
  echo "[FAIL] configs/ 下没有 yaml" >&2; exit 2
fi

mkdir -p "$HERE/logs" "$REPO/results/$BATCH_ID"

echo "=============================================================="
echo " 提交 $BATCH_ID （胸片预训练 + 容量曲线，$N 个 run）"
echo "   分区       : ${CXR_PARTITION:-Students}"
echo "   每作业资源 : ${CXR_CPUS:-4} CPU / ${CXR_MEM:-16G} / ${CXR_GRES:-gpu:A100:1} / 4:00:00"
echo "   并发上限   : ${CXR_CONCURRENCY:-1}"
echo "   python     : ${CXR_PYTHON:-python3}"
echo "   数据目录   : $CXR_DATA"
echo "   切分文件   : $CXR_SPLIT"
echo "=============================================================="

# ---- 基础前置
if [ ! -f "$CXR_SPLIT" ]; then echo "[FAIL] 切分文件不存在: $CXR_SPLIT" >&2; exit 2; fi
if [ ! -d "$CXR_CACHE_320" ]; then echo "[FAIL] 320 缓存不存在: $CXR_CACHE_320" >&2; exit 2; fi
if [ ! -f "$CXR_DATA/cxr_first/train.csv" ]; then echo "[FAIL] 找不到 $CXR_DATA/cxr_first/train.csv" >&2; exit 2; fi

# ---- 5 个胸片预训练权重
WANT="mocoxr_resnet50_r5w mocoxr_resnet18_r8w mocoxr_densenet121_d1w xrv_densenet121_chex xrv_densenet121_all"
MISSING=0
for w in $WANT; do
  if [ ! -f "$REPO/weights/$w.pth" ]; then
    echo "[MISSING] weights/$w.pth" >&2
    MISSING=$((MISSING + 1))
  fi
done

if [ "$MISSING" -gt 0 ]; then
  cat >&2 <<EOF

[FAIL] 缺 $MISSING 个胸片预训练权重。执行下面全部命令（约 10-15 分钟，含下载 800MB）：

  source experiments/batch_20261019_a/l2_paths.env
  cd "$REPO"

  # 1) MoCo-CXR（斯坦福，CheXpert 20 万张无标签胸片自监督）
  mkdir -p tmp/mocoxr
  for f in r5w d1w r8w; do
    curl -L --retry 3 -o "tmp/mocoxr/\$f.pth.tar" \\
      "https://storage.googleapis.com/moco-cxr/\$f-00001.pth.tar"
  done
  ls -l tmp/mocoxr/          # 期望 r5w≈451MB  d1w≈149MB  r8w≈200MB

  for f in r5w d1w r8w; do
    "\$CXR_PYTHON" scripts/convert_moco_weights.py --pt "tmp/mocoxr/\$f.pth.tar"
  done

  # 2) torchxrayvision（胸片有监督）
  "\$CXR_PYTHON" -m pip install torchxrayvision
  for w in chex all; do
    "\$CXR_PYTHON" scripts/convert_xrv_weights.py --weights densenet121-res224-\$w
  done

  # 3) 清理原始大文件（转换后的 .pth 已生成）
  rm -rf tmp/mocoxr

  # 4) 核对
  ls -l weights/
  # 期望：mocoxr_resnet50_r5w 90MB / mocoxr_resnet18_r8w 43MB /
  #       mocoxr_densenet121_d1w 27MB / xrv_densenet121_chex 27MB / xrv_densenet121_all 27MB

如果 pip 装不上 torchxrayvision、或 curl 下载失败（网络受限），停下报告，不要绕过。
EOF
  exit 2
fi

echo "5 个胸片预训练权重都在："
ls -l "$REPO"/weights/*.pth | sed 's/^/  /'

# ---- 384 缓存（03、10 需要）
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
echo "预计耗时（串行）: 约 165 分钟（2 小时 45 分）"
echo ""

sbatch \
  --job-name="cxr24" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=5:00:00 \
  --array="0-$((N - 1))%${CXR_CONCURRENCY:-1}" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh"

cat <<EOF

已提交。监控：squeue -u \$USER

⚠️ 第一个 run 启动后立刻确认 init_from 生效：
  grep -A4 "init_from" "$HERE"/logs/*.log | head -20
  必须看到：来源：torchxrayvision / ... 或 MoCo-CXR ...
            missing(骨干) = 无

⚠️ 04 号带 resample，日志里应有那 6 行体位权重。

全部跑完后执行：
  bash experiments/batch_20261024_a/make_candidates.sh
EOF
