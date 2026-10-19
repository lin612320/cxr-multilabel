#!/bin/bash
# submit.sh — batch_20261025_a（批次 E）：容量天花板 + 胸片权重对照 + 增强解锁容量
#
# 12 个 run 分两组提交（合计 3.9 小时，超过 4 小时 QOS 上限，必须拆）：
#   第1批 group1（7 个，约 137 分钟）：A 组胸片权重对照 + B 组容量曲线
#   第2批 group2（5 个，约  96 分钟）：C 组增强×大模型 + D 组增强基线
#
# 用法：
#   cd <仓库根>
#   bash experiments/batch_20261025_a/submit.sh 1      # 先跑第1批
#   bash experiments/batch_20261025_a/submit.sh 2      # 第1批出结果后再跑第2批
#
# ⚠️ 前置：服务器上的 src/train.py 必须是支持 mixup/cutmix 的新版。
#    本脚本会检查；如果是旧版会直接退出，避免 mixup 静默失效白跑。
set -euo pipefail

GROUP="${1:-1}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

export BATCH_DIR="$HERE"
export BATCH_ID

ALL_CONF=$(ls "$HERE"/configs/*.yaml 2>/dev/null | sort)
N=$(printf '%s\n' "$ALL_CONF" | grep -c . || true)
if [ "$N" -eq 0 ]; then
  echo "[FAIL] configs/ 下没有 yaml" >&2; exit 2
fi

# 分组边界：a*/b* 归第1批，c*/d* 归第2批（文件名排序天然分离）
G1=$(printf '%s\n' "$ALL_CONF" | grep -cE '/(a|b)[0-9]' || true)
G2=$((N - G1))
if [ "$G1" -eq 0 ] || [ "$G2" -eq 0 ]; then
  echo "[FAIL] 分组异常：G1=$G1 G2=$G2（检查文件名前缀）" >&2; exit 2
fi

case "$GROUP" in
  1) LO=0;              HI=$((G1 - 1)); CNT=$G1; NAME="容量曲线 + 胸片权重对照" ;;
  2) LO=$G1;            HI=$((N - 1));  CNT=$G2; NAME="增强解锁容量" ;;
  *) echo "[FAIL] 用法: bash $0 1|2" >&2; exit 2 ;;
esac

mkdir -p "$HERE/logs" "$REPO/results/$BATCH_ID"

echo "=============================================================="
echo " 提交 $BATCH_ID  第 $GROUP 批（$NAME）"
echo "   run 数     : $CNT（array $LO-$HI）"
echo "   分区       : ${CXR_PARTITION:-Students}"
echo "   每作业资源 : ${CXR_CPUS:-4} CPU / ${CXR_MEM:-16G} / ${CXR_GRES:-gpu:A100:1} / 4:00:00"
echo "   并发上限   : ${CXR_CONCURRENCY:-1}"
echo "   python     : ${CXR_PYTHON:-python3}"
echo "   数据目录   : $CXR_DATA"
echo "   切分文件   : $CXR_SPLIT"
echo "=============================================================="

# ---- 前置检查 1：本次要跑的 run 逐个列出来（防止 array 越界或漏跑）
echo ""
echo "本批将执行："
i=$LO
while [ "$i" -le "$HI" ]; do
  CFG_NOW=$(printf '%s\n' "$ALL_CONF" | sed -n "$((i + 1))p")
  MI=$(grep -E '^epochs:' "$CFG_NOW" | head -1 | tr -dc '0-9')
  MS=$(grep -E '^size:'   "$CFG_NOW" | head -1 | tr -dc '0-9')
  MM=$(grep -E '^model:'  "$CFG_NOW" | head -1 | awk '{print $2}')
  echo "  [$i] $(basename "$CFG_NOW" .yaml)   ($MM @$MS, e$MI)"
  i=$((i + 1))
done

# ---- 前置检查 2：mixup/cutmix 需要新版 train.py
if printf '%s\n' "$ALL_CONF" | sed -n "$((LO + 1)),$((HI + 1))p" | grep -qE '(mixup|cutmix)'; then
  if ! grep -q "def mix_batch" "$REPO/src/train.py" 2>/dev/null; then
    cat >&2 <<'EOF'

[FAIL] 本次要跑的配置里有 mixup/cutmix，但服务器上的 src/train.py 不支持。
       旧版 train.py 会把 mixup 键当作不存在的配置而静默忽略 ——
       跑出来的结果等于没加增强的重复实验，白烧 3 小时卡。

       先在服务器上更新代码（确认含 mix_batch 函数）：
         cd <仓库根> && git pull
         grep -n "def mix_batch" src/train.py      # 必须有输出
         grep -n "use_mix"       src/train.py      # 必须有输出
       然后重新执行本脚本。
EOF
    exit 2
  fi
  echo ""
  echo "✅ src/train.py 支持 mixup/cutmix"
fi

# ---- 前置检查 3：基础路径
if [ ! -f "$CXR_SPLIT" ]; then echo "[FAIL] 切分文件不存在: $CXR_SPLIT" >&2; exit 2; fi
if [ ! -d "$CXR_CACHE_320" ]; then echo "[FAIL] 320 缓存不存在: $CXR_CACHE_320" >&2; exit 2; fi
if [ ! -f "$CXR_DATA/cxr_first/train.csv" ]; then
  echo "[FAIL] 找不到 $CXR_DATA/cxr_first/train.csv" >&2; exit 2
fi

# ---- 前置检查 4：本批若含 size: 384，需要 384 缓存
if printf '%s\n' "$ALL_CONF" | sed -n "$((LO + 1)),$((HI + 1))p" \
     | xargs grep -l 'size: 384' 2>/dev/null | grep -q .; then
  : "${CXR_CACHE_384:?本批含 384 的 run，但 CXR_CACHE_384 未定义}"
  if [ ! -d "$CXR_CACHE_384" ]; then
    echo "[FAIL] 384 缓存不存在: $CXR_CACHE_384" >&2; exit 2
  fi
  echo "✅ 384 缓存存在（本批含 @384 的 run）"
fi

echo ""
echo "切分文件 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)"
echo "期望     md5: bb6f3d283154c2aee6cf898dd9db33cd"
echo ""

# ⚠️ QOS qos_stu_default 的 MaxWall=4h，写 5:00:00 会被 sbatch 直接拒绝
sbatch \
  --job-name="cxr25g${GROUP}" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --array="${LO}-${HI}%${CXR_CONCURRENCY:-1}" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh"

cat <<EOF

已提交第 $GROUP 批。监控：squeue -u \$USER

第一个 run 启动后 3 分钟内确认三件事：
  1) 有 GPU      : grep "nvidia-smi\|A100" $HERE/logs/*.log | head
  2) 权重正确    : grep -E "pretrained|init_from" $HERE/logs/*.log | head
  3) 增强生效    : grep "混合增强" $HERE/logs/*.log | head
                   （只有 c*/d* 的 run 应该打印这行）

第 $GROUP 批跑完后：
  python tmp/eval_batch25.py          # 出对照表和结论
EOF
