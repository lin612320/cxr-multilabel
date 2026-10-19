#!/bin/bash
# submit.sh — batch_20261028_a（LDAM / DRW 损失实验，4 个 run）
#
#   cd <仓库根>
#   bash experiments/batch_20261028_a/submit.sh
#
# 4 个 run 一批跑完，约 40 分钟。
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
echo " 提交 $BATCH_ID （LDAM / DRW 损失实验，$N 个 run）"
echo "   主实验 : L1 ConvNeXt-T + LDAM + DRW"
echo "   拆解   : L3 只加 DRW / L4 只加 LDAM"
echo "   容量   : L2 ConvNeXt-Small + LDAM + DRW"
echo "   基线   : old01 ConvNeXt-T seed42 + BCE = 0.796802"
echo "=============================================================="

echo ""
echo "将执行："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  MM=$(grep -E '^model:' "$f" | head -1 | awk '{print $2}')
  ML=$(grep -E '^loss:' "$f" | head -1 | awk '{print $2}')
  MD=$(grep -E '^drw_epoch:' "$f" | head -1 | awk '{print $2}')
  echo "  [$i] $(basename "$f" .yaml)   ($MM, loss=$ML, drw=${MD:-无})"
  i=$((i + 1))
done

# ---- 前置：train.py 必须支持 MultiLabelLoss / LDAM / DRW
if ! grep -q "class MultiLabelLoss" "$REPO/src/train.py" 2>/dev/null; then
  cat >&2 <<'EOF'

[FAIL] 服务器上的 src/train.py 没有 MultiLabelLoss，跑不了本批。

       本批用的 loss=ldam 和 loss=bce_w 都是这次新增的，
       旧版会报 "未知 loss: ldam" 然后 task 直接失败。

       先在服务器更新代码：
         cd <仓库根> && git pull
         grep -n "class MultiLabelLoss" src/train.py     # 必须有输出
         grep -n "compute_ldam_margins" src/train.py     # 必须有输出
         grep -n "drw_epoch" src/train.py                # 必须有输出
       然后重新执行本脚本。
EOF
  exit 2
fi
echo ""
echo "✅ src/train.py 支持 MultiLabelLoss / LDAM / DRW"

# ---- 前置：缓存与切分
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
if [ ! -d "$CXR_CACHE_320" ]; then
  echo "[FAIL] 320 缓存不存在: $CXR_CACHE_320" >&2; exit 2
fi
if [ ! -f "$CXR_SPLIT" ]; then
  echo "[FAIL] 切分文件不存在: $CXR_SPLIT" >&2; exit 2
fi
echo "✅ 320 缓存与切分文件都在"
echo ""
echo "切分文件 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)"
echo "期望     md5: bb6f3d283154c2aee6cf898dd9db33cd"
echo ""
echo "说明：这些 loss 已在本地自测 9 项（与 nn.BCEWithLogitsLoss 逐位等价、"
echo "      margin 只作用正样本、DRW 权重均值归一化、分阶段切换等），不需要额外验证。"

sbatch \
  --job-name="cxr28" \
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

已提交。监控：squeue -u \$USER

启动后 3 分钟内确认三件事：
  1) LDAM margin 表打出来了：
       grep -h "每类 margin" $HERE/logs/*.log
       必须看到 10 行 c1..c10，c1 的 margin 最大（0.500）、c10 最小（0.276）
       l03 是 bce_w，不会打印这张表，正常

  2) DRW 权重表打出来了（l01/l02/l03 应该有，l04 没有）：
       grep -h "类平衡权重" $HERE/logs/*.log

  3) 没有 "未知 loss"
       grep -h "未知 loss" $HERE/logs/*.log
       应该无输出。若有，说明代码没更新，停下报告

跑过中段（epoch 7 前后）再看一眼 DRW 是否真的切换了：
  grep -h "\[DRW\]" $HERE/logs/*.log
  l01/l02/l03 每个都应有一行 "epoch 7: 已切换到类平衡权重"
  l04 应该没有

跑完后回传每个 run 的 metrics.json + val_pred.npz + train.log。

判据（fold-0，基线 old01 = 0.796802）：
  L1 >= 0.802        → LDAM+DRW 有效，立刻全量重训并纳入提交
  L1 在 0.800~0.802  → 边缘，需要再跑一个 seed 确认
  L1 < 0.800         → 无效，就把 77 那版稳住，结束这轮
  同时看 L3/L4：如果只有其中一个贡献，下次就只保留那个
EOF
