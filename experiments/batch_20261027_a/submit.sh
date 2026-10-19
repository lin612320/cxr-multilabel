#!/bin/bash
# submit.sh — batch_20261027_a（ViT-B/16 探针，3 个学习率）
#
#   cd <仓库根>
#   bash experiments/batch_20261027_a/submit.sh
#
# 3 个 run 一批跑完，约 114 分钟。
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
echo " 提交 $BATCH_ID （ViT-B/16 探针，$N 个 lr 档位）"
echo "   唯一变量 : 学习率（2e-5 / 5e-5 / 1e-4）"
echo "   其余固定 : vit_b_16 @320 e12 bs32 wd0.05 warmup2 seed42 fold-0"
echo "   体积     : 86.0M 参数 / 328 MB"
echo "   用途     : 探针。验完再决定要不要用全量数据重训提交"
echo "=============================================================="

echo ""
echo "将执行："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  ML=$(grep -E '^lr:' "$f" | head -1 | awk '{print $2}')
  MM=$(grep -E '^model:' "$f" | head -1 | awk '{print $2}')
  echo "  [$i] $(basename "$f" .yaml)   ($MM, lr=$ML)"
  i=$((i + 1))
done

# ---- 前置 1：train.py 必须支持 ViT 位置编码插值
if ! grep -q "_resize_vit_pos_embed" "$REPO/src/train.py" 2>/dev/null; then
  cat >&2 <<'EOF'

[FAIL] 服务器上的 src/train.py 没有 _resize_vit_pos_embed，跑不了 ViT @320。

       torchvision 的 ViT 有两个限制：
         1. _process_input 里有 `torch._assert(h == self.image_size)`，直接送 320 会 AssertionError
         2. 没有 interpolate_pos_encoding，只改 image_size 会因 pos_embedding 是 197
            而输入产生 401 个 token 报形状错误

       先在服务器更新代码：
         cd <仓库根> && git pull
         grep -n "_resize_vit_pos_embed" src/train.py    # 必须有输出
         grep -n "size=int(ds" src/train.py              # 必须有输出
       然后重新执行本脚本。
EOF
  exit 2
fi
echo ""
echo "✅ src/train.py 支持 ViT 位置编码插值"

# ---- 前置 2：所有配置必须都是 vit_b_16
BAD=$(grep -L '^model: vit_b_16' "$HERE"/configs/*.yaml 2>/dev/null || true)
if [ -n "$BAD" ]; then
  echo "[FAIL] 下列配置不是 vit_b_16：" >&2
  echo "$BAD" | sed 's/^/  /' >&2
  exit 2
fi
echo "✅ 全部 $N 个配置都是 vit_b_16"

# ---- 前置 3：缓存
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

# 首次运行要下 330MB 的 ImageNet-21k 预训练权重
echo ""
echo "⚠️ 首次运行会自动下载 vit_b_16 预训练权重（330MB）。"
echo "   如果计算节点没有外网，事先在主节点跑一次："
echo "     \$CXR_PYTHON -c \"import torchvision.models as m; m.vit_b_16(weights='DEFAULT')\""
echo ""

sbatch \
  --job-name="cxr27" \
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

启动后 5 分钟内确认四件事（ViT 比 CNN 更容易出问题）：
  1) 位置编码插值生效：
       grep -h "ViT 位置编码已插值" $HERE/logs/*.log
       必须看到 320x320 → 401 tokens

  2) 预训练权重加载成功（没有大量 missing keys）：
       grep -h -A3 "pretrained=true" $HERE/logs/*.log | head -20

  3) 没有 NaN：
       grep -h "NaN\|nan" $HERE/logs/*.log
       应该无输出。若出现 NaN（ViT + fp16 偶发），
       把配置里 amp: true 改成 amp: false 重跑那一档。

  4) 显存够：
       grep -h "out of memory" $HERE/logs/*.log
       应该无输出。若 OOM，把 batch_size 从 32 降到 16（会改变对照，需说明）。

三个都跑完后，把每个 run 的 metrics.json + val_pred.npz + train.log 回传。

判据（fold-0，与历史同口径）：
  ≥0.805        → 有戏，立刻全量重训 + 纳入集成
  0.795~0.805   → 平庸，和 ConvNeXt-T 一个水平，不值得占 328MB
  <0.795        → ViT 这条路线到此为止
EOF
