#!/bin/bash
# submit.sh — 批次 K（batch_20261021_b）：架构多样性补员
#
#   cd <仓库根>
#   bash experiments/batch_20261021_b/submit.sh
#
# 6 个训练 run，约 130 分钟（A100，--array %1 串行）
#
# 本批【不蒸馏、不做 MIL、不改 src/】，只换 backbone 家族。
# 现有 4 成员 = ConvNeXt-T / ConvNeXt-S / Swin-T(v1) / ResNet50-MoCo（线上 76.48）。
# 集成的上限卡在「成员太像」，不卡在 500MB：
#   1,062MB 的 31 模型池 = 0.8119，495MB 的 4 模型 = 0.8117，只差 0.0002。
# 所以本批补的是家族，不是数量。
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

export BATCH_DIR="$HERE"
export BATCH_ID

mkdir -p "$HERE/logs" "$REPO/results/$BATCH_ID"

echo "=============================================================="
echo " 提交 $BATCH_ID （6 个训练 run，约 130 分钟）"
echo ""
echo "  G1/G2  EfficientNetV2-S  e10 s7 / s42    77MB  ← 主投，全新家族"
echo "  G3/G4  DenseNet121/201   e10 s7 / s42    27/69MB"
echo "  G5/G6  Swin-V2-T         e14+rs / e10    105MB ← 与 f03 swin_t 配对"
echo ""
echo "  全部 valid_official: true ⇒ 只看官方 valid，fold-0 一律无意义"
echo "=============================================================="

FAIL=0

# ---- 1) 代码侧：_replace_head 必须覆盖这 4 个家族
for br in densenet efficientnet swin; do
  if grep -q "name.startswith(\"$br\")" "$REPO/src/train.py" 2>/dev/null; then
    echo "✅ _replace_head 支持 $br"
  else
    echo "[FAIL] _replace_head 没有 $br 分支" >&2
    FAIL=1
  fi
done

# ---- 2) 真的能把 4 个模型建出来并把 320 图跑通（pretrained=False，不下载）
echo ""
echo "构建 + 320 前向冒烟（约 30 秒）："
cd "$REPO"
"${CXR_PYTHON:-python3}" - <<'PY' || FAIL=1
import sys
sys.path.insert(0, ".")
import torch
from src.train import build_model
for n in ("efficientnet_v2_s", "densenet121", "densenet201", "swin_v2_t"):
    m = build_model(n, 10, False, size=320)
    m.eval()
    with torch.no_grad():
        y = m(torch.randn(1, 3, 320, 320))
    p = sum(x.numel() for x in m.parameters())
    print(f"  OK  {n:18s} {p/1e6:6.2f}M  {p*4/2**20:6.1f}MB  out={tuple(y.shape)}")
PY

# ---- 3) 预训练权重缓存（缺了每个 job 会死在下权重那一步）
echo ""
echo "预训练权重缓存："
CKPT="${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints"
MISSING=""
for m in efficientnet_v2_s densenet121 densenet201 swin_v2_t; do
  hit="$(ls "$CKPT/$m"-*.pth 2>/dev/null | head -1 || true)"
  if [ -n "$hit" ]; then
    echo "  ✅ $(basename "$hit")"
  else
    echo "  ⚠️ 未缓存：$m"
    MISSING="$MISSING $m"
  fi
done
if [ -n "$MISSING" ]; then
  echo ""
  echo "⚠️ 以下族没有预训练权重缓存：$MISSING"
  echo "   若计算节点无外网，6 个 job 都会在第一步下载失败。"
  echo "   先在能上网的节点预下载一次再提交："
  echo "     ${CXR_PYTHON:-python3} -c \"import torchvision.models as t; [getattr(t, n)(weights='DEFAULT') for n in ('efficientnet_v2_s','densenet121','densenet201','swin_v2_t')]\""
fi

# ---- 4) 数据侧
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"

N=$(ls "$HERE"/configs/*.yaml | wc -l)
echo ""
echo "将执行（共 $N 个）："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  # ⚠️ 每条 grep 后面必须跟 || true：配置里没有该键时 grep 返回 1，
  #    在 set -euo pipefail 下会让整个脚本静默退出（2026-10-20 就是这样没提交成）
  MM=$(grep -E '^model:' "$f" | head -1 | awk '{print $2}' || true)
  ME=$(grep -E '^epochs:' "$f" | head -1 | awk '{print $2}' || true)
  MS=$(grep -E '^seed:' "$f" | head -1 | awk '{print $2}' || true)
  MR=$(grep -E '^resample:' "$f" | head -1 | awk '{print $2}' || true)
  MV=$(grep -E '^valid_official:' "$f" | head -1 | awk '{print $2}' || true)
  echo "  [$i] $(basename "$f" .yaml)  ($MM, e=$ME, seed=$MS, rs=${MR:-无}, official=${MV:-无})"
  i=$((i + 1))
done

sbatch \
  --job-name="cxr21b" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --array="0-$((N - 1))%1" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh"

cat <<EOF

已提交。监控：squeue -u \$USER

============ 启动后 3 分钟内确认 ============
LOGDIR=$HERE/logs

# 6 个 log 都要出现这一行（少一个就是那个 job 秒退了）
grep -h "官方 valid" \$LOGDIR/*.log

# 必须无输出
grep -h "Traceback\|RuntimeError\|AssertionError\|ModuleNotFoundError" \$LOGDIR/*.log

============ 回传 ============
for r in results/$BATCH_ID/*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/pack21b/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/pack21b/"\$n"/ 2>/dev/null
done
tar czf /tmp/batch21b_results.tar.gz -C /tmp/pack21b .

============ 判据（官方 valid 859，不是 fold-0）============
  现有基线：4 模型集成 0.806587(max) / 0.808404(mean)  → 线上 76.48 / 约 76.66
  单模型门槛：官方 valid ≥ 0.790   （现有最强单模型 ConvNeXt-Small = 0.794371）
  相关性门槛：与现有 4 成员在官方 valid 上的 Pearson < 0.85
  两道都过才准进集成；之后 5/6/7 模型 + mean 聚合，必须 > 0.808404 才算真提升
  线上换算：线上 = 官方valid × 100 − 4.18

  ⚠️ 本批 6 个全是 valid_official: true，fold-0 数字一律无意义，不要拿来比。
EOF
