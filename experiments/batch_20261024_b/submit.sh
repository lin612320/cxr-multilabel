#!/bin/bash
# submit.sh — 批次 N（batch_20261024_b）：训练轮数 10 → 25
#
#   cd <仓库根>
#   bash experiments/batch_20261024_b/submit.sh
#
# 4 个训练 run，约 3 小时 40 分（A100，串行）。
#
# 本批只动一个变量：epochs 10 → 25。其余（lr、wd、bs、warmup、增强、seed）
# 与各自 10 轮版本逐项相同，所以读数可以直接和 f01/g02/g04/f02 对照。
# 不改 src/、不蒸馏、不做 MIL、不新增缓存。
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
echo " 提交 $BATCH_ID （4 个训练 run，约 220 分钟）"
echo ""
echo "  唯一变量：epochs 10 → 25（cosine + warmup 代码里本来就有）"
echo ""
echo "    k01 ConvNeXt-T     106.2MB   对照 f01 mean=0.794103"
echo "    k02 EfficientNetV2  77.0MB   对照 g02 mean=0.797988"
echo "    k03 DenseNet201     69.1MB   对照 g04 mean=0.798128"
echo "    k04 ConvNeXt-S     188.7MB   对照 f02 mean=0.802889"
echo ""
echo "  判据：各自 mean ≥ 对照 + 0.005 算有效；k04 ≥ 0.8150 考虑单模型提交"
echo "=============================================================="

FAIL=0

# ---- 1) 确认 cosine 调度真的在代码里（不然「长训练」测的就不是 cosine 退火）
if grep -q 'np.cos(np.pi \* min(prog, 1.0))' "$REPO/src/train.py" 2>/dev/null; then
  echo "✅ lr 调度是 cosine + 线性 warmup"
else
  echo "[FAIL] src/train.py 里找不到 cosine 退火，本批的前提不成立" >&2
  FAIL=1
fi

# ---- 2) 确认每个配置的 epochs 真的是 25
echo ""
echo "配置检查："
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  E=$(grep -E '^epochs:' "$f" | head -1 | awk '{print $2}' || true)
  M=$(grep -E '^model:' "$f" | head -1 | awk '{print $2}' || true)
  W=$(grep -E '^warmup_epochs:' "$f" | head -1 | awk '{print $2}' || true)
  C=$(grep -E '^cache_dir:' "$f" | head -1 | awk '{print $2}' || true)
  I=$(grep -E '^size:' "$f" | head -1 | awk '{print $2}' || true)
  if [ "$E" != "25" ]; then
    echo "  [FAIL] $(basename "$f") 的 epochs=$E，应为 25" >&2
    FAIL=1
  else
    echo "  ✅ $(basename "$f" .yaml)  $M @$I e$E warmup=$W cache=$C"
  fi
done

# ---- 3) 构建冒烟（pretrained=False，不下载）
echo ""
echo "构建冒烟（约 25 秒）："
cd "$REPO"
"${CXR_PYTHON:-python3}" - <<'PY' || FAIL=1
import sys
sys.path.insert(0, ".")
import torch
from src.train import build_model
for n in ("convnext_tiny", "efficientnet_v2_s", "densenet201", "convnext_small"):
    m = build_model(n, 10, False, size=320)
    m.eval()
    with torch.no_grad():
        y = m(torch.randn(1, 3, 320, 320))
    p = sum(x.numel() for x in m.parameters())
    print(f"  OK  {n:18s} @320  {p/1e6:6.2f}M  {p*4/2**20:6.1f}MB  out={tuple(y.shape)}")
PY

# ---- 4) 对照用的 4 个权重必须在（判据要拿它们比）
echo ""
echo "对照权重（10 轮版本）："
for t in \
  "results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth" \
  "results/batch_20261021_b/g02_effv2s_320_e10_s42_full/best.pth" \
  "results/batch_20261021_b/g04_densenet201_320_e10_s42_full/best.pth" \
  "results/batch_20261026_a/f02_convnext_s_320_e10_s42_full/best.pth" ; do
  if [ -f "$REPO/$t" ]; then
    echo "  ✅ $(basename "$(dirname "$t")")"
  else
    echo "  ⚠️ 缺失 $t（不影响训练，只影响事后对照）"
  fi
done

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
  echo "  [$i] $(basename "$f" .yaml)"
  i=$((i + 1))
done

sbatch \
  --job-name="cxr24b" \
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

============ 启动后 5 分钟确认 ============
LOGDIR=$HERE/logs
grep -h "epoch 1/" \$LOGDIR/*.log          # 应出现 /25
grep -h "Traceback\|RuntimeError\|FileNotFoundError" \$LOGDIR/*.log   # 必须无输出

============ 关键观察：每个 epoch 的 val_macro_auc 曲线 ============
grep -h "val_macro_auc" \$LOGDIR/*.log
  # 这是本批最重要的信息：
  #   若曲线在 10 轮之后还在涨 → 长训练有效，后面所有实验都应该加长
  #   若 10 轮之后开始跌 → 判死，10 轮就是最优，把时间挪到别的方向
  #   若 20 轮后才创新高 → 说明我们要找的是「晚熟」，那下一批就是 40 轮

============ 回传 ============
for r in results/$BATCH_ID/*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/pack24b/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/pack24b/"\$n"/ 2>/dev/null
done
tar czf /tmp/batch24b_results.tar.gz -C /tmp/pack24b .

============ 判据（官方 valid，mean 聚合）============
  k01 ≥ 0.7991   （对照 f01 0.794103）
  k02 ≥ 0.8030   （对照 g02 0.797988）
  k03 ≥ 0.8031   （对照 g04 0.798128）
  k04 ≥ 0.8079   （对照 f02 0.802889）；≥ 0.8150 直接考虑单模型提交

  当前线上最好 77.22（6 成员，本地 0.8133）
  目标 79 → 本地需要 0.8300
  线上换算：线上 = 官方valid × 100 − 4.0
EOF
