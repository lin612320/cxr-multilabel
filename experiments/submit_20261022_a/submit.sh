#!/bin/bash
# submit.sh — 出提交 CSV + 量延迟（约 15 分钟，不训练、不改 src/）
#
#   cd <仓库根>
#   bash experiments/submit_20261022_a/submit.sh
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
echo " $BATCH_ID · 4 成员提交包（342.1MB，含 BioViL-T）+ 延迟测量"
echo ""
echo "  g04 DenseNet201      69.1MB"
echo "  i01 EfficientNetV2   77.0MB  蒸馏"
echo "  k01 ConvNeXt-T      106.2MB  25 轮"
echo "  n02 ResNet-50+BioViL  89.8MB  ← 胸部基础模型，今天验证有效"
echo ""
echo "  官方 valid mean = 0.814540（当前线上 77.22 那版是 0.813258）"
echo "  342.1MB 就做到 0.81454，比 460.9MB 那版还高，且前向只有 4 次"
echo "=============================================================="

FAIL=0

echo ""
echo "4 个权重："
for t in \
  "results/batch_20261021_b/g04_densenet201_320_e10_s42_full/best.pth" \
  "results/batch_20261022_b/i01_effv2s_distill5_320_e10_s42_full/best.pth" \
  "results/batch_20261024_b/k01_convnext_t_320_e25_s7_full/best.pth" \
  "results/batch_20261026_b/n02_resnet50_biovil_320_e10_s7_full/best.pth" ; do
  if [ -f "$REPO/$t" ]; then
    echo "  ✅ $(du -h "$REPO/$t" | cut -f1)  $(basename "$(dirname "$t")")"
  else
    echo "  ❌ 缺失 $t" >&2
    FAIL=1
  fi
done

: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -f "$REPO/scripts/bench_latency.py" ] || { echo "[FAIL] 缺 bench_latency.py" >&2; FAIL=1; }
grep -q 'img.draft' "$REPO/scripts/bench_latency.py" 2>/dev/null \
  || { echo "[FAIL] bench_latency.py 没有 draft 分支" >&2; FAIL=1; }
[ -d "${CXR_DATA:-}/cxr_first" ] || { echo "[FAIL] \$CXR_DATA/cxr_first 不存在" >&2; FAIL=1; }

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

sbatch \
  --job-name="cxrsub22" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=0:40:00 \
  --output="$HERE/logs/%x_%A.log" \
  --export=ALL \
  "$HERE/job_sub.sh"

cat <<EOF

已提交。监控：squeue -u \$USER

============ 跑完要拿的两样 ============
RES=$REPO/results/$BATCH_ID

# 1) 提交文件
wc -l \$RES/sub_20261027_4ens.csv      # 必须 14141
sha256sum \$RES/sub_20261027_4ens.csv

# 2) 延迟读数（这次一定要拿到，上一批的 bench 没回来）
cat \$RES/bench4m.txt

============ 判据 ============
  CSV 必须 14,141 行
  延迟：看 draft 模式在成员数=4 时的 p90
    ≤100ms → 合规，可以放心交
    >100ms → 看成员数=2 和 1 的读数，反推能承受几个成员

  线上预估：0.814248 → 约 77.4（当前 77.22）

============ 回传 ============
tar czf /tmp/sub22_results.tar.gz -C \$RES .
EOF
