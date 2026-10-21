#!/bin/bash
# submit.sh — 出提交 CSV + 量延迟（不是训练，跑得快，约 10 分钟）
#
#   cd <仓库根>
#   bash experiments/submit_20261021_a/submit.sh
#
# 本批只做两件事，不训练、不改 src/：
#   1. 用 2026-10-21 搜出的最优 6 成员组合生成 submission.csv（mean 聚合）
#   2. 按官方口径（读图到出结果、不含 batch）量端到端单图延迟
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
echo " $BATCH_ID · 生成提交 CSV + 量延迟（约 10 分钟）"
echo ""
echo "  6 成员，合计 460.9MB（上限 500MB）"
echo "    g02 EfficientNetV2-S     77.0MB"
echo "    g03 DenseNet121          26.6MB"
echo "    g04 DenseNet201          69.1MB"
echo "    i01 EfficientNetV2 蒸馏  77.0MB"
echo "    f01 ConvNeXt-T          106.2MB"
echo "    f03 Swin-T              105.0MB"
echo ""
echo "  官方 valid 上 macro AUC = 0.813258（mean）"
echo "  当前线上提交          = 0.808404（mean）→ 线上 77.02"
echo "=============================================================="

FAIL=0

echo ""
echo "6 个权重："
for t in \
  "results/batch_20261021_b/g02_effv2s_320_e10_s42_full/best.pth" \
  "results/batch_20261021_b/g03_densenet121_320_e10_s7_full/best.pth" \
  "results/batch_20261021_b/g04_densenet201_320_e10_s42_full/best.pth" \
  "results/batch_20261022_b/i01_effv2s_distill5_320_e10_s42_full/best.pth" \
  "results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth" \
  "results/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth" ; do
  if [ -f "$REPO/$t" ]; then
    echo "  ✅ $(du -h "$REPO/$t" | cut -f1)  $(basename "$(dirname "$t")")"
  else
    echo "  ❌ 缺失 $t" >&2
    FAIL=1
  fi
done

: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }

[ -f "$REPO/scripts/bench_latency.py" ] || { echo "[FAIL] 缺 scripts/bench_latency.py" >&2; FAIL=1; }
[ -f "$REPO/src/make_submission.py" ] || { echo "[FAIL] 缺 src/make_submission.py" >&2; FAIL=1; }

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

sbatch \
  --job-name="cxrsub21" \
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

============ 跑完拿什么 ============
RES=$REPO/results/$BATCH_ID

# 1) 提交文件（这是要上传的东西）
wc -l \$RES/sub_20261021_6ens.csv      # 必须 14141

# 2) 延迟读数（晋级复现校验的硬门槛 100ms）
grep -A6 "端到端单图延迟" \$HERE/logs/*.log

# 3) 打包回传
tar czf /tmp/sub21_results.tar.gz -C \$RES .

============ 判据 ============
  CSV 必须 14,141 行（1,414 study × 10 类）
  延迟 p90 必须 ≤ 100ms（官方口径含读图，不含 batch）
  若超预算：先看换掉 f03(105MB) 或 f01(106MB) 之后的组合分数，
  组合表见 tmp/b22b_x/SEARCH_500MB.md
EOF
