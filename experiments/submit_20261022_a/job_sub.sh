#!/bin/bash
# job_sub.sh — 出提交 CSV + 量延迟（4 成员方案，441.0MB）
#
# 2026-10-22 在 21 个模型上重搜出来的两个最优：
#   6 成员 g03+g04+i01+k01+k02+f03 = 0.814275（460.9MB）
#   4 成员 g04+i01+k01+n02         = 0.814540（342.1MB）← 含 BioViL-T，取这个
# n02 是 BioViL-T 初始化的 resnet50（官方 valid 0.794989，比 ImageNet 版 +0.0112）。
set -euo pipefail

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${BATCH_ID:?缺少 BATCH_ID}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"
PY="${CXR_PYTHON:-python3}"
OUT="$REPO/results/$BATCH_ID"
mkdir -p "$OUT"

CK=(
  "$REPO/results/batch_20261021_b/g04_densenet201_320_e10_s42_full/best.pth"
  "$REPO/results/batch_20261022_b/i01_effv2s_distill5_320_e10_s42_full/best.pth"
  "$REPO/results/batch_20261024_b/k01_convnext_t_320_e25_s7_full/best.pth"
  "$REPO/results/batch_20261026_b/n02_resnet50_biovil_320_e10_s7_full/best.pth"
)

echo "=============================================================="
echo "[sub] batch = $BATCH_ID"
echo "[sub] host  = $(hostname)"
echo "[sub] start = $(date '+%F %T')"
echo "[sub] 成员 $(for c in "${CK[@]}"; do basename "$(dirname "$c")"; done | tr '\n' ' ')"
nvidia-smi -L 2>/dev/null || echo "[sub] ⚠️ 无可用 GPU"
echo "=============================================================="

# ---- 1) 出提交 CSV
TC=()
if [ -f "$CXR_DATA/cxr_first/test.csv" ]; then
  TC=(--test-csv "$CXR_DATA/cxr_first/test.csv")
fi

"$PY" "$REPO/src/make_submission.py" \
  --ckpt "${CK[@]}" \
  --cache-dir "$CXR_CACHE_320" \
  --out "$OUT/sub_20261027_4ens.csv" \
  --agg mean \
  "${TC[@]}"

echo ""
wc -l "$OUT/sub_20261027_4ens.csv"
sha256sum "$OUT/sub_20261027_4ens.csv"

# ---- 2) 量延迟：full 与 draft 对比 + 成员数 4/2/1
echo ""
echo "=============================================================="
echo "[sub] 延迟测量（官方口径：读图到出结果，不含 batch）"
echo "=============================================================="
"$PY" "$REPO/scripts/bench_latency.py" \
  --ckpt "${CK[@]}" --data-dir "$CXR_DATA/cxr_first" \
  --n 40 --warmup 6 --modes full draft --nmodels 4 2 1 \
  2>&1 | tee "$OUT/bench4m.txt" || true

echo ""
echo "[sub] end = $(date '+%F %T')  exit=0"
