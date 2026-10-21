#!/bin/bash
# submit.sh — 只测延迟（约 12 分钟），不训练、不出 CSV、不改 src/
#
#   cd <仓库根>
#   bash experiments/bench_20261021_a/submit.sh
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
echo " $BATCH_ID · 只测延迟（约 12 分钟）"
echo ""
echo "  背景：6 成员方案 p90 = 228.75ms，超 100ms 预算 2.3 倍"
echo "  原图平均 6.67 百万像素，怀疑瓶颈是「全解码再缩 320」"
echo ""
echo "  A) 6 成员：分阶段耗时 + full/draft 对比 + 成员数 6/4/2/1 边际成本"
echo "  B) 4 成员：确认现在线上 77.02 那一版是否也超预算"
echo "=============================================================="

FAIL=0
for t in \
  "results/batch_20261021_b/g02_effv2s_320_e10_s42_full/best.pth" \
  "results/batch_20261021_b/g03_densenet121_320_e10_s7_full/best.pth" \
  "results/batch_20261021_b/g04_densenet201_320_e10_s42_full/best.pth" \
  "results/batch_20261022_b/i01_effv2s_distill5_320_e10_s42_full/best.pth" \
  "results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth" \
  "results/batch_20261026_a/f02_convnext_s_320_e10_s42_full/best.pth" \
  "results/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth" \
  "results/batch_20261026_a/f04_resnet50_moco_320_e10_s7_full/best.pth" ; do
  [ -f "$REPO/$t" ] && echo "  ✅ $(basename "$(dirname "$t")")" || { echo "  ❌ 缺失 $t" >&2; FAIL=1; }
done

[ -f "$REPO/scripts/bench_latency.py" ] || { echo "[FAIL] 缺 bench_latency.py" >&2; FAIL=1; }
grep -q 'img.draft' "$REPO/scripts/bench_latency.py" \
  || { echo "[FAIL] bench_latency.py 里没有 draft 分支，代码没更新？" >&2; FAIL=1; }
[ -d "${CXR_DATA:-}/cxr_first" ] || { echo "[FAIL] \$CXR_DATA/cxr_first 不存在" >&2; FAIL=1; }

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

sbatch \
  --job-name="cxrbench" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=0:40:00 \
  --output="$HERE/logs/%x_%A.log" \
  --export=ALL \
  "$HERE/job.sh"

cat <<EOF

已提交。监控：squeue -u \$USER

============ 跑完要看的三个数 ============
RES=$REPO/results/$BATCH_ID

# 1) 时间花在哪一段（读文件 / 解码 / resize / 上卡 / 前向）
grep -A2 "mode=full"  \$RES/bench6.txt | head -20

# 2) draft 能不能进 100ms
grep -A2 "mode=draft" \$RES/bench6.txt | head -20

# 3) 现在线上那版 4 成员是否也超
grep -A2 "成员=4\|成员数" \$RES/bench4.txt | head -20

# 4) draft 对预测的影响（max |Δp| 必须远小于 0.02）
grep -A4 "draft 对预测的影响" \$RES/bench6.txt

============ 判据 ============
  draft 的 p90 ≤ 100ms 且在成员数=6 时就成立 → 把 draft 写进正式预处理，成员不减
  draft 仍超 → 按 p90 反推可承受的成员数，再回组合表挑分数最高的子集
  max |Δp| ≥ 0.02 → draft 不能用于推理，只能砍成员
  线上 4 成员也超 100ms → 这是既有风险，必须在最后一次提交前修掉

============ 回传 ============
tar czf /tmp/bench21_results.tar.gz -C \$RES .
EOF
