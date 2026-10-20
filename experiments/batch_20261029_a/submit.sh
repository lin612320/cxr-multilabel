#!/bin/bash
# submit.sh — 批次 H（batch_20261029_a）：mean 聚合提交 + TTA 验证
#
#   cd <仓库根>
#   bash experiments/batch_20261029_a/submit.sh
#
# 全部是推理任务，不训练、不改权重。单作业约 30 分钟。
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

export BATCH_DIR="$HERE"
export BATCH_ID

mkdir -p "$HERE/logs" "$HERE/out"

echo "=============================================================="
echo " 提交 $BATCH_ID （mean 聚合提交 + TTA 验证，纯推理）"
echo "   任务 1 : 用 4 个全量模型 + mean 聚合出提交 CSV"
echo "   任务 2~4: 在 3 个 fold-0 模型上跑 TTA（none / 3 视图 / 5 视图）"
echo "   不需要训练，不改任何权重"
echo "=============================================================="

# ---- 前置 1：代码必须是最新的
if ! grep -q "def rotate" "$REPO/src/eval_tta.py" 2>/dev/null; then
  cat >&2 <<'EOF'

[FAIL] src/eval_tta.py 不存在或不是最新版。
       先在服务器 git pull，并确认：
         grep -c "def rotate" src/eval_tta.py       # 必须 >= 1
         grep -c "make_views" src/eval_tta.py       # 必须 >= 2
         grep -c "agg" src/make_submission.py       # 必须 >= 2
EOF
  exit 2
fi
echo "✅ src/eval_tta.py 存在"

# ---- 前置 2：make_submission 必须支持 --agg
if ! grep -q '"--agg"' "$REPO/src/make_submission.py" 2>/dev/null; then
  echo "[FAIL] src/make_submission.py 不支持 --agg，无法出 mean 聚合的提交" >&2
  exit 2
fi
echo "✅ make_submission.py 支持 --agg"

# ---- 前置 3：缓存与切分
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; exit 2; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在: $CXR_SPLIT" >&2; exit 2; }
echo "✅ 缓存与切分文件都在"

# ---- 前置 4：列出要用的权重，缺哪个提前说清楚
echo ""
echo "将使用的权重："
for c in \
  "results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth" \
  "results/batch_20261026_a/f02_convnext_s_320_e10_s42_full/best.pth" \
  "results/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth" \
  "results/batch_20261026_a/f04_resnet50_moco_320_e10_s7_full/best.pth" \
  "results/batch_20261018_a/01_convnext_t_320_e10_lr1e4/best.pth" \
  "results/batch_20261018_a/08_convnext_t_320_e10_lr1e4_seed7/best.pth" \
  "results/batch_20261025_a/b01_convnext_s_320_e10_s42/best.pth" ; do
  if [ -f "$REPO/$c" ]; then
    echo "  ✅ $(du -h "$REPO/$c" | cut -f1)  $c"
  else
    echo "  ❌ 缺失  $c"
  fi
done

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"
echo ""
echo "说明：TTA 的 3 个模型用 fold-0 口径（3,703 study，噪声 ±0.005），"
echo "      不用官方 valid（只有 859 study，测不出 0.005 量级的差异）。"

sbatch \
  --job-name="cxrH" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=1:00:00 \
  --output="$HERE/logs/%x_%A.log" \
  --export=ALL \
  --wrap="bash $HERE/run_all.sh"

cat <<EOF

已提交。监控：squeue -u \$USER

跑完后把整个 out/ 目录回传：
  cd $HERE/out && tar czf /tmp/batch_h_out.tar.gz .
产物：
  sub_20261020_mean.csv      ← mean 聚合的提交文件（14,141 行）
  tta_old01_cnxT_s42.json    ← TTA 结果
  tta_old08_cnxT_s7.json
  tta_b01_cnxS_s42.json

判据：
  · 3 个模型的「3 视图 vs 无 TTA」全部为正 → TTA 有效
  · 只有 1~2 个为正 → 看逐类变化再定
  · 全为负 → TTA 放弃

⚠️ 端到端延迟要看日志里的「额外视图 X ms/图」。
   T4 上是 A100 的 1/8~1/10，据此估算 3 视图能否压进 100ms。
EOF
