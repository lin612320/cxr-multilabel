#!/bin/bash
# submit.sh — 批次 K（batch_20261101_a）：验证 α 扫描是否被泄漏污染
#
#   cd <仓库根>
#   bash experiments/batch_20261101_a/submit.sh
#
# 两个作业，Slurm 串行，合计约 41 分钟：
#   作业 1 cxr32 : 2 个训练 run（干净 teacher 的蒸馏），约 36 分钟
#   作业 2 cxrINF3: 官方 valid 上重评批次31 的三个 α，约 5 分钟
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

export BATCH_DIR="$HERE"
export BATCH_ID

mkdir -p "$HERE/logs" "$HERE/out" "$REPO/results/$BATCH_ID"

echo "=============================================================="
echo " 提交 $BATCH_ID —— 验证 α 扫描的泄漏"
echo ""
echo " 问题：批次31 的 α=0.85/0.90/0.95 在 fold-0 上给出"
echo "       0.8350 / 0.8389 / 0.8425，单调上升像大突破。"
echo "       但 teacher（f01~f04）是 valid_official 训的，训练集含 fold-0 验证集，"
echo "       student 学它的软标签再用 fold-0 评分 → 泄漏。"
echo ""
echo " 验证 1（训练）：f01/f02 换成 fold-0 训的 4 个模型当 teacher —— 完全干净"
echo "  验证 2（推理）：在官方 valid 上重评 d01/d02/d03/b02"
echo "=============================================================="

FAIL=0

if ! grep -q "def load_teachers" "$REPO/src/train.py" 2>/dev/null; then
  echo "[FAIL] train.py 没有 load_teachers" >&2; FAIL=1
else
  echo "✅ 蒸馏实现存在"
fi

echo ""
echo "验证 1 用的 4 个干净 teacher（都是 fold: 0 训的，没见过 fold-0 验证集）："
for t in \
  "results/batch_20261018_a/01_convnext_t_320_e10_lr1e4/best.pth" \
  "results/batch_20261018_a/08_convnext_t_320_e10_lr1e4_seed7/best.pth" \
  "results/batch_20261018_a/04_swin_t_320_e14_lr1e4/best.pth" \
  "results/batch_20261025_a/b01_convnext_s_320_e10_s42/best.pth" ; do
  if [ -f "$REPO/$t" ]; then
    echo "  ✅ $(du -h "$REPO/$t" | cut -f1)  $(basename $(dirname "$t"))"
  else
    echo "  ❌ 缺失  $t"; FAIL=1
  fi
done

echo ""
echo "验证 2 要评的权重（批次30/31 的蒸馏产物）："
for t in \
  "results/batch_20261030_a/b02_distill_cnx_t_a07_T2/best.pth" \
  "results/batch_20261031_a/d01_distill_a085_T2/best.pth" \
  "results/batch_20261031_a/d02_distill_a090_T2/best.pth" \
  "results/batch_20261031_a/d03_distill_a095_T2/best.pth" ; do
  if [ -f "$REPO/$t" ]; then
    echo "  ✅ $(du -h "$REPO/$t" | cut -f1)  $(basename $(dirname "$t"))"
  else
    echo "  ⚠️ 缺失（对应任务会被跳过）  $t"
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
echo "将执行："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  # 注意 || true：配置里没有该键时 grep 返回 1，
  # 在 set -euo pipefail 下会让脚本静默退出（批次31 踩过这个坑）
  MM=$(grep -E '^model:' "$f" | head -1 | awk '{print $2}' || true)
  MA=$(grep -E '^distill_alpha:' "$f" | head -1 | awk '{print $2}' || true)
  NT=$(grep -cE '^  - ' "$f" || true)
  echo "  [$i] $(basename "$f" .yaml)  ($MM, alpha=${MA:-无}, teacher=${NT:-0} 个)"
  i=$((i + 1))
done

# ================= 作业 1：训练 =================
echo ""
echo "----- 提交作业 1：$N 个训练 run -----"
export BATCH_DIR="$HERE"
export BATCH_ID

sbatch \
  --job-name="cxr32" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --array="0-$((N - 1))%1" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh"

# ================= 作业 2：官方 valid 重评 =================
echo ""
echo "----- 提交作业 2：官方 valid 上重评（纯推理）-----"
sbatch \
  --job-name="cxrINF3" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=1:00:00 \
  --output="$HERE/logs/%x_%A.log" \
  --export=ALL \
  --wrap="bash $HERE/run_verify.sh"

cat <<EOF

两个作业已提交。监控：squeue -u \$USER

============ 启动后确认 ============
LOGDIR=$HERE/logs

# 验证 1：teacher 必须是那 4 个 fold-0 模型
grep -h "teacher:" \$LOGDIR/*.log
    # 应看到 online 那 4 个：
    #   convnext_tiny@320 e10 val=0.7968024（old01）
    #   convnext_tiny@320 e10 val=0.8018552（old08）
    #   swin_t@320 e14  val=0.7976308（old04）
    #   convnext_small@320 e4 val=0.8012525（b01）
    # 如果看到 val=0.7885/0.7976/0.7889/0.7868 那 4 个，
    # 说明用的还是被污染的 teacher，立刻停下告诉我

# 验证 2：官方 valid 的分数
grep -h "macro_auc" \$LOGDIR/*INF3*.log

============ 回传 ============
for r in results/batch_20261101_a/*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/pack32/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/pack32/"\$n"/ 2>/dev/null
done
tar czf /tmp/batch32_results.tar.gz -C /tmp/pack32 .
cd $HERE/out && tar czf /tmp/batch_k_out.tar.gz .

============ 判读（最重要）============
  对照表：
    批次31 d03（污染 teacher, α=0.95）  fold-0 = 0.842486
    批次31 d02（污染 teacher, α=0.90）  fold-0 = 0.838930
    批次31 d01（污染 teacher, α=0.85）  fold-0 = 0.834994

  本批 f02（干净 teacher, α=0.95）的 fold-0：
    ≥ 0.83      → 趋势真实，批次31 可用
    0.81~0.83   → 泄漏占了一部分，需再判断
    ≈ 0.80      → 泄漏严重，批次31 的 0.8425 作废

注意：干净 teacher 是单模型（fold-0 上 0.7968~0.8019），
      污染 teacher 是 4 模型集成（官方 valid 0.8066）。
      两者 teacher 强度不同，所以 f02 天然会低一些 ——
      但**同强度对比**看的是「α 从 0.85 到 0.95 是否还涨」，
      而不是绝对值。若 f02 < f01，说明连 α 趋势都不成立。
EOF
