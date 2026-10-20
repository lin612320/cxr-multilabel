#!/bin/bash
# submit.sh — 批次 J（batch_20261031_a）：α 扫描 + MIL 重跑
#
#   cd <仓库根>
#   bash experiments/batch_20261031_a/submit.sh
#
# 5 个训练 run，约 100 分钟。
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
echo " 提交 $BATCH_ID （5 个训练 run，约 100 分钟）"
echo ""
echo "  D 组 · α 扫描（蒸馏）"
echo "    d01 α=0.85   ← 最可能的最优点"
echo "    d02 α=0.90"
echo "    d03 α=0.95   （探边界）"
echo ""
echo "  E 组 · MIL 重跑（上次因变量顺序 bug 秒退）"
echo "    e01 ConvNeXt-T     + MIL(mean, 16 study/batch)"
echo "    e02 ConvNeXt-Small + MIL"
echo ""
echo "  参照：批次30 的 α=0.5 → 0.810656，α=0.7 → 0.824815（历史最高）"
echo "=============================================================="

FAIL=0

if ! grep -q "def load_teachers" "$REPO/src/train.py" 2>/dev/null; then
  echo "[FAIL] train.py 没有 load_teachers" >&2; FAIL=1
else
  echo "✅ 蒸馏实现存在"
fi

if ! grep -q "class StudyBatchSampler" "$REPO/src/train.py" 2>/dev/null; then
  echo "[FAIL] train.py 没有 StudyBatchSampler" >&2; FAIL=1
else
  echo "✅ MIL 实现存在"
fi

# ---- 关键：上次 c01/c02 秒退的那个 bug 必须已修
if grep -q "if mil_on and (mixup_alpha > 0" "$REPO/src/train.py" 2>/dev/null; then
  cat >&2 <<'EOF'

[FAIL] src/train.py 里还有 `if mil_on and (mixup_alpha > 0 ...)` ——
       这是批次30 让 c01/c02 秒退的原始写法：mixup_alpha 在那行之后才赋值，
       会抛 UnboundLocalError: cannot access local variable 'mixup_alpha'。

       修好的写法是从 cfg 直接取：
         if mil_on and (float(cfg.get("mixup", 0.0) or 0.0) > 0 ...

       确认：
         grep -n "mil_on and" src/train.py
       不应出现裸的 mixup_alpha / cutmix_alpha
EOF
  FAIL=1
else
  echo "✅ MIL 的变量顺序 bug 已修（不再裸引用 mixup_alpha）"
fi

# ---- 4 个 teacher 必须在
echo ""
echo "蒸馏要用的 4 个 teacher："
for t in \
  "results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth" \
  "results/batch_20261026_a/f02_convnext_s_320_e10_s42_full/best.pth" \
  "results/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth" \
  "results/batch_20261026_a/f04_resnet50_moco_320_e10_s7_full/best.pth" ; do
  if [ -f "$REPO/$t" ]; then
    echo "  ✅ $(du -h "$REPO/$t" | cut -f1)"
  else
    echo "  ❌ 缺失 $t"; FAIL=1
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
  # ⚠️ 每条 grep 后面必须跟 || true：配置里没有该键时 grep 返回 1，
  #    在 set -euo pipefail 下会让整个脚本静默退出（2026-10-20 就是这样没提交成）
  MM=$(grep -E '^model:' "$f" | head -1 | awk '{print $2}' || true)
  MA=$(grep -E '^distill_alpha:' "$f" | head -1 | awk '{print $2}' || true)
  MMIL=$(grep -E '^mil:' "$f" | head -1 | awk '{print $2}' || true)
  echo "  [$i] $(basename "$f" .yaml)  ($MM, alpha=${MA:-无}, mil=${MMIL:-无})"
  i=$((i + 1))
done

sbatch \
  --job-name="cxr31" \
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

# 1) 蒸馏三个档位都起来了
grep -h "知识蒸馏" \$LOGDIR/*.log
    # d01/d02/d03 各一行，alpha 分别是 0.85 / 0.9 / 0.95

grep -h "teacher:" \$LOGDIR/*.log | wc -l
    # 应为 12（3 个 run × 4 个 teacher）

# 2) MIL 这次必须过掉上次崩的那一行
grep -h "study-level MIL" \$LOGDIR/*.log
    # e01/e02 各应有输出。如果没有，说明还是在那个位置崩了

grep -h "聚合方式=" \$LOGDIR/*.log
    # 应为 mean

grep -h "UnboundLocalError\|Traceback" \$LOGDIR/*.log
    # 必须无输出

============ 回传 ============
for r in results/batch_20261031_a/*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/pack31/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/pack31/"\$n"/ 2>/dev/null
done
tar czf /tmp/batch31_results.tar.gz -C /tmp/pack31 .

============ 判据（fold-0）============
  d01/d02/d03  ≥ 0.824815（批次30 的 α=0.7）才算继续往上
  e01          ≥ 0.8018
  e02          ≥ 0.8063
  参照：此前历史最高单模型是 ConvNeXt-Small@384 的 0.803354
EOF
