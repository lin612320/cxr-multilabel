#!/bin/bash
# submit.sh — batch_20261026_a（全量数据重训 · 最终提交用）
#
# 4 个 run 一批跑完，约 60 分钟。
#
#   cd <仓库根>
#   bash experiments/batch_20261026_a/submit.sh
#
# 前置（本脚本会逐条检查，缺任何一条直接退出）：
#   1. src/train.py 支持 valid_official=true 的全量训练
#   2. weights/mocoxr_resnet50_r5w.pth 存在（f04 要用）
#   3. CXR_CACHE_320 里同时有 train 和 valid 的图（全量训练要读 valid.csv）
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
echo " 提交 $BATCH_ID （全量数据重训，$N 个 run）"
echo "   用途       : 最终提交用模型，不是验证实验"
echo "   训练集     : train.csv 全部（30,344 图，比 CV 折多 25%）"
echo "   监控集     : 官方 valid.csv（859 study）"
echo "   分区       : ${CXR_PARTITION:-Students}"
echo "   每作业资源 : ${CXR_CPUS:-4} CPU / ${CXR_MEM:-16G} / ${CXR_GRES:-gpu:A100:1} / 4:00:00"
echo "   并发上限   : ${CXR_CONCURRENCY:-1}"
echo "   python     : ${CXR_PYTHON:-python3}"
echo "=============================================================="

echo ""
echo "将执行："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  MM=$(grep -E '^model:'  "$f" | head -1 | awk '{print $2}')
  ME=$(grep -E '^epochs:' "$f" | head -1 | tr -dc '0-9')
  MV=$(grep -E '^valid_official:' "$f" | head -1 | awk '{print $2}')
  echo "  [$i] $(basename "$f" .yaml)   ($MM, e$ME, valid_official=$MV)"
  i=$((i + 1))
done

# ---- 前置 1：所有配置都必须是 valid_official: true
BAD=$(grep -L '^valid_official: true' "$HERE"/configs/*.yaml 2>/dev/null || true)
if [ -n "$BAD" ]; then
  echo "" >&2
  echo "[FAIL] 下列配置不是 valid_official: true —— 那就不是全量训练：" >&2
  echo "$BAD" | sed 's/^/  /' >&2
  exit 2
fi
echo ""
echo "✅ 全部 $N 个配置都是 valid_official: true（全量训练）"

# ---- 前置 2：train.py 必须支持官方验证模式
if ! grep -q "valid_official" "$REPO/src/dataset.py" 2>/dev/null; then
  echo "[FAIL] src/dataset.py 没有 valid_official 分支，无法全量训练" >&2; exit 2
fi
if ! grep -q "valid_official=True ：用官方 valid 做验证，训练集用全部 train" \
     "$REPO/src/dataset.py" 2>/dev/null; then
  echo "[WARN] dataset.py 里没找到预期的注释，代码可能变过，请人工确认 build_datasets 行为"
fi
echo "✅ dataset.py 支持 valid_official（train=全部 train.csv / valid=官方 valid.csv）"

# ---- 前置 3：f04 要的 MoCo 权重
if grep -l 'init_from' "$HERE"/configs/*.yaml >/dev/null 2>&1; then
  NEED=$(grep -h '^init_from:' "$HERE"/configs/*.yaml | awk '{print $2}' | sort -u)
  MISS=0
  for w in $NEED; do
    if [ ! -f "$REPO/$w" ]; then
      echo "[MISSING] $REPO/$w" >&2
      MISS=$((MISS + 1))
    fi
  done
  if [ "$MISS" -gt 0 ]; then
    cat >&2 <<EOF

[FAIL] 缺 $MISS 个 init_from 权重。f04 要用 MoCo-CXR ResNet50（90MB）。
       批次 D 跑过这个权重，正常情况下 weights/mocoxr_resnet50_r5w.pth 应该还在。
       若确实没了，按批次 D 作业单的方式重新转换：
         curl -L -o tmp/mocoxr/r5w.pth.tar https://storage.googleapis.com/moco-cxr/r5w-00001.pth.tar
         "\$CXR_PYTHON" scripts/convert_moco_weights.py --pt tmp/mocoxr/r5w.pth.tar
       如果下载不通，先只跑 f01/f02/f03（3 个模型 399MB 仍合规），f04 之后再补。
EOF
    exit 2
  fi
  echo "✅ init_from 权重齐全：$NEED"
fi

# ---- 前置 4：cache 里必须有 valid 的图
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
if [ ! -d "$CXR_CACHE_320" ]; then
  echo "[FAIL] 320 缓存不存在: $CXR_CACHE_320" >&2; exit 2
fi
NV=$(find "$CXR_CACHE_320" -path '*valid*' -name '*.npy' 2>/dev/null | wc -l)
if [ "$NV" -lt 1000 ]; then
  cat >&2 <<EOF

[FAIL] 320 缓存里 valid 的图只有 $NV 张（期望约 1,422）。
       全量训练要用官方 valid 做监控，缓存里没有 valid 就跑不起来。
       先按 PROJECT.md 的缓存构建流程补齐 valid 部分，再回来执行。
EOF
  exit 2
fi
echo "✅ 320 缓存含 valid 图 $NV 张（全量训练的监控集）"

echo ""
echo "切分文件 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)"
echo "期望     md5: bb6f3d283154c2aee6cf898dd9db33cd"
echo ""
echo "上次的 4 个 fold-0 模型在官方 valid 上的基线（如果还没跑，先跑这个）："
echo "  \$CXR_PYTHON src/eval_official_valid.py --cache-dir \$CXR_CACHE_320 \\"
echo "      --ckpt results/batch_20261018_a/08_convnext_t_320_e10_lr1e4_seed7/best.pth \\"
echo "             results/batch_20261025_a/b01_convnext_s_320_e10_s42/best.pth \\"
echo "             results/batch_20261020_a/01_rs_swin_t_320_e14_seed42/best.pth \\"
echo "             results/batch_20261024_a/02_resnet50_moco_resnet50_r5w_320_e10_s7/best.pth \\"
echo "      --out results/$BATCH_ID/baseline_official_valid.json"
echo ""

sbatch \
  --job-name="cxr26" \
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

启动后 3 分钟内确认：
  1) GPU        : grep -h "A100\|无可用 GPU" $HERE/logs/*.log | head
  2) 全量生效   : grep -h "train " $HERE/logs/*.log | head
                  必须看到 train 30,344 图（不是 24,283）
  3) 监控集正确 : grep -h "valid " $HERE/logs/*.log | head
                  必须看到 valid 1,422 图 / 859 study

⚠️ 第 2 条最关键：如果还是 24,283，说明 valid_official 没生效，立刻停下。

跑完后：
  bash experiments/batch_20261026_a/make_submission.sh
EOF
