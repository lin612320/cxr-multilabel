#!/bin/bash
# submit.sh — 批次 L（batch_20261022_b）：分辨率多样性 + 蒸馏压缩
#
#   cd <仓库根>
#   bash experiments/batch_20261022_b/submit.sh
#
# 7 个训练 run，约 180 分钟（A100，--array %1 串行）
#
# 本批不蒸馏涨分、不做 MIL、不改 src/。两条独立的线：
#   A 组（h01-h03）：384 分辨率成员。改分辨率不增加参数量，
#                    是唯一「不占 500MB 预算」的多样性来源。
#   B 组（i01-i04）：把蒸馏当体积压缩器。4 个不同架构的 student 合计 278.9MB，
#                    目标是用 56% 的体积保住当前集成的分数。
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
echo " 提交 $BATCH_ID （7 个训练 run，约 180 分钟）"
echo ""
echo "  A 组 · 384 分辨率成员（参数量与 320 完全相同）"
echo "    h01 DenseNet121    @384  26.6MB  ← 正好能塞进剩余 52.9MB 预算"
echo "    h02 EfficientNetV2 @384  77.0MB"
echo "    h03 ConvNeXt-T     @384 106.2MB  ← 与 f01 同架构同种子，纯分辨率对照"
echo ""
echo "  B 组 · 蒸馏压缩（老师 = 最优 5 成员集成 0.812521）"
echo "    i01 EfficientNetV2 student  77.0MB"
echo "    i02 DenseNet201   student  69.1MB"
echo "    i03 DenseNet121   student  26.6MB  ← 压缩极限探针"
echo "    i04 ConvNeXt-T    student 106.2MB  ← 同架构对照"
echo "    四个学生合计 278.9MB（当前提交是 489.7MB）"
echo ""
echo "  全部 valid_official: true ⇒ 只看官方 valid，fold-0 一律无意义"
echo "=============================================================="

FAIL=0

# ---- 1) 代码侧
for br in densenet efficientnet convnext; do
  if grep -q "name.startswith(\"$br\")" "$REPO/src/train.py" 2>/dev/null; then
    echo "✅ _replace_head 支持 $br"
  else
    echo "[FAIL] _replace_head 没有 $br 分支" >&2
    FAIL=1
  fi
done
if grep -q "def load_teachers" "$REPO/src/train.py" 2>/dev/null; then
  echo "✅ 蒸馏实现存在"
else
  echo "[FAIL] train.py 没有 load_teachers" >&2
  FAIL=1
fi

# ---- 2) 构建 + 前向冒烟（两种分辨率都要过，pretrained=False 不下载）
echo ""
echo "构建 + 前向冒烟（约 40 秒）："
cd "$REPO"
"${CXR_PYTHON:-python3}" - <<'PY' || FAIL=1
import sys
sys.path.insert(0, ".")
import torch
from src.train import build_model
CASES = [("densenet121", 384), ("efficientnet_v2_s", 384), ("convnext_tiny", 384),
         ("densenet201", 320), ("convnext_tiny", 320)]
for n, s in CASES:
    m = build_model(n, 10, False, size=s)
    m.eval()
    with torch.no_grad():
        y = m(torch.randn(1, 3, s, s))
    p = sum(x.numel() for x in m.parameters())
    print(f"  OK  {n:18s} @{s}  {p/1e6:6.2f}M  {p*4/2**20:6.1f}MB  out={tuple(y.shape)}")
PY

# ---- 3) 数据侧：两档缓存都要在
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
: "${CXR_CACHE_384:?CXR_CACHE_384 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -d "$CXR_CACHE_384" ] || { echo "[FAIL] 384 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }

# ---- 4) B 组要用的 5 个 teacher 必须在
echo ""
echo "蒸馏要用的 5 个 teacher（= 官方 valid 上最优的 5 成员组合）："
for t in \
  "results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth" \
  "results/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth" \
  "results/batch_20261026_a/f04_resnet50_moco_320_e10_s7_full/best.pth" \
  "results/batch_20261021_b/g02_effv2s_320_e10_s42_full/best.pth" \
  "results/batch_20261021_b/g04_densenet201_320_e10_s42_full/best.pth" ; do
  if [ -f "$REPO/$t" ]; then
    echo "  ✅ $(du -h "$REPO/$t" | cut -f1)  $(basename "$(dirname "$t")")"
  else
    echo "  ❌ 缺失 $t" >&2
    FAIL=1
  fi
done

# ---- 5) 预训练权重缓存
echo ""
echo "预训练权重缓存："
CKPT="${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints"
for m in densenet121 densenet201 efficientnet_v2_s convnext_tiny; do
  hit="$(ls "$CKPT/$m"-*.pth 2>/dev/null | head -1 || true)"
  if [ -n "$hit" ]; then
    echo "  ✅ $(basename "$hit")"
  else
    echo "  ⚠️ 未缓存：$m（若节点无外网，相关 job 会死在下载）"
  fi
done

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"

N=$(ls "$HERE"/configs/*.yaml | wc -l)
echo ""
echo "将执行（共 $N 个）："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  # ⚠️ 每条 grep 后面必须跟 || true：配置里没有该键时 grep 返回 1，
  #    在 set -euo pipefail 下会让整个脚本静默退出
  MM=$(grep -E '^model:' "$f" | head -1 | awk '{print $2}' || true)
  MS=$(grep -E '^size:' "$f" | head -1 | awk '{print $2}' || true)
  ME=$(grep -E '^epochs:' "$f" | head -1 | awk '{print $2}' || true)
  MD=$(grep -cE '^  - results/' "$f" || true)
  echo "  [$i] $(basename "$f" .yaml)  ($MM @$MS, e=$ME, teacher=$MD)"
  i=$((i + 1))
done

sbatch \
  --job-name="cxr22b" \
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

============ 启动后 5 分钟内确认 ============
LOGDIR=$HERE/logs

# 每个 log 都必须有 cache_size（384 组的应该是 384）
grep -h "cache_size\|缓存" \$LOGDIR/*.log

# B 组四个 run 每个应打印 5 行 teacher
grep -h "teacher:" \$LOGDIR/*.log | wc -l     # 期望 20（4 run × 5 teacher）

# 必须无输出
grep -h "Traceback\|RuntimeError\|AssertionError\|ModuleNotFoundError\|FileNotFoundError" \$LOGDIR/*.log

============ 回传 ============
for r in results/$BATCH_ID/*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/pack22b/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/pack22b/"\$n"/ 2>/dev/null
done
tar czf /tmp/batch22b_results.tar.gz -C /tmp/pack22b .

============ 判据（官方 valid 859，不是 fold-0）============
  当前提交（4 模型 mean）= 0.808404 → 线上 77.02
  当前最优组合（f01+f03+f04+g02+g04，447.1MB）= 0.812521

  A 组：看「384 成员加进 447.1MB 组合后」是否 > 0.812521
        h03 vs f01 是纯分辨率对照（同架构同种子），两者的相关性也要看
  B 组：4 个 student 合计 278.9MB，mean 集成 > 0.808404 就算压缩方案成立
        i03（26.6MB）单独能到多少，是「压缩极限」这条线的读数

  线上换算：线上 = 官方valid × 100 − 3.82（按 77.02 那次的新折扣）
EOF
