#!/bin/bash
# submit.sh — 批次 S（batch_20261028_b）：BioViL 回到原生分辨率 + 蒸馏
#
#   cd <仓库根>
#   bash experiments/batch_20261028_b/submit.sh
#
# 3 个训练 run，约 105 分钟。
#
# 动机：BioViL-T 是在 448×448 上训练的，我们一直用 320 喂它 —— 空间细节被削了
# 一半以上，而胸片病灶本来就小。@384 缓存两端都有，零成本。
#
# 同时验证「强家族（ConvNeXt-T）+ 蒸馏 + 384」能不能单独冲上 0.815。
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
echo " 提交 $BATCH_ID · BioViL 原生分辨率 + 蒸馏"
echo ""
echo "  Q1 resnet50 + BioViL @384             89.8MB   ← 对照 n02(@320)=0.794989"
echo "  Q2 resnet50 + BioViL @384 + 蒸馏      89.8MB"
echo "  Q4 convnext_t @384 + 蒸馏            106.2MB   ← 对照 j04(@320)=0.810713"
echo ""
echo "  判据：Q1 ≥0.8000 / Q2 ≥0.8100 / Q4 ≥0.8150"
echo "=============================================================="

FAIL=0

grep -q 'init_from' "$REPO/src/train.py" 2>/dev/null \
  && echo "✅ train.py 支持 init_from" || { echo "[FAIL] 无 init_from" >&2; FAIL=1; }
grep -q 'def load_teachers' "$REPO/src/train.py" 2>/dev/null \
  && echo "✅ 蒸馏实现存在" || { echo "[FAIL] 无 load_teachers" >&2; FAIL=1; }

echo ""
echo "准备 BioViL 权重："
bash "$REPO/experiments/batch_20261026_b/prepare_biovil.sh" \
  || { echo "[FAIL] BioViL 权重准备失败" >&2; exit 2; }

echo ""
echo "加载自检（真实 10 类模型）："
cd "$REPO"
"${CXR_PYTHON:-python3}" - <<'PY' || FAIL=1
import sys
sys.path.insert(0, ".")
import torch, torch.nn as nn, torchvision.models as tvm
st = torch.load("weights/biovil/biovil_t_resnet50.pth", map_location="cpu", weights_only=False)
sd = st.get("model", st)
ref = tvm.resnet50(weights=None); ref.fc = nn.Linear(2048, 10)
miss, unexp = ref.load_state_dict(sd, strict=False)
bm = [k for k in miss if not k.startswith("fc.")]
print(f"  {len(sd)} 键  missing(骨干)={bm or '无'}  unexpected={list(unexp) or '无'}")
if bm or list(unexp):
    raise SystemExit("[FAIL] 主干没对齐")
print("  ✅ BioViL 主干可完整装进 10 类 resnet50")
PY

echo ""
echo "4 个老师："
for t in \
  "results/batch_20261021_b/g04_densenet201_320_e10_s42_full/best.pth" \
  "results/batch_20261022_b/i01_effv2s_distill5_320_e10_s42_full/best.pth" \
  "results/batch_20261024_b/k01_convnext_t_320_e25_s7_full/best.pth" \
  "results/batch_20261026_b/n02_resnet50_biovil_320_e10_s7_full/best.pth" ; do
  [ -f "$REPO/$t" ] && echo "  ✅ $(basename "$(dirname "$t")")" \
    || { echo "  ❌ 缺失 $t" >&2; FAIL=1; }
done

# 384 缓存这次是必需的
: "${CXR_CACHE_384:?CXR_CACHE_384 未定义}"
[ -d "$CXR_CACHE_384" ] || { echo "[FAIL] 384 缓存不存在（这次全靠它）" >&2; FAIL=1; }
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

N=$(ls "$HERE"/configs/*.yaml | wc -l)
if [ "$N" -ne 3 ]; then
  echo "[FAIL] 配置数应为 3，实际 $N —— 目录被污染" >&2; exit 2
fi

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"
echo "将执行（共 $N 个）："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  MM=$(grep -E '^model:' "$f" | head -1 | awk '{print $2}' || true)
  MS=$(grep -E '^size:' "$f" | head -1 | awk '{print $2}' || true)
  MT=$(grep -cE '^  - results/' "$f" || true)
  echo "  [$i] $(basename "$f" .yaml)  ($MM @$MS, teacher=$MT)"
  i=$((i + 1))
done

sbatch \
  --job-name="cxr28b" \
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
grep -h "cache_size" \$LOGDIR/*.log      # 必须是 384
grep -h "init_from" \$LOGDIR/*.log -A4   # Q1/Q2 必须 missing(骨干) = 无
grep -h "teacher:" \$LOGDIR/*.log | wc -l   # 期望 8（Q2/Q4 各 4 个）
grep -h "Traceback\|RuntimeError\|FileNotFoundError" \$LOGDIR/*.log   # 必须无输出

============ 回传 ============
for r in results/$BATCH_ID/q0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/pack28b/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/pack28b/"\$n"/ 2>/dev/null
done
tar czf /tmp/batch28b_results.tar.gz -C /tmp/pack28b .

============ 判据（官方 valid，mean 聚合）============
  参照：n02  resnet50+BioViL @320 = 0.794989
        j04  convnext_t+蒸馏 @320 = 0.810713
        当前最优集成            = 0.814540

  Q1 ≥ 0.8000 ⇒ 分辨率对胸部预训练模型确实关键（+0.005 以上）
  Q2 ≥ 0.8100 ⇒ 89.8MB 逼近 342MB 集成
  Q4 ≥ 0.8150 ⇒ 突破，106.2MB 单模型可顶替整个集成

  线上换算：线上 = 官方valid × 100 − 4.154
EOF
