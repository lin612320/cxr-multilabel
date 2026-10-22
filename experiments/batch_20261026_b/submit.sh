#!/bin/bash
# submit.sh — 批次 Q（batch_20261026_b）：BioViL-T 胸部预训练 vs ImageNet
#
#   cd <仓库根>
#   bash experiments/batch_20261026_b/submit.sh
#
# 2 个训练 run，约 45 分钟。唯一变量是初始化：
#   N1 ResNet-50 + ImageNet       （对照）
#   N2 ResNet-50 + BioViL-T 胸部  （实验组）
#
# 提交前会自动准备权重（下载 + sha256 校验 + 转换），幂等，已存在就跳过。
#
# ⚠️ 注意批次号：这是 batch_20261026_**b**。
#    batch_20261026_a 是更早训练 f01–f04（线上 76.48 那 4 个成员）的老批次，
#    目录里已经有一套完整配置，不要动它。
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
echo " 提交 $BATCH_ID · BioViL-T 胸部预训练 vs ImageNet"
echo ""
echo "  N1 ResNet-50 + ImageNet        对照"
echo "  N2 ResNet-50 + BioViL-T 胸部   实验组"
echo ""
echo "  唯一变量是初始化。参照 f04（resnet50 + MoCo-CXR）= mean 0.787605"
echo "  判据：N2 − N1 ≥ 0.008"
echo "=============================================================="

FAIL=0

grep -q 'init_from' "$REPO/src/train.py" 2>/dev/null \
  && echo "✅ train.py 支持 init_from" \
  || { echo "[FAIL] train.py 没有 init_from" >&2; FAIL=1; }
[ -f "$REPO/scripts/convert_biovil_weights.py" ] \
  && echo "✅ 转换脚本存在" \
  || { echo "[FAIL] 缺 scripts/convert_biovil_weights.py" >&2; FAIL=1; }

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

# ---- 准备 BioViL-T 权重（幂等）
echo ""
echo "准备 BioViL-T 权重："
bash "$HERE/prepare_biovil.sh" || { echo "[FAIL] 权重准备失败，未提交" >&2; exit 2; }

OUT="$REPO/weights/biovil/biovil_t_resnet50.pth"
[ -f "$OUT" ] || { echo "[FAIL] 转换后的权重不存在" >&2; exit 2; }

# ---- 加载自检：必须用【真实的 10 类模型】，不能用 1000 类参考模型
# 2026-10-22 的教训：BioViL 自带 1000 类 fc，若自检用 tvm.resnet50()（1000 类）
# 会显示"完全对齐"，而真实训练模型是 10 类，load_state_dict 因形状不符崩在集群上。
# 自检的模型必须和 train.py 实际构造的一模一样。
echo ""
echo "加载自检（用真实的 10 类模型）："
cd "$REPO"
"${CXR_PYTHON:-python3}" - <<'PY' || FAIL=1
import sys
sys.path.insert(0, ".")
import torch
import torch.nn as nn
import torchvision.models as tvm
st = torch.load("weights/biovil/biovil_t_resnet50.pth", map_location="cpu", weights_only=False)
sd = st.get("model", st)
ref = tvm.resnet50(weights=None)
ref.fc = nn.Linear(2048, 10)                 # ← 与 train.py 的 10 类分类头一致
miss, unexp = ref.load_state_dict(sd, strict=False)
bone_miss = [k for k in miss if not k.startswith("fc.")]
n = len(ref.state_dict())
print(f"  覆盖 {n - len(miss)}/{n} 键")
print(f"  missing(骨干) = {bone_miss or '无'}")
print(f"  unexpected    = {list(unexp) or '无'}")
if bone_miss or list(unexp):
    raise SystemExit("[FAIL] 主干没对齐")
print("  ✅ BioViL-T 主干可以完整装进 10 类 resnet50（只有 fc.* 是新建的）")
PY

: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"

N=$(ls "$HERE"/configs/*.yaml | wc -l)
echo ""
echo "将执行（共 $N 个，只应有两个 n0*）："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  MM=$(grep -E '^model:' "$f" | head -1 | awk '{print $2}' || true)
  MI=$(grep -E '^init_from:' "$f" | head -1 | awk '{print $2}' || true)
  echo "  [$i] $(basename "$f" .yaml)  ($MM, init_from=${MI:-未设置})"
  i=$((i + 1))
done
if [ "$N" -ne 2 ]; then
  echo "[FAIL] 配置数应为 2，实际 $N —— 目录被污染了，检查 $HERE/configs" >&2
  exit 2
fi

sbatch \
  --job-name="cxr26b" \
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
# N2 的日志里必须有这四行，且 missing(骨干) = 无
grep -h "init_from" \$LOGDIR/*.log -A4
grep -h "Traceback\|RuntimeError\|FileNotFoundError" \$LOGDIR/*.log   # 必须无输出

============ 回传 ============
for r in results/$BATCH_ID/n0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/pack26b/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/pack26b/"\$n"/ 2>/dev/null
done
tar czf /tmp/batch26b_results.tar.gz -C /tmp/pack26b .

============ 判据（官方 valid，mean 聚合）============
  N2 − N1 ≥ 0.008  ⇒ BioViL-T 成立，值得铺到 ConvNeXt / EffNetV2
  N2 − N1 在 0 ~ 0.008  ⇒ 增益太小，和 MoCo-CXR 一个量级
  N2 < N1  ⇒ 这条路判死

  参照：f04 resnet50+MoCo-CXR = 0.787605；当前最优集成 0.8146
  线上换算：线上 = 官方valid × 100 − 4.0
EOF
