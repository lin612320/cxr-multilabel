#!/bin/bash
# submit.sh — 批次 R（batch_20261027_b）：BioViL 初始化 × 蒸馏，两个杠杆叠加
#
#   cd <仓库根>
#   bash experiments/batch_20261027_b/submit.sh
#
# 4 个训练 run，约 100 分钟。
#
# 背景：2026-10-22 分别验证了两件事
#   BioViL-T 初始化：resnet50 0.7838 → 0.794989，**+0.0112**（同架构同种子同配方）
#   蒸馏进 student ：student 能到老师的 0.999 倍水平
# 从没把两者放一起。本批就是叠起来，外加两个必要的对照。
#
# ⚠️ 批次号是 batch_20261027_**b**。batch_20261027_a 是更早的 ViT-B 批次（v01-v03），不要动。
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
echo " 提交 $BATCH_ID · BioViL 初始化 + 蒸馏"
echo ""
echo "  O1 resnet50 + BioViL + 蒸馏  seed7    89.8MB"
echo "  O2 resnet50 + BioViL + 蒸馏  seed42   89.8MB   ← 种子稳健性"
echo "  O3 resnet50 + BioViL（不蒸馏）seed42  89.8MB   ← 隔离蒸馏贡献"
echo "  O4 densenet201 + 蒸馏        seed7    69.1MB   ← 小体积补位"
echo ""
echo "  老师统一为当前最优 4 成员集成 g04+i01+k01+n02 = 0.814540"
echo "  判据：O1/O2 ≥ 0.8050 算成功；≥ 0.8100 算突破"
echo "=============================================================="

FAIL=0

grep -q 'init_from' "$REPO/src/train.py" 2>/dev/null \
  && echo "✅ train.py 支持 init_from" \
  || { echo "[FAIL] train.py 没有 init_from" >&2; FAIL=1; }
grep -q 'def load_teachers' "$REPO/src/train.py" 2>/dev/null \
  && echo "✅ 蒸馏实现存在" \
  || { echo "[FAIL] train.py 没有 load_teachers" >&2; FAIL=1; }

# ---- BioViL 权重（复用 batch26b 的 prepare，幂等 + 版本校验）
echo ""
echo "准备 BioViL 权重："
bash "$REPO/experiments/batch_20261026_b/prepare_biovil.sh" || { echo "[FAIL] 权重准备失败，未提交" >&2; exit 2; }

# ---- 加载自检：用【真实的 10 类 resnet50】，这是 10-22 崩过一次的地方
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

# ---- 老师权重必须在（蒸馏要用）
echo ""
echo "4 个老师："
for t in \
  "results/batch_20261021_b/g04_densenet201_320_e10_s42_full/best.pth" \
  "results/batch_20261022_b/i01_effv2s_distill5_320_e10_s42_full/best.pth" \
  "results/batch_20261024_b/k01_convnext_t_320_e25_s7_full/best.pth" \
  "results/batch_20261026_b/n02_resnet50_biovil_320_e10_s7_full/best.pth" ; do
  if [ -f "$REPO/$t" ]; then echo "  ✅ $(basename "$(dirname "$t")")"
  else echo "  ❌ 缺失 $t" >&2; FAIL=1; fi
done

: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

N=$(ls "$HERE"/configs/*.yaml | wc -l)
if [ "$N" -ne 4 ]; then
  echo "[FAIL] 配置数应为 4，实际 $N —— 目录被污染，检查 $HERE/configs" >&2
  exit 2
fi

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"
echo "将执行（共 $N 个）："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  MM=$(grep -E '^model:' "$f" | head -1 | awk '{print $2}' || true)
  MS=$(grep -E '^seed:' "$f" | head -1 | awk '{print $2}' || true)
  MT=$(grep -cE '^  - results/' "$f" || true)
  echo "  [$i] $(basename "$f" .yaml)  ($MM, seed=$MS, teacher=$MT)"
  i=$((i + 1))
done

sbatch \
  --job-name="cxr27b" \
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
grep -h "init_from" \$LOGDIR/*.log -A4      # O1/O2/O3 必须 missing(骨干) = 无
grep -h "teacher:" \$LOGDIR/*.log | wc -l    # O1/O2/O4 各 4 个 = 12；O3 是 0
grep -h "Traceback\|RuntimeError\|FileNotFoundError" \$LOGDIR/*.log   # 必须无输出

============ 回传 ============
for r in results/$BATCH_ID/o0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/pack27b/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/pack27b/"\$n"/ 2>/dev/null
done
tar czf /tmp/batch27b_results.tar.gz -C /tmp/pack27b .

============ 判据（官方 valid，mean 聚合）============
  参照：resnet50+ImageNet = 0.783801；resnet50+BioViL = 0.794989
        densenet201 直训 = 0.798128；当前最优集成 = 0.814540

  O1/O2 ≥ 0.8050  ⇒ 两个杠杆叠加成功，89.8MB 能顶一个大成员
  O1/O2 ≥ 0.8100  ⇒ 突破，单模型接近集成
  O3（只有 BioViL）与 n02 相差应在 ±0.006 内
  O4 ≥ 0.8030     ⇒ 69.1MB 小成员可用

  线上换算：线上 = 官方valid × 100 − 4.0
EOF
