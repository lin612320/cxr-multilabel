#!/bin/bash
# submit.sh — 批次 M（batch_20261023_a）：先测延迟，再蒸大 student
#
#   cd <仓库根>
#   bash experiments/batch_20261023_a/submit.sh
#
# 两件事分两个作业提交，理由不同：
#   作业1（bench_job.sh，约 15 分钟）：立刻回答「draft 能不能压进 100ms」。
#           这是当前唯一的阻塞项，不能等训练跑完才有答案。
#   作业2（job.sh 训练数组，约 140 分钟）：5 个蒸馏 run。
#           核心假设是「换更大容量的 student，单模型就能超过 6 成员集成」——
#           那样提交只需 1 次前向，延迟问题彻底消失。
#
# 不蒸馏涨分、不做 MIL、不改 src/。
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
echo " 提交 $BATCH_ID"
echo ""
echo "  作业1 · 延迟测量（约 15 分钟，先跑）"
echo "    6 成员 full/draft × 成员数 6/4/2/1"
echo "    4 成员（现在线上 77.02 那一版）是否也超 100ms"
echo ""
echo "  作业2 · 5 个蒸馏 run（约 140 分钟）"
echo "    j01 ConvNeXt-Small    188.7MB  ← 主投，容量是 i01 的 2.4 倍"
echo "    j02 EfficientNetV2    77.0MB   α=0.95"
echo "    j03 DenseNet201       69.1MB"
echo "    j04 ConvNeXt-T       106.2MB   α=0.95 seed7"
echo "    j05 Swin-T           105.0MB   ← Swin 能不能当 student"
echo ""
echo "  老师统一为 6 成员集成 g02+g03+g04+i01+f01+f03 = 0.813258"
echo "  目标：单个 student ≥ 0.8133（超过集成）→ 1 次前向就够"
echo "=============================================================="

FAIL=0

for br in densenet efficientnet convnext swin; do
  grep -q "name.startswith(\"$br\")" "$REPO/src/train.py" 2>/dev/null \
    && echo "✅ _replace_head 支持 $br" \
    || { echo "[FAIL] _replace_head 没有 $br 分支" >&2; FAIL=1; }
done
grep -q "def load_teachers" "$REPO/src/train.py" 2>/dev/null \
  && echo "✅ 蒸馏实现存在" \
  || { echo "[FAIL] train.py 没有 load_teachers" >&2; FAIL=1; }
grep -q 'img.draft' "$REPO/scripts/bench_latency.py" 2>/dev/null \
  && echo "✅ 延迟脚本含 draft 分支" \
  || { echo "[FAIL] bench_latency.py 没更新" >&2; FAIL=1; }

echo ""
echo "构建冒烟（约 30 秒）："
cd "$REPO"
"${CXR_PYTHON:-python3}" - <<'PY' || FAIL=1
import sys
sys.path.insert(0, ".")
import torch
from src.train import build_model
for n in ("convnext_small", "efficientnet_v2_s", "densenet201", "convnext_tiny", "swin_t"):
    m = build_model(n, 10, False, size=320)
    m.eval()
    with torch.no_grad():
        y = m(torch.randn(1, 3, 320, 320))
    p = sum(x.numel() for x in m.parameters())
    print(f"  OK  {n:18s} @320  {p/1e6:6.2f}M  {p*4/2**20:6.1f}MB  out={tuple(y.shape)}")
PY

echo ""
echo "6 个老师 + 4 个线上成员："
for t in \
  "results/batch_20261021_b/g02_effv2s_320_e10_s42_full/best.pth" \
  "results/batch_20261021_b/g03_densenet121_320_e10_s7_full/best.pth" \
  "results/batch_20261021_b/g04_densenet201_320_e10_s42_full/best.pth" \
  "results/batch_20261022_b/i01_effv2s_distill5_320_e10_s42_full/best.pth" \
  "results/batch_20261026_a/f01_convnext_t_320_e10_s7_full/best.pth" \
  "results/batch_20261026_a/f02_convnext_s_320_e10_s42_full/best.pth" \
  "results/batch_20261026_a/f03_swin_t_320_e14_s42_rs_full/best.pth" \
  "results/batch_20261026_a/f04_resnet50_moco_320_e10_s7_full/best.pth" ; do
  if [ -f "$REPO/$t" ]; then
    echo "  ✅ $(basename "$(dirname "$t")")"
  else
    echo "  ❌ 缺失 $t" >&2
    FAIL=1
  fi
done

: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }
[ -d "${CXR_DATA:-}/cxr_first" ] || { echo "[FAIL] \$CXR_DATA/cxr_first 不存在" >&2; FAIL=1; }

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"

N=$(ls "$HERE"/configs/*.yaml | wc -l)
echo ""
echo "训练数组（共 $N 个）："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  MM=$(grep -E '^model:' "$f" | head -1 | awk '{print $2}' || true)
  MA=$(grep -E '^distill_alpha:' "$f" | head -1 | awk '{print $2}' || true)
  MD=$(grep -cE '^  - results/' "$f" || true)
  echo "  [$i] $(basename "$f" .yaml)  ($MM, alpha=$MA, teacher=$MD)"
  i=$((i + 1))
done

echo ""
echo "============ 先提交延迟测量 ============"
JOB_BENCH=$(sbatch --parsable \
  --job-name="cxrbench" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=0:40:00 \
  --output="$HERE/logs/bench_%j.log" \
  --export=ALL \
  "$HERE/bench_job.sh")
echo "  bench job id = $JOB_BENCH"

echo ""
echo "============ 再提交训练数组（等 bench 结束就开工，不看成败）============"
JOB_TRAIN=$(sbatch --parsable \
  --job-name="cxr23a" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --array="0-$((N - 1))%1" \
  --dependency="afterany:$JOB_BENCH" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh")
echo "  train job id = $JOB_TRAIN"
echo ""
echo "  ⚠️ 依赖用的是 afterany 而不是 afterok："
echo "     bench 脚本在「没有任何合规方案」时会 exit 1（这是它该做的判断），"
echo "     若用 afterok，训练数组就会被永久卡住、白等 140 分钟。"
echo "     bench 的好坏由人看读数决定，不能让它当训练的闸门。"

cat <<EOF

已提交两个作业。监控：squeue -u \$USER
  bench $JOB_BENCH  → 约 15 分钟后出延迟读数
  train $JOB_TRAIN  → bench 成功后自动开始，约 140 分钟

============ 15 分钟后先看延迟（决定后续一切）============
RES=$REPO/results/$BATCH_ID
cat \$RES/bench6.txt
cat \$RES/bench4.txt

三个关键读数：
  1) full 的解码段是否远大于前向段  → 确认瓶颈在解码
  2) draft 在成员数=6 时 p90 是否 ≤ 100ms → 决定要不要减成员
  3) 成员数=1 的 p90 也超 100ms → 说明测法过严，结论要推翻

============ 训练跑完回传 ============
for r in results/$BATCH_ID/j0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/pack23a/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/pack23a/"\$n"/ 2>/dev/null
done
cp $REPO/results/$BATCH_ID/bench*.txt /tmp/pack23a/ 2>/dev/null || true
tar czf /tmp/batch23a_results.tar.gz -C /tmp/pack23a .

============ 判据（官方 valid，mean 聚合）============
  当前线上 0.808404（4 成员）→ 77.02
  6 成员集成 0.813258（461MB，但延迟 228ms 不合规）
  2 成员 i01+i04 0.811327（183MB，2 次前向）

  j01-j05 任一单独 ≥ 0.8133 ⇒ 提交只需 1 次前向，延迟问题彻底消失
  否则用「最大 student + 总分最高」的 2 成员组合，前向次数降到 2

  线上换算：线上 = 官方valid × 100 − 3.82
EOF
