#!/bin/bash
# submit.sh — 批次 O（batch_20261025_b）：官方训练集自监督预训练 → 微调
#
#   cd <仓库根>
#   bash experiments/batch_20261025_b/submit.sh
#
# 两个作业，链式依赖：
#   作业1 SSL 预训练（convnext_t @224，100 epoch，3.5 小时上限）
#   作业2 微调数组（2 个 run，各约 18 分钟），挂在作业1后面
#
# 依赖用 afterany 而不是 afterok：SSL 到时间上限会 exit 0 并保存【部分】骨干，
# 但万一它因为别的原因非零退出，微调数组仍应该跑（用部分骨干比不跑强）。
# 真正的门在 m01/m02 日志里的 init_from 那几行：missing(骨干) 为空才说明键名对上。
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

export BATCH_DIR="$HERE"
export BATCH_ID

mkdir -p "$HERE/logs" "$REPO/results/$BATCH_ID" "$REPO/results/ssl"

echo "=============================================================="
echo " 提交 $BATCH_ID · 官方训练集自监督（SimCLR）→ 微调"
echo ""
echo "  作业1 SSL：convnext_t @224，100 epoch，约 3.5 小时"
echo "        30,344 张图全部参与，不使用任何标签"
echo "        规则依据：答疑 #22「仅在官方训练数据上做自监督预训练允许」"
echo ""
echo "  作业2 微调：m01 (seed7) / m02 (seed42)，各约 18 分钟"
echo "        对照 f01 = ImageNet 初始化，mean 0.794103"
echo "        判据：mean ≥ 0.7991"
echo "=============================================================="

FAIL=0

[ -f "$REPO/src/ssl_pretrain.py" ] && echo "✅ ssl_pretrain.py 存在" \
  || { echo "[FAIL] 缺 src/ssl_pretrain.py" >&2; FAIL=1; }
grep -q 'def nt_xent' "$REPO/src/ssl_pretrain.py" 2>/dev/null \
  && echo "✅ SimCLR 损失实现存在" \
  || { echo "[FAIL] ssl_pretrain.py 没有 nt_xent" >&2; FAIL=1; }
grep -q 'init_from' "$REPO/src/train.py" 2>/dev/null \
  && echo "✅ train.py 支持 init_from" \
  || { echo "[FAIL] train.py 没有 init_from，微调加载不了 SSL 骨干" >&2; FAIL=1; }
# 断点续训与「到上限也要存骨干」这两条必须有，否则 4 小时 MaxWall 会把训练杀掉
grep -q 'resume.pth' "$REPO/src/ssl_pretrain.py" 2>/dev/null \
  && echo "✅ SSL 有断点续训" \
  || { echo "[FAIL] ssl_pretrain.py 没有断点续训" >&2; FAIL=1; }
grep -q 'ssl": True, "partial": True' "$REPO/src/ssl_pretrain.py" 2>/dev/null \
  && echo "✅ SSL 到上限会保存部分骨干" \
  || { echo "[FAIL] SSL 到 max-hours 时不存骨干，微调会断链" >&2; FAIL=1; }

: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }

# ---- 6) 损失函数的 fp16 自检
# 2026-10-22 连续崩了两次：
#   第一次：nt_xent 直接对 half 张量 fill_diagonal_(-1e9)，fp16 溢出
#   第二次：只加了 .float()，但调用点在 autocast 里，matmul 又被降回 fp16
# 所以自检必须在 **autocast 上下文内** 跑，否则测不到真实路径。
echo ""
echo "nt_xent 的 fp16 自检（在 autocast 上下文内，模拟真实调用）："
cd "$REPO"
"${CXR_PYTHON:-python3}" - <<'PY' || FAIL=1
import sys
sys.path.insert(0, ".")
import torch
from src.ssl_pretrain import nt_xent
try:
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        loss = nt_xent(torch.randn(6, 16), torch.randn(6, 16), 0.2)
    assert torch.isfinite(loss), "loss 不是有限值"
    assert loss.dtype == torch.float32, f"loss dtype 应为 fp32，实际 {loss.dtype}"
    print(f"  ✅ autocast 内不溢出，loss={loss.item():.4f}（内部已关 autocast 转 fp32）")
except Exception as e:
    print(f"  [FAIL] autocast 内仍然出错：{type(e).__name__}: {e}")
    raise SystemExit(1)
PY

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

N=$(ls "$HERE"/configs/*.yaml | wc -l)

echo ""
echo "============ 作业1：SSL 预训练 ============"
JOB_SSL=$(sbatch --parsable \
  --job-name="cxrssl" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --output="$HERE/logs/ssl_%j.log" \
  --export=ALL \
  "$HERE/job_ssl.sh")
echo "  SSL job id = $JOB_SSL"

echo ""
echo "============ 作业2：微调数组（$N 个）============"
JOB_FT=$(sbatch --parsable \
  --job-name="cxr25b" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --array="0-$((N - 1))%1" \
  --dependency="afterany:$JOB_SSL" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh")
echo "  微调 job id = $JOB_FT"

cat <<EOF

已提交。监控：squeue -u \$USER
  SSL  $JOB_SSL  → 约 3.5 小时
  微调 $JOB_FT  → SSL 结束后自动开始，2 个 run 约 40 分钟

============ SSL 起来后 5 分钟确认 ============
LOGDIR=$HERE/logs
grep -h "train 图数" \$LOGDIR/ssl_*.log        # 必须是 30,344
grep -h "loss=" \$LOGDIR/ssl_*.log | head -3    # loss 应随 epoch 下降
grep -h "Traceback\|RuntimeError\|CUDA out of memory" \$LOGDIR/ssl_*.log

  ⚠️ 若报 OOM：把 job_ssl.sh 里 --batch-size 96 降到 64 再重提（这是唯一允许改的参数）

============ 间隔一天再续训（如果没跑够 100 epoch）============
# 断点会自动续训，直接再交一次即可：结果目录下 *.resume.pth 存在就会接着跑
bash experiments/batch_20261025_b/submit.sh

============ 微调跑完回传 ============
for r in results/$BATCH_ID/m0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/pack25b/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/pack25b/"\$n"/ 2>/dev/null
done
cp $HERE/logs/ssl_*.log /tmp/pack25b/ 2>/dev/null || true
tar czf /tmp/batch25b_results.tar.gz -C /tmp/pack25b .

============ 判据 ============
  微调日志里先看 init_from 那四行：
    missing(骨干) 必须是「无」——不是「无」说明键名没对上，本批结论无效
  然后看分数：
    m01/m02 的 mean ≥ 0.7991（f01 0.794103 + 0.005）⇒ SSL 这条杠杆成立
    ≥ 0.805 ⇒ 值得把 SSL 骨干铺到 EffNetV2 / ConvNeXt-S，再进集成

  当前线上 77.22；本地天花板 0.8144；目标 79 需要本地 0.8300
EOF
