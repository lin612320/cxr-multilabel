#!/bin/bash
# submit.sh — 批次 F（batch_20261102_a）：增强 × EMA 的配对 A/B
#
#   cd <仓库根>
#   bash experiments/batch_20261102_a/submit.sh
#
# 5 个训练 run，约 130 分钟（A100，ConvNeXt-Tiny @320，fold-0）。
#
# ============ 这一批要回答的一句话 ============
#   我们卡在 0.81 的原因，是「正则不足导致 epoch 4~7 见顶后一路记忆化」吗？
#
# ============ 为什么这五条 ============
#   f01  基线（历史行为，全关）
#   f02  + hflip 0.5                 ← 三方外部评审都说这是最便宜的确凿遗漏
#   f03  + hflip + RRC + Cutout      ← "强增强"整包
#   f04  + EMA 0.999                 ← 只动权重平均，不掺增强
#   f05  + hflip + EMA               ← 最可能要拿去出货的组合
#
# ============ 为什么用 fold-0 而不是官方 859 ============
#   859 条、最弱类只有 24 个正例 ⇒ 单模型 macro-AUC 噪声约 ±0.007。
#   我们过去把 |Δ|≤0.005 判成"无效"，其实只是"这套尺子测不出来"。
#   fold-0 有 3,703 study（4.3 倍）。判据只看 f0x 与 f01 的**差**，不看绝对值。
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
echo " 提交 $BATCH_ID · 增强 × EMA 配对 A/B（fold-0 判据）"
echo ""
echo "  f01 基线            全关（历史行为）"
echo "  f02 hflip 0.5       只加水平翻转"
echo "  f03 强增强          hflip + RRC 0.8~1.0 + Cutout 0.3"
echo "  f04 EMA 0.999       只加权重平均"
echo "  f05 hflip + EMA     组合"
echo ""
echo "  全部 ConvNeXt-Tiny @320 e10 seed42 fold-0 agg=mean"
echo "  判据：任一条 vs f01，Δ≥+0.005 且 P(更好)≥0.95 且 AP-only 同向"
echo "=============================================================="

FAIL=0

# ---- 前置 1：代码必须是支持新键的版本 ----
echo ""
echo "代码前置检查："
grep -q 'class EMA' "$REPO/src/train.py" 2>/dev/null \
  && echo "  ✅ train.py 有 EMA 实现" || { echo "  [FAIL] train.py 没有 EMA" >&2; FAIL=1; }
grep -q 'ema_decay' "$REPO/src/train.py" 2>/dev/null \
  && echo "  ✅ train.py 读 ema_decay" || { echo "  [FAIL] train.py 不读 ema_decay" >&2; FAIL=1; }
grep -q 'AUG_KEYS' "$REPO/src/train.py" 2>/dev/null \
  && echo "  ✅ train.py 有 aug 透传" || { echo "  [FAIL] train.py 没有 aug 透传" >&2; FAIL=1; }
grep -q 'def build_transform' "$REPO/src/dataset.py" 2>/dev/null \
  && grep -q 'rrc_min' "$REPO/src/dataset.py" \
  && echo "  ✅ dataset.py 支持 hflip/rrc/cutout" \
  || { echo "  [FAIL] dataset.py 不支持新增强参数" >&2; FAIL=1; }

# ---- 前置 2：aug 必须**真的**生效（算数值，不是看代码）----
# 2026-10-23 的教训：配置键写错/未接上，训练脚本当它不存在，白烧卡时。
# 所以这里走真实调用路径 build_datasets → CXRDataset → __getitem__。
echo ""
echo "增广与 EMA 实测自检（走真实调用路径）："
cd "$REPO"
"${CXR_PYTHON:-python3}" - <<'PY' || FAIL=1
import os
import sys
sys.path.insert(0, ".")
import torch
from src.dataset import build_datasets
from src.train import EMA, build_model

DATA = os.environ["CXR_DATA"].rstrip("/")
# build_datasets 要的是 cxr_first 的父目录：兼容传到 cxr_first 本身或它的父目录
if os.path.basename(DATA) == "cxr_first":
    DATA = os.path.dirname(DATA)
CACHE = os.environ["CXR_CACHE_320"]
FOLDS = os.environ["CXR_SPLIT"]

# ① 默认（基线）必须没有翻转：hflip=1.0 时左半与右半会互换，用合成图验证
ds0 = build_datasets(CACHE, DATA, FOLDS, fold=0)
assert ds0["train"].aug == {}, f"基线 aug 应为空，实际 {ds0['train'].aug}"
print("  ✅ f01 基线 aug 为空（历史行为）")

ds2 = build_datasets(CACHE, DATA, FOLDS, fold=0, aug={"hflip": 1.0})
img = torch.zeros(1, 320, 320, dtype=torch.uint8); img[:, :, 160:] = 255
out = ds2["train"].tf(img)
L, R = out[:, :, :160].mean().item(), out[:, :, 160:].mean().item()
assert L > R, f"hflip 没生效（left={L:.2f} right={R:.2f}）"
print(f"  ✅ hflip 真的翻转（left={L:.2f} > right={R:.2f}）")

# ② 拼错键名必须炸
try:
    build_datasets(CACHE, DATA, FOLDS, fold=0, aug={"hflipp": 0.5})
    raise SystemExit("  [FAIL] 拼错键名没有报错，会静默忽略")
except ValueError:
    print("  ✅ 拼错键名会报错（不会静默忽略）")

# ③ EMA 数学：残差应等于 decay^N
m = build_model("densenet121", 10, pretrained=False, size=320)
D, N = 0.5, 20
e = EMA(m, decay=D)
before = {k: v.clone() for k, v in m.state_dict().items() if v.is_floating_point()}
with torch.no_grad():
    for p in m.parameters():
        p.add_(1.0)
for _ in range(N):
    e.update(m)
k0 = "features.conv0.weight"
err = (e.shadow[k0] - (before[k0] + 1.0)).abs().max().item()
pred = D ** N
assert err < 10 * pred, f"EMA 未按 decay^N 收敛：{err:.2e} vs {pred:.2e}"
print(f"  ✅ EMA 数学正确（残差 {err:.2e} ≈ decay^N {pred:.2e}）")
PY

# ---- 前置 3：config 插值 ----
# 2026-10-23 事故：config 里写成 ${{CXR_CACHE_320}}（双层花括号），
# os.path.expandvars 只认 ${NAME}，于是路径变字面量 → 四个 run 秒退。
echo ""
echo "config 插值自检："
BADCFG=$(grep -l '\${{' "$HERE"/configs/*.yaml 2>/dev/null || true)
if [ -n "$BADCFG" ]; then
  echo "  [FAIL] 有双层花括号 \${{...}}，expandvars 不会展开：" >&2
  echo "$BADCFG" | sed 's/^/    /' >&2
  FAIL=1
else
  echo "  ✅ 没有双层花括号"
fi
for f in "$HERE"/configs/*.yaml; do
  for key in data_dir cache_dir; do
    val=$(grep -E "^$key:" "$f" | head -1 | awk '{print $2}' || true)
    case "$val" in
      '${'*'}')
        name=$(echo "$val" | sed 's/^\${//; s/}$//')
        eval "expanded=\${$name:-}"
        if [ -z "$expanded" ]; then
          echo "  [FAIL] $(basename "$f"): $key 引用的 $name 未定义" >&2; FAIL=1
        fi
        ;;
      '')
        echo "  [FAIL] $(basename "$f"): 缺 $key" >&2; FAIL=1
        ;;
      *)
        echo "  [FAIL] $(basename "$f"): $key 不是 \${VAR} 形式：$val" >&2; FAIL=1
        ;;
    esac
  done
done
echo "  ✅ 5 个 config 的 data_dir / cache_dir 全部是合法单层变量"

# ---- 前置 4：EMA 的 decay 必须与步数匹配，否则等于没开 ----
# 记忆尺度 = 1/(1-decay) 步。落在末段 0.5~3 个 epoch 才有效。
echo ""
echo "EMA 尺度核对（decay 0.999 ⇒ 记忆 ≈1000 步）："
for f in "$HERE"/configs/*.yaml; do
  d=$(grep -E '^ema_decay:' "$f" | head -1 | awk '{print $2}' || true)
  [ -z "$d" ] && continue
  ep=$(grep -E '^epochs:' "$f" | head -1 | awk '{print $2}')
  echo "  $(basename "$f"): decay=$d epochs=$ep"
done
echo "  （fold-0 ≈760 step/epoch，10 epoch ≈7600 step ⇒ 1000 步 ≈1.3 epoch，合适）"

: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

N=$(ls "$HERE"/configs/*.yaml | wc -l)
if [ "$N" -ne 5 ]; then
  echo "[FAIL] 配置数应为 5，实际 $N —— 目录被污染" >&2; exit 2
fi

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"
echo "将执行（共 $N 个）："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  HF=$(grep -E '^hflip:' "$f" | head -1 | awk '{print $2}' || true)
  RR=$(grep -E '^rrc_min:' "$f" | head -1 | awk '{print $2}' || true)
  CO=$(grep -E '^cutout:' "$f" | head -1 | awk '{print $2}' || true)
  EM=$(grep -E '^ema_decay:' "$f" | head -1 | awk '{print $2}' || true)
  echo "  [$i] $(basename "$f" .yaml)"
  echo "       hflip=${HF:-0}  rrc=${RR:-0}  cutout=${CO:-0}  ema=${EM:-0}"
  i=$((i + 1))
done

sbatch \
  --job-name="cxrF" \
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

============ 启动后 5 分钟确认（三条都要看）============
LOGDIR=$HERE/logs
# ① 增广必须打出来，且与 config 一致
grep -h "训练增广" \$LOGDIR/*.log
#    期望：f01 无此行；f02 hflip=0.5；f03 hflip/rrc_min/cutout；f05 hflip
# ② EMA 必须打出来
grep -h "EMA 已开启" \$LOGDIR/*.log
#    期望：只有 f04 / f05 有；f01~f03 不应出现
# ③ 不能有报错
grep -h "Traceback\|RuntimeError\|FileNotFoundError\|unknown" \$LOGDIR/*.log   # 必须无输出

============ 跑完要回传 ============
for r in results/$BATCH_ID/f0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/packF/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/packF/"\$n"/ 2>/dev/null
done
tar czf /tmp/batchF_results.tar.gz -C /tmp/packF .

============ 判据（fold-0，agg=mean）============
  全部对着 f01 比，只看差，不看绝对值。

  f02 − f01 ≥ +0.005  ⇒ hflip 过关（最便宜的一条）
  f03 − f02 ≈ 0       ⇒ RRC/Cutout 没额外贡献，只用 hflip 更省事
  f04 − f01 ≥ +0.005  ⇒ 权重平均对症，说明问题是末段漂移不是正则不足
  f05 − max(f02,f04) > 0.002 ⇒ 两者有正交互补，作为出货配方

  ⚠️ 单条 |Δ|<0.005 不等于"无效"，只等于"这一条测不出来"。
     要下"无效"的结论必须两条种子同向，或换 fold-1 复验。

  当前最优集成 0.814540（官方 valid）；目标 79 需要本地 0.8315。
EOF
