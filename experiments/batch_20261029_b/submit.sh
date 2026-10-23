#!/bin/bash
# submit.sh — 批次 T（batch_20261029_b）：用正确的归一化重测胸部分类预训练
#
#   cd <仓库根>
#   bash experiments/batch_20261029_b/submit.sh
#
# 4 个训练 run，约 60 分钟（densenet121 @320 很快）。
#
# 要验证的假设：当年「胸部预训练只有 ±0.0025」是【假阴性】，
# 真正原因是输入归一化不匹配 —— torchxrayvision 期望 [-1024,1024]，
# 我们一直喂 ±2（缓存统计口径）。喂错归一化，预训练特征等于白用。
#
# 这能解释为什么 BioViL（用标准 ImageNet 归一化，正好相容）给了 +0.0112，
# 而 XRV（分类预训练，理论上更强）却只有 ±0.0025。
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
echo " 提交 $BATCH_ID · XRV 预训练 × 正确归一化"
echo ""
echo "  R1 densenet121 + XRV(all)   + XRV 归一化(±1024)"
echo "  R2 densenet121 + XRV(chex)  + XRV 归一化(±1024)"
echo "  R3 densenet121 + MoCo-CXR   + XRV 归一化(±1024)"
echo "  R4 densenet121 + XRV(all)   + 默认归一化(±2)  ← 隔离归一化变量"
echo ""
echo "  对照 g03 = densenet121 + ImageNet + 默认归一化 = 0.791574"
echo "  判据：R1 ≥ 0.7996 算 XRV 这条路成立"
echo "=============================================================="

FAIL=0

grep -q 'init_from' "$REPO/src/train.py" 2>/dev/null \
  && echo "✅ train.py 支持 init_from" || { echo "[FAIL] 无 init_from" >&2; FAIL=1; }
grep -q 'norm_mean' "$REPO/src/train.py" 2>/dev/null \
  && echo "✅ train.py 支持归一化覆盖" || { echo "[FAIL] train.py 没有 norm_mean 支持" >&2; FAIL=1; }
grep -q 'mean_override' "$REPO/src/dataset.py" 2>/dev/null \
  && echo "✅ dataset.py 支持归一化覆盖" || { echo "[FAIL] dataset.py 没有 mean_override" >&2; FAIL=1; }

# ---- 归一化覆盖的实测（不是看代码，是算数值）
echo ""
echo "归一化自检："
cd "$REPO"
"${CXR_PYTHON:-python3}" - <<'PY' || FAIL=1
import sys
sys.path.insert(0, ".")
import torch
from src.dataset import build_transform
x = torch.ones(1, 8, 8)
v_xrv = build_transform(False, 0.5, 1/2048)(x).abs().max().item()
v_def = build_transform(False, 0.5, 0.25)(x).abs().max().item()
print(f"  XRV 口径 → {v_xrv:.1f}（应 ≈1024）")
print(f"  默认口径 → {v_def:.1f}（应 ≈2）")
if not (900 < v_xrv < 1100 and v_def < 10):
    raise SystemExit("[FAIL] 归一化数值不对")
print("  ✅ 两套归一化都能正确生效")
PY

# ---- config 插值自检
# 2026-10-23 的事故：config 里路径写成 ${{CXR_CACHE_320}}（双层花括号），
# os.path.expandvars 只认 ${NAME}，于是原样传下去 → 缓存路径变成字面量 → 四个 run 秒退。
# 预检当时只用了 shell 的 $CXR_CACHE_320 做目录检查，**没检查 config 内部的字符串**，
# 所以放过了这个问题。这条检查专门堵住"预检通过但训练秒退"。
echo ""
echo "config 插值自检："
BADCFG=$(grep -l '\${{' "$HERE"/configs/*.yaml 2>/dev/null || true)
if [ -n "$BADCFG" ]; then
  echo "  [FAIL] 以下 config 里有双层花括号 \${{...}}，expandvars 不会展开：" >&2
  echo "$BADCFG" | sed 's/^/    /' >&2
  FAIL=1
else
  echo "  ✅ 没有双层花括号"
fi
# 再确认每个 config 的路径变量都能被真的展开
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
echo "  ✅ 4 个 config 的 data_dir / cache_dir 全部是合法单层变量"

echo ""
echo "4 个胸部权重："
for t in "weights/xrv_densenet121_all.pth" "weights/xrv_densenet121_chex.pth" \
         "weights/mocoxr_densenet121_d1w.pth" ; do
  [ -f "$REPO/$t" ] && echo "  ✅ $(basename "$t")（$(du -h "$REPO/$t" | cut -f1)）" \
    || { echo "  ❌ 缺失 $t" >&2; FAIL=1; }
done

: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

N=$(ls "$HERE"/configs/*.yaml | wc -l)
if [ "$N" -ne 4 ]; then
  echo "[FAIL] 配置数应为 4，实际 $N —— 目录被污染" >&2; exit 2
fi

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"
echo "将执行（共 $N 个）："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  MI=$(grep -E '^init_from:' "$f" | head -1 | awk '{print $2}' || true)
  MN=$(grep -E '^norm_std:' "$f" | head -1 | awk '{print $2}' || true)
  echo "  [$i] $(basename "$f" .yaml)"
  echo "       init=$(basename "${MI:-无}")  norm=${MN:-默认}"
  i=$((i + 1))
done

sbatch \
  --job-name="cxr29b" \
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
# R1/R2/R3 必须有这一行，且 mean=0.5 std=0.000488...；R4 不应该有
grep -h "归一化被覆盖" \$LOGDIR/*.log
grep -h "missing(骨干)" \$LOGDIR/*.log     # 必须全是「无」
grep -h "Traceback\|RuntimeError\|FileNotFoundError" \$LOGDIR/*.log   # 必须无输出

============ 回传 ============
for r in results/$BATCH_ID/r0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/pack29b/"\$n"
  cp "\$r"metrics.json "\$r"val_pred.npz "\$r"train.log /tmp/pack29b/"\$n"/ 2>/dev/null
done
tar czf /tmp/batch29b_results.tar.gz -C /tmp/pack29b .

============ 判据（官方 valid，max 聚合）============
  对照：g03 = densenet121 + ImageNet + 默认归一化 = 0.791574

  R1 ≥ 0.7996 ⇒ 归一化确实是当年的假阴性原因，XRV 这条路重新打开
  R1 vs R4   ⇒ 两者只差归一化。R1 明显高于 R4 就坐实了假设
  R3 ≥ 0.7996 ⇒ MoCo-CXR 的权重同样被归一化坑过

  当前最优集成 0.814540；目标 79 需要本地 0.8315
EOF
