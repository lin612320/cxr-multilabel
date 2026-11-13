#!/usr/bin/env bash
# 把「fp16 存储」做成**混合精度**，把复现差从 5.6e-3 压到 1e-3 以内
#
# 问题：7 成员 fp32 = 1008 MB（超 500 MB），只能存 fp16（510 MB），
#       但全量 fp16 舍入让复算与平台那份 csv 差 5.614e-03（容差 1e-3 的 5.6 倍）。
# 思路：**只把大卷积核转 fp16，小张量（BN/LN 的均值方差与仿射、偏置、10 类头）保 fp32**。
#       体积几乎不变（这些参数占比极小），但 BN 统计量的精度回来，误差应显著下降。
#
# 两种策略各出一版，先用 300 study 快速筛，再对胜者做全量复算：
#   p2 = 只有 numel > 100000 的张量转 fp16（其余 fp32）
#   p4 = 只有 4 维卷积/线性权重转 fp16（其余 fp32，最保真）
#
# 判据：与平台那份 csv（sha 2779e71d…）的 max|Δp| ≤ 1e-3 且逐类排序不变，且体积 ≤500 MiB。
# 本轮不训练、不改任何权重目录、不提交。
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}"

TABLE="$REPO/ops/perclass_s04.json"
MO="$REPO/submit/model"
WORK="$HOME/zwork/mix"
SUMMARY="$REPO/results/mix_precision_summary.txt"
SHA_PLAT="2779e71db7ffa65d6c1bee3b1b4d08d4834784f3639465999897d06d7995138c"
mkdir -p "$WORK" "$REPO/results"
log() { echo "$*" | tee -a "$SUMMARY"; }

: > "$SUMMARY"
{
  echo "########## 混合精度压复现差 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "git HEAD: $(cd "$REPO" && git rev-parse HEAD 2>/dev/null)"
  echo "目标：max|Δp| ≤ 1e-3（当前全 fp16 是 5.614e-03）"
} >> "$SUMMARY"

# ---------- ① 找权重 ----------
CANDIRS=("$MO" "$REPO/submit/model_s04" "$REPO/submit/model_x4"
         "$REPO/submit/model_x5c" "$REPO/submit/model_m7" "$HOME/zwork/m8")
find_weight() {
  local rid="$1" d hit
  for d in "${CANDIRS[@]}"; do
    if [ -s "$d/$rid.pth" ]; then echo "$d/$rid.pth"; return 0; fi
  done
  hit=$(find "$REPO/submit" "$HOME/zwork" -maxdepth 3 -name "$rid.pth" -size +1M 2>/dev/null | head -1)
  if [ -n "$hit" ]; then echo "$hit"; return 0; fi
  return 1
}
"$CXR_PYTHON" - "$TABLE" > "$WORK/members7.txt" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
p = d.get("per_class_members") or d
for m in sorted({m for v in p.values() for m in v}):
    print(m)
PY
log "===== ① 权重与平台件 ====="
MISS=0
while read -r rid; do
  src=$(find_weight "$rid") || src=""
  [ -n "$src" ] || { log "  ❌ 找不到 $rid"; MISS=$((MISS+1)); }
done < "$WORK/members7.txt"
[ "$MISS" -eq 0 ] || exit 3

CSV_PLAT=""
for c in $(find "$HOME/zwork" "$REPO/results" -name '*.csv' -size +400k 2>/dev/null | head -400); do
  [ -f "$c" ] || continue
  if [ "$(sha256sum "$c" | awk '{print $1}')" = "$SHA_PLAT" ]; then CSV_PLAT="$c"; break; fi
done
[ -n "$CSV_PLAT" ] || { log "  ❌ 找不到平台那份 csv（sha $SHA_PLAT）"; exit 4; }
log "  ✅ 平台件 $CSV_PLAT"

# ---------- ② 按策略生成权重目录 ----------
build_policy() {   # $1=策略名 $2=策略代码
  local tag="$1" code="$2" dst="$WORK/$1" rid src
  rm -rf "$dst"; mkdir -p "$dst"
  while read -r rid; do
    src=$(find_weight "$rid") || exit 5
    "$CXR_PYTHON" - "$src" "$dst/$rid.pth" "$code" <<'PY'
import sys
from pathlib import Path
import torch
src, dst, code = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
st = torch.load(src, map_location="cpu", weights_only=False)
sd = st["model"]
def to_half(k, v):
    if not (torch.is_tensor(v) and v.is_floating_point()):
        return v
    if code == "p2":                      # 只转大张量
        return v.half() if v.numel() > 100_000 else v
    if code == "p4":                      # 只转 4 维卷积权重
        return v.half() if v.dim() == 4 else v
    if code == "all":                     # 全转（对照，即上一轮那版）
        return v.half()
    return v
st["model"] = {k: to_half(k, v) for k, v in sd.items()}
torch.save(st, dst)
PY
    [ $? -eq 0 ] || exit 5
  done < "$WORK/members7.txt"
  cp -f "$MO/norm_stats.json" "$dst/" 2>/dev/null
  cp -f "$TABLE" "$dst/per_class_members.json"
  local mb
  mb=$("$CXR_PYTHON" - "$dst" <<'PY'
import sys
from pathlib import Path
d = Path(sys.argv[1]); tot = 0.0
for p in sorted(d.iterdir()):
    if p.is_file(): tot += p.stat().st_size
print(f"{tot/1e6:.2f} {tot*1e6/1024/1024:.2f}")
PY
)
  log "  策略 $tag：目录 $(basename "$dst")  体积 ${mb} MB/MiB"
}

log ""
log "===== ② 生成三种精度的权重目录 ====="
build_policy p2 p2
build_policy p4 p4

# ---------- ③ 300 study 快筛 ----------
log ""
log "===== ③ 300 study 快筛（谁最接近平台件）====="
for tag in p2 p4; do
  out="$WORK/quick_${tag}.csv"
  "$CXR_PYTHON" "$REPO/submit/code/predict.py" --data-root "$CXR_DATA" \
      --model-dir "$WORK/$tag" --limit-studies 300 --out "$out" \
      > "$REPO/results/mix_quick_$tag.log" 2>&1
  if [ $? -ne 0 ]; then log "  ❌ $tag 快筛出件失败"; continue; fi
  "$CXR_PYTHON" - "$CSV_PLAT" "$out" "$tag" <<'PY' 2>&1 | tee -a "$SUMMARY"
import csv, sys
import numpy as np
def load(p):
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
    return {(r["Study_id"], r["Predict_class"]): float(r["Probability"]) for r in rows}
ref = load(sys.argv[1]); cur = load(sys.argv[2]); tag = sys.argv[3]
ks = sorted(cur)
a = np.array([ref[k] for k in ks]); b = np.array([cur[k] for k in ks])
d = np.abs(a - b)
print(f"  {tag}: study×类 {len(ks)}  max|dp|={d.max():.3e}  超1e-3={int((d>1e-3).sum())}  "
      f"4位小数不一致={int((np.round(a,4)!=np.round(b,4)).sum())}")
PY
done

# ---------- ④ 全量复算最强策略 ----------
log ""
log "===== ④ 全量复算（p4 最保真，先跑它；不够小再看 p2）====="
for tag in p4 p2; do
  log "--- 全量：$tag ---"
  "$CXR_PYTHON" "$REPO/submit/code/cost.py" "$CSV_PLAT" "$CXR_DATA" \
      "$HOME/zwork/pics100/pictures_100" "$HOME/zwork/pics100/pictures_5" \
      --model-dir "$WORK/$tag" --per-class-json "$TABLE" \
      --blend-w 0.65 --alpha 0.85 > "$REPO/results/mix_full_$tag.log" 2>&1
  MAXD=$(grep -oE "最大绝对差 [0-9.e+-]+" "$REPO/results/mix_full_$tag.log" | tail -1 | awk '{print $2}')
  MEAN=$(grep -oE "每图 3 轮均值后再对 100 张平均 = [0-9]+\.[0-9]+" "$REPO/results/mix_full_$tag.log" \
         | tail -1 | grep -oE "[0-9]+\.[0-9]+")
  log "  $tag：max|Δp|=${MAXD:-NA}  耗时=${MEAN:-NA} ms"
  if [ -n "${MAXD:-}" ] && awk -v x="$MAXD" 'BEGIN{exit !(x <= 1e-3)}'; then
    log "  ✅ $tag 达标（≤1e-3）⇒ 用它重出件，包内自洽，不需要再交"
    WINNER="$tag"
    break
  fi
done

# ---------- ⑤ 结论 ----------
log ""
log "===== ⑤ 结论 ====="
if [ -n "${WINNER:-}" ]; then
  OUT="$WORK/emit_${WINNER}.csv"
  "$CXR_PYTHON" "$REPO/submit/code/predict.py" --data-root "$CXR_DATA" \
      --model-dir "$WORK/$WINNER" --out "$OUT" > "$REPO/results/mix_emit_$WINNER.log" 2>&1
  log "  ✅ 用 $WINNER 权重出件：$(sha256sum "$OUT" | awk '{print $1}')"
  log "     与平台件比（本地脚本会打印 4 位/6 位小数差）"
  log "     ⇒ 若 4 位小数全一致或差在 1e-3 内，材料包用这套权重 + 平台那份 csv 即为自洽"
else
  log "  ❌ 两种混合精度都没压到 1e-3 ⇒ 只能如实申报（写明 max|Δp| 与成因），不再折腾"
fi
log ""
log "回传：results/mix_precision_summary.txt 全文；results/mix_quick_p{2,4}.log、mix_full_p{2,4}.log；"
log "      若生成了 $WORK/emit_*.csv 也一并回传"
echo "汇总：$SUMMARY"
