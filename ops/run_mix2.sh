#!/usr/bin/env bash
# 压到「体积 ≤500 MiB 且 max|Δp| ≤1e-3」的交点
#
# 已知（2026-11-13 实测）：
#   全 fp16                  486.7 MiB   max|Δp| 5.614e-03   ❌ 数值
#   p2（numel>100k 转 fp16） 531.4 MiB   max|Δp| 5.310e-04   ✅ 数值 ❌ 体积（超 31 MiB）
#   p4（只转 4 维卷积）       830   MiB   max|Δp| 5.409e-03   ❌ 两项
#
# 结论：p2 的数值口径已经过线，问题是「保 fp32 的张量太多」占了体积。
# 这一轮把「保 fp32」的范围从「numel ≤ 100k」收到「**dim ≤ 1 的张量**」
#   也就是只保 BN/LN 的权重偏置、running_mean/var、以及各层偏置，其余全部 fp16。
#   这些恰好是归一化里直接参与运算、最怕舍入的那批参数，且占比极小。
#
# 三档都要量体积 + 两种误差口径（全量 14,140 值 / 官方看的那 100 张图）。
# 判据：体积 ≤500 MiB 且 100 张逐张 max|Δp| ≤1e-3 且全量 max|Δp| ≤1e-3。
#
# 本轮不训练、不改任何已有权重目录、不提交。
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}"

TABLE="$REPO/ops/perclass_s04.json"
MO="$REPO/submit/model"
WORK="$HOME/zwork/mix2"
PICROOT="$HOME/zwork/pics100"
SUMMARY="$REPO/results/mix2_summary.txt"
SHA_PLAT="2779e71db7ffa65d6c1bee3b1b4d08d4834784f3639465999897d06d7995138c"
mkdir -p "$WORK" "$REPO/results"
log() { echo "$*" | tee -a "$SUMMARY"; }

: > "$SUMMARY"
{
  echo "########## 体积/数值交点搜索 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "git HEAD: $(cd "$REPO" && git rev-parse HEAD 2>/dev/null)"
  echo "已有：全fp16 486.7MiB/5.614e-03；p2 531.4MiB/5.310e-04；目标 ≤500MiB 且 ≤1e-3"
} >> "$SUMMARY"

# ---------- ① 权重 + 平台件（排除 cost.py 的临时文件） ----------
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

# 关键修正：**排除** _repro_cost.csv / emit_* 这类自己产生的中间件，
# 上一轮就是把它当成了平台件，导致 p4 被自己比自己、假达标。
CSV_PLAT=""
for c in $(find "$HOME/zwork" "$REPO/results" -name '*.csv' -size +400k 2>/dev/null | head -600); do
  case "$(basename "$c")" in
    _repro_cost.csv|_*.csv|mix_*.csv|emit_p*.csv|p2_repro_cost.csv|emit_default.csv) continue ;;
  esac
  [ -f "$c" ] || continue
  if [ "$(sha256sum "$c" | awk '{print $1}')" = "$SHA_PLAT" ]; then CSV_PLAT="$c"; break; fi
done
[ -n "$CSV_PLAT" ] || { log "  ❌ 找不到平台件（已排除中间文件）"; exit 4; }
log "  ✅ 平台件 $CSV_PLAT"

# 100 张计时图所属的 study（官方一致性核验只看这批）
"$CXR_PYTHON" - "$PICROOT/pictures_100" > "$WORK/studies100.txt" <<'PY'
import sys
from pathlib import Path
d = Path(sys.argv[1]); out = set()
for p in d.rglob("*"):
    if p.is_file():
        for part in p.parts:
            if part.startswith("study_"):
                out.add(part)
for s in sorted(out):
    print(s)
PY
log "  100 张计时图覆盖 study 数：$(wc -l < "$WORK/studies100.txt")"

# ---------- ② 按策略生成 ----------
build_policy() {   # $1=tag $2=code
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
    if code == "q1":      # 只保 dim<=1 的张量（BN/LN 的权重偏置与统计量、各层偏置）
        return v if v.dim() <= 1 else v.half()
    if code == "q2":      # 只保 dim<=1，且把 num_batches_tracked 等整数张量保持原样（本来就不是浮点）
        return v if v.dim() <= 1 else v.half()
    if code == "q3":      # 保守一点：dim<=2 且 numel<=100k 也保 fp32
        return v if (v.dim() <= 1 or (v.dim() == 2 and v.numel() <= 100_000)) else v.half()
    if code == "q6":
        # 关键：**depthwise 卷积保 fp32**（4 维且第 1 维为 1）。
        # 为什么：q1/q3 把 depthwise 也转了 fp16，误差 5.4e-3；而 p2（连 depthwise 一起保）
        # 只有 5.3e-4。depthwise 是逐通道运算、没有跨通道平均，权重舍入直接进输出。
        # 这些张量总共只有几 MB，保 fp32 体积几乎不变。
        dw = (v.dim() == 4 and v.shape[1] == 1)
        keep = v.dim() <= 1 or dw or (v.dim() == 2 and v.numel() <= 100_000)
        return v if keep else v.half()
    if code == "q7":
        # 对照：numel <= 50k 全维保 fp32（p2 的 10 万阈值减半，看体积能不能压下来）
        return v if v.numel() <= 50_000 else v.half()
    return v
st["model"] = {k: to_half(k, v) for k, v in sd.items()}
torch.save(st, dst)
PY
    [ $? -eq 0 ] || exit 5
  done < "$WORK/members7.txt"
  cp -f "$MO/norm_stats.json" "$dst/" 2>/dev/null
  cp -f "$TABLE" "$dst/per_class_members.json"
  local stat
  stat=$("$CXR_PYTHON" - "$dst" <<'PY'
import sys
from pathlib import Path
d = Path(sys.argv[1]); tot = sum(p.stat().st_size for p in d.iterdir() if p.is_file())
print(f"{tot/1e6:.2f} {tot*1e6/1024/1024:.2f}")
PY
)
  log "  策略 $tag：${stat} MB / MiB（体积判据 ≤500 MiB）"
}

log ""
log "===== ② 生成 q1 / q3 ====="
build_policy q6 q6
build_policy q7 q7

# ---------- ③ 每个策略全量出件并两种口径比对 ----------
compare_two() {   # $1=候选csv
  "$CXR_PYTHON" - "$CSV_PLAT" "$1" "$WORK/studies100.txt" <<'PY' 2>&1 | tee -a "$SUMMARY"
import csv, sys
import numpy as np
def load(p):
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
    return {(r["Study_id"], r["Predict_class"]): float(r["Probability"]) for r in rows}
ref, cur = load(sys.argv[1]), load(sys.argv[2])
studies = {l.strip() for l in open(sys.argv[3], encoding="utf-8") if l.strip()}
ks_all = [k for k in cur if k in ref]
a = np.array([ref[k] for k in ks_all]); b = np.array([cur[k] for k in ks_all])
d = np.abs(a - b)
ks_100 = [k for k in ks_all if k[0] in studies]
d1 = np.abs(np.array([ref[k] for k in ks_100]) - np.array([cur[k] for k in ks_100])) if ks_100 else np.array([0.0])
print(f"    全量：{len(ks_all)} 值  max|dp|={d.max():.3e}  超1e-3={int((d>1e-3).sum())}")
print(f"    100 张：{len(ks_100)} 值  max|dp|={d1.max():.3e}  超1e-3={int((d1>1e-3).sum())}")
PY
}

for tag in q6 q7; do
  log ""
  log "--- 全量出件 + 比对：$tag ---"
  OUT="$WORK/emit_$tag.csv"
  "$CXR_PYTHON" "$REPO/submit/code/predict.py" --data-root "$CXR_DATA" \
      --model-dir "$WORK/$tag" --out "$OUT" > "$REPO/results/mix2_emit_$tag.log" 2>&1
  if [ $? -ne 0 ]; then log "  ❌ $tag 出件失败"; continue; fi
  log "  件 sha256=$(sha256sum "$OUT" | awk '{print $1}')"
  compare_two "$OUT"
done

# ---------- ④ 结论 ----------
log ""
log "===== ④ 结论 ====="
log "  判据：体积 ≤500 MiB 且 全量 max|Δp| ≤1e-3 且 100 张 max|Δp| ≤1e-3"
log "  两个策略的体积与误差见上；哪个同时满足就用它定稿材料包"
log "  注意：出件用的权重必须与包内权重**同一套**，否则又回到「包内不自洽」"
log ""
log "回传：results/mix2_summary.txt 全文；results/mix2_emit_q1.log、mix2_emit_q3.log；"
log "      $WORK/emit_q1.csv、emit_q3.csv"
echo "汇总：$SUMMARY"
