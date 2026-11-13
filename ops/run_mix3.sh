#!/usr/bin/env bash
# 按成员分配精度：把总体积从 509.5 MiB 压回 500 MiB 以内，同时保住 q7 的数值
#
# 已知（2026-11-13 实测）：
#   全 fp16                  486.7 MiB   max|dp| 5.614e-03   ❌ 数值
#   p2（numel>100k→fp16）    531.4 MiB   max|dp| 5.310e-04   ❌ 体积
#   q6（保 dim≤1/小2D/depthwise）499.92 MiB  max|dp| 5.304e-03 ❌ 数值
#   q7（numel≤50k 全保 fp32） 509.52 MiB  max|dp| 3.680e-04   ✅ 数值 ❌ 体积（超 9.5 MiB）
#
# ⇒ 目标只剩「把 q7 再减 9.5 MiB」。做法：q7 的额外体积来自「小张量保 fp32」，
#   把体积占比最大的成员（w02 / k04）改回全 fp16，其余成员维持 q7，逐档试。
#
# 判据：体积 ≤500 MiB 且 全量 max|dp| ≤1e-3 且 100 张口径 ≤1e-3。
# 本轮不训练、不改已有权重目录、不提交。
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}"

TABLE="$REPO/ops/perclass_s04.json"
MO="$REPO/submit/model"
WORK="$HOME/zwork/mix3"
PICROOT="$HOME/zwork/pics100"
SUMMARY="$REPO/results/mix3_summary.txt"
SHA_PLAT="2779e71db7ffa65d6c1bee3b1b4d08d4834784f3639465999897d06d7995138c"
mkdir -p "$WORK" "$REPO/results"
log() { echo "$*" | tee -a "$SUMMARY"; }

: > "$SUMMARY"
{
  echo "########## 按成员分配精度 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON"
  echo "git HEAD: $(cd "$REPO" && git rev-parse HEAD 2>/dev/null)"
  echo "已有：q6 499.92MiB/5.304e-03；q7 509.52MiB/3.680e-04；目标 ≤500MiB 且 ≤1e-3"
} >> "$SUMMARY"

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

# 平台件（排除中间文件）
CSV_PLAT=""
for c in $(find "$HOME/zwork" "$REPO/results" -name '*.csv' -size +400k 2>/dev/null | head -600); do
  case "$(basename "$c")" in
    _repro_cost.csv|_*.csv|mix_*.csv|emit_q*.csv|emit_p*.csv|p2_repro_cost.csv|emit_default.csv) continue ;;
  esac
  [ -f "$c" ] || continue
  if [ "$(sha256sum "$c" | awk '{print $1}')" = "$SHA_PLAT" ]; then CSV_PLAT="$c"; break; fi
done
[ -n "$CSV_PLAT" ] || { log "  ❌ 找不到平台件"; exit 4; }
log "  平台件 $CSV_PLAT"

# 100 张图 → study 映射（沿用他自己那份，最可靠）
MAP="$REPO/11.03作业/studies100_from_test.csv"
[ -f "$MAP" ] || MAP="$WORK/studies100_from_test.csv"

build_one() {   # $1=src权重 $2=目标 $3=policy(q7|all)
  "$CXR_PYTHON" - "$1" "$2" "$3" <<'PY'
import sys
from pathlib import Path
import torch
src, dst, pol = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
st = torch.load(src, map_location="cpu", weights_only=False)
sd = st["model"]
if pol == "all":
    st["model"] = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
                   for k, v in sd.items()}
else:   # q7：numel<=50k 全维保 fp32，其余 fp16
    st["model"] = {k: (v if (not (torch.is_tensor(v) and v.is_floating_point()) or v.numel() <= 50_000)
                       else v.half()) for k, v in sd.items()}
torch.save(st, dst)
PY
}

# 三个候选：把体积最大的成员改回全 fp16
#   m1: w02 全 fp16，其余 q7
#   m2: w02 + k04 全 fp16，其余 q7
#   m3: w02 + k04 + s04 全 fp16，其余 q7
declare -A ALLF16
ALLF16[m1]="w02_convnextbase_full_e10_grouped_hflip_s7"
ALLF16[m2]="w02_convnextbase_full_e10_grouped_hflip_s7 k04_convnext_s_320_e25_s42_full"
ALLF16[m3]="w02_convnextbase_full_e10_grouped_hflip_s7 k04_convnext_s_320_e25_s42_full s04_maxvit224_e12_s999"

for tag in m1 m2 m3; do
  log ""
  log "===== 候选 $tag（这些成员全 fp16：${ALLF16[$tag]}）====="
  dst="$WORK/$tag"; rm -rf "$dst"; mkdir -p "$dst"
  while read -r rid; do
    src=$(find_weight "$rid") || exit 5
    case " ${ALLF16[$tag]} " in
      *" $rid "*) pol="all" ;;
      *)          pol="q7" ;;
    esac
    build_one "$src" "$dst/$rid.pth" "$pol" || exit 5
  done < "$WORK/members7.txt"
  cp -f "$MO/norm_stats.json" "$dst/" 2>/dev/null
  cp -f "$TABLE" "$dst/per_class_members.json"
  VOL=$("$CXR_PYTHON" - "$dst" <<'PY'
import sys
from pathlib import Path
d = Path(sys.argv[1]); t = sum(p.stat().st_size for p in d.iterdir() if p.is_file())
print(f"{t} {t/1e6:.2f} {t*1e6/1024/1024:.2f}")
PY
)
  log "  体积 bytes/MB/MiB = $VOL"
  MIB=$(echo "$VOL" | awk '{print $3}')
  OUT="$WORK/emit_$tag.csv"
  "$CXR_PYTHON" "$REPO/submit/code/predict.py" --data-root "$CXR_DATA" \
      --model-dir "$dst" --out "$OUT" > "$REPO/results/mix3_emit_$tag.log" 2>&1
  if [ $? -ne 0 ]; then log "  ❌ $tag 出件失败"; continue; fi
  log "  件 sha256=$(sha256sum "$OUT" | awk '{print $1}')"
  "$CXR_PYTHON" - "$CSV_PLAT" "$OUT" "$MAP" <<'PY' 2>&1 | tee -a "$SUMMARY"
import csv, sys
import numpy as np
def load(p):
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
    return {(r["Study_id"], r["Predict_class"]): float(r["Probability"]) for r in rows}
ref, cur = load(sys.argv[1]), load(sys.argv[2])
studies = set()
try:
    with open(sys.argv[3], encoding="utf-8") as f:
        for line in f:
            parts = line.strip().replace(",", " ").split()
            for t in parts:
                if t.startswith("study_"):
                    studies.add(t)
except FileNotFoundError:
    pass
ks = [k for k in cur if k in ref]
a = np.array([ref[k] for k in ks]); b = np.array([cur[k] for k in ks])
d = np.abs(a - b)
ks1 = [k for k in ks if k[0] in studies]
d1 = np.abs(np.array([ref[k] for k in ks1]) - np.array([cur[k] for k in ks1])) if ks1 else np.array([0.0])
print(f"    全量 {len(ks)} 值  max|dp|={d.max():.3e}  超1e-3={int((d>1e-3).sum())}")
print(f"    100张 {len(ks1)} 值  max|dp|={d1.max():.3e}  超1e-3={int((d1>1e-3).sum())}")
PY
done

log ""
log "===== 判据 ====="
log "  体积 ≤500 MiB 且 全量 max|dp| ≤1e-3 且 100 张口径 ≤1e-3"
log "  满足三条件的候选就用它定稿；出件权重必须与包内权重同一套"
log ""
log "回传：results/mix3_summary.txt 全文；results/mix3_emit_m{1,2,3}.log；$WORK/emit_m{1,2,3}.csv"
echo "汇总：$SUMMARY"
