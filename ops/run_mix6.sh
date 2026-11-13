#!/usr/bin/env bash
# 一轮内扫完：逐成员测「转 fp16 省多少体积 / 差多少数值」，自动选组合，只出一次终件
#
# 已有事实（2026-11-13 实测）：
#   q7（numel≤50k 保 fp32）= 509.52 MiB，全量 max|dp| 3.680e-04 ✅
#   w02/k04 转全 fp16 后误差不变（3.680e-04）⇒ 这两个免费
#   m3（w02+k04+s04 全 fp16）= 503.84 MiB，5.730e-04 ✅，还差 3.84 MiB
#   q7 超出的 22.8 MiB 里，前三个大成员只占 5.76，其余 17 MiB 摊在四个小成员上
#
# 本轮一次做完：
#   ① 建 q7 基线；② 逐个成员单独转 fp16，量体积与 300 study 误差；③ 按性价比贪心选组合
#   ④ 组合先做 300 study 复核（不可加性就回退一个）；⑤ 只对最终组合全量出件并两种口径比对
#
# 判据：体积 ≤500 MiB(=524,288,000 B) 且 全量 max|dp| ≤1e-3 且 100 张口径 ≤1e-3。
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}"

TABLE="$REPO/ops/perclass_s04.json"
MO="$REPO/submit/model"
WORK="$HOME/zwork/mix6"
SUMMARY="$REPO/results/mix6_summary.txt"
SHA_PLAT="2779e71db7ffa65d6c1bee3b1b4d08d4834784f3639465999897d06d7995138c"
LIMIT_B=524288000
mkdir -p "$WORK" "$REPO/results"
log() { echo "$*" | tee -a "$SUMMARY"; }

: > "$SUMMARY"
{
  echo "########## 两个候选组合全量实测 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON"
  echo "git HEAD: $(cd "$REPO" && git rev-parse HEAD 2>/dev/null)"
  echo "起点：mix4 组合 495.58MiB/1.732e-03 不过；本轮试不含 g04 的 c2"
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
CSV_PLAT=""
for c in $(find "$HOME/zwork" "$REPO/results" -name '*.csv' -size +400k 2>/dev/null | head -600); do
  case "$(basename "$c")" in
    _repro_cost.csv|_*.csv|mix_*.csv|emit_q*.csv|emit_m*.csv|p2_repro_cost.csv|emit_default.csv) continue ;;
  esac
  [ -f "$c" ] || continue
  if [ "$(sha256sum "$c" | awk '{print $1}')" = "$SHA_PLAT" ]; then CSV_PLAT="$c"; break; fi
done
[ -n "$CSV_PLAT" ] || { log "  ❌ 找不到平台件"; exit 4; }
log "  平台件 $CSV_PLAT"
MAP=""
for cand in "$REPO/11.03作业/studies100_from_test.csv" "$WORK/studies100_from_test.csv"; do
  [ -f "$cand" ] && { MAP="$cand"; break; }
done
log "  100 张映射：${MAP:-未找到（该口径将为 0 行）}"

# ---------- 通用：按「哪些成员全 fp16」建目录 ----------
build_combo() {   # $1=目录 $2=空格分隔的全fp16成员列表
  local dst="$1" f16=" $2 " rid src
  rm -rf "$dst"; mkdir -p "$dst"
  while read -r rid; do
    src=$(find_weight "$rid") || exit 5
    if [ "${f16#* $rid }" != "$f16" ]; then pol="all"; else pol="q7"; fi
    "$CXR_PYTHON" - "$src" "$dst/$rid.pth" "$pol" <<'PY'
import sys
from pathlib import Path
import torch
src, dst, pol = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
st = torch.load(src, map_location="cpu", weights_only=False)
sd = st["model"]
if pol == "all":
    st["model"] = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
                   for k, v in sd.items()}
else:
    st["model"] = {k: (v if (not (torch.is_tensor(v) and v.is_floating_point()) or v.numel() <= 50_000)
                       else v.half()) for k, v in sd.items()}
torch.save(st, dst)
PY
    [ $? -eq 0 ] || exit 5
  done < "$WORK/members7.txt"
  cp -f "$MO/norm_stats.json" "$dst/" 2>/dev/null
  cp -f "$TABLE" "$dst/per_class_members.json"
}
sizeb() { find "$1" -maxdepth 1 -type f -printf '%s\n' | awk '{s+=$1} END{print s}'; }
quick_emit() {   # $1=dir $2=out.csv
  "$CXR_PYTHON" "$REPO/submit/code/predict.py" --data-root "$CXR_DATA" \
      --model-dir "$1" --limit-studies 300 --out "$2" > "${2%.csv}.log" 2>&1
}
cmp_csv() {   # $1=ref $2=cur $3=tag
  "$CXR_PYTHON" - "$1" "$2" "$3" "${MAP:-}" <<'PY' 2>&1 | tee -a "$SUMMARY"
import csv, sys
import numpy as np
def load(p):
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
    return {(r["Study_id"], r["Predict_class"]): float(r["Probability"]) for r in rows}
ref, cur, tag = load(sys.argv[1]), load(sys.argv[2]), sys.argv[3]
studies = set()
if sys.argv[4]:
    try:
        for line in open(sys.argv[4], encoding="utf-8"):
            for t in line.replace(",", " ").split():
                if t.startswith("study_"): studies.add(t)
    except Exception:
        pass
ks = [k for k in cur if k in ref]
a = np.array([ref[k] for k in ks]); b = np.array([cur[k] for k in ks])
d = np.abs(a - b)
ks1 = [k for k in ks if k[0] in studies]
d1 = np.abs(np.array([ref[k] for k in ks1]) - np.array([cur[k] for k in ks1])) if ks1 else np.array([0.0])
print(f"  {tag}: 全量 {len(ks)} 值 max={d.max():.3e} 超1e-3={int((d>1e-3).sum())} | "
      f"100张 {len(ks1)} 值 max={d1.max():.3e} 超1e-3={int((d1>1e-3).sum())}")
PY
}

# ---------- 只保「SE / 分类头 / 归一化」小张量（q9 / q10），省体积又保数值 ----------
log ""
log "===== 定向保敏感受害张量：q9 / q10 ====="

build_q() {   # $1=tag $2=policy
  local tag="$1" pol="$2" dst="$WORK/$1" rid src
  rm -rf "$dst"; mkdir -p "$dst"
  while read -r rid; do
    src=$(find_weight "$rid") || exit 5
    "$CXR_PYTHON" - "$src" "$dst/$rid.pth" "$pol" <<'PY'
import sys
from pathlib import Path
import torch
src, dst, pol = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
st = torch.load(src, map_location="cpu", weights_only=False)
sd = st["model"]
def keep_fp32(k, v):
    if not (torch.is_tensor(v) and v.is_floating_point()):
        return True
    if v.numel() > 50_000:          # 大张量一律 fp16
        return False
    kl = k.lower()
    if pol == "q9":
        # 只保：SE 模块、分类头、归一化层（这三类逐通道/逐类运算，最怕舍入）
        return any(t in kl for t in ("se.", "classifier", "fc", "norm", "bn", "downsample"))
    # q10：q9 再加常用别名 head / proj / gamma / beta
    return any(t in kl for t in ("se.", "classifier", "fc", "norm", "bn", "downsample",
                                 "head", "gamma", "beta"))
st["model"] = {k: (v if keep_fp32(k, v) else v.half()) for k, v in sd.items()}
torch.save(st, dst)
PY
    [ $? -eq 0 ] || exit 5
  done < "$WORK/members7.txt"
  cp -f "$MO/norm_stats.json" "$dst/" 2>/dev/null
  cp -f "$TABLE" "$dst/per_class_members.json"
}

for tag in q9 q10; do
  log ""
  log "--- $tag ---"
  build_q "$WORK/$tag" "$tag"
  B=$(sizeb "$WORK/$tag")
  log "  体积 = $B B = $(awk -v x="$B" 'BEGIN{printf "%.2f", x/1048576}') MiB（上限 500 MiB）"
  OUT="$WORK/emit_$tag.csv"
  "$CXR_PYTHON" "$REPO/submit/code/predict.py" --data-root "$CXR_DATA" \
      --model-dir "$WORK/$tag" --out "$OUT" > "$REPO/results/mix6_emit_$tag.log" 2>&1
  if [ $? -ne 0 ]; then log "  ❌ $tag 出件失败"; continue; fi
  log "  件 sha256=$(sha256sum "$OUT" | awk '{print $1}')"
  cmp_csv "$CSV_PLAT" "$OUT" "$tag"
done
log ""
log "判据：体积 ≤500 MiB 且 全量 max ≤1e-3 且 100 张口径 ≤1e-3"
log "回传：results/mix6_summary.txt；results/mix6_emit_{q9,q10}.log；$WORK/emit_q9.csv、emit_q10.csv"
echo "汇总：$SUMMARY"
