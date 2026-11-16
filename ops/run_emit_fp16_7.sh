#!/usr/bin/env bash
# 7 成员全 fp16：出 csv（与权重同版本）+ 用新 cost.py 官方三参数形式实测
#
# 依据平台「注意事项 1」：最终结果以材料包提交的 submission.csv 为准（可以更换模型），
# 只要包内 csv 与模型版本一致即可。⇒ 用包里这套 fp16 权重当场出 csv，天生一致。
#   体积：7 成员全 fp16 ≈ 486.8 MiB ≤ 500 ✅
#   耗时：新 cost.py 不再复算 1414 个 study，只计时 100 张 ✅
#
# 用法：bash ops/run_emit_fp16_7.sh
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 env" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}"

TABLE="$REPO/ops/perclass_s04.json"
MO="$REPO/submit/model"
WORK="$HOME/zwork/fp16_7"
OUT="$HOME/zwork/fp16_7_out"
PICROOT="$HOME/zwork/pics100"
SUMMARY="$REPO/results/emit_fp16_7_summary.txt"
mkdir -p "$WORK" "$OUT" "$REPO/results"
log(){ echo "$*" | tee -a "$SUMMARY"; }

: > "$SUMMARY"
{
  echo "########## 7成员全fp16 出件 + 官方口径实测 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "git HEAD: $(cd "$REPO" && git rev-parse HEAD 2>/dev/null)"
} >> "$SUMMARY"

CANDIRS=("$MO" "$REPO/submit/model_s04" "$REPO/submit/model_x4" "$REPO/submit/model_x5c" "$HOME/zwork/m8")
find_weight(){ local rid="$1" d; for d in "${CANDIRS[@]}"; do [ -s "$d/$rid.pth" ] && { echo "$d/$rid.pth"; return 0; }; done; return 1; }

"$CXR_PYTHON" - "$TABLE" > "$WORK/m7.txt" <<'PY'
import json,sys
d=json.load(open(sys.argv[1],encoding="utf-8")); p=d.get("per_class_members") or d
for m in sorted({m for v in p.values() for m in v}): print(m)
PY

log "===== ① 建 7 成员全 fp16 目录 ====="
rm -rf "$WORK/model"; mkdir -p "$WORK/model"
while read -r rid; do
  src=$(find_weight "$rid") || { log "  ❌ 缺 $rid"; exit 3; }
  "$CXR_PYTHON" - "$src" "$WORK/model/$rid.pth" <<'PY'
import sys, torch
st = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
st["model"] = {k:(v.half() if torch.is_tensor(v) and v.is_floating_point() else v) for k,v in st["model"].items()}
torch.save(st, sys.argv[2])
PY
  [ $? -eq 0 ] || exit 4
done < "$WORK/m7.txt"
cp -f "$MO/norm_stats.json" "$WORK/model/" 2>/dev/null
cp -f "$TABLE" "$WORK/model/per_class_members.json"
printf '{\n  "accel": "graph",\n  "blend_w": 0.65,\n  "alpha": 0.85,\n  "beta": 0.0,\n  "weight_dtype_on_disk": "float16",\n  "compute_dtype": "float32"\n}\n' > "$WORK/model/infer_config.json"
VOL=$(find "$WORK/model" -maxdepth 1 -type f -printf '%s\n' | awk '{s+=$1} END{print s}')
log "  体积 $VOL B = $(awk -v x="$VOL" 'BEGIN{printf "%.2f", x/1048576}') MiB（上限 500）"

log ""
log "===== ② 用这套权重出 csv（与权重同版本）====="
CSV="$OUT/emit_fp16_7.csv"
"$CXR_PYTHON" "$REPO/submit/code/predict.py" --data-root "$CXR_DATA" \
    --model-dir "$WORK/model" --per-class-json "$TABLE" \
    --blend-w 0.65 --alpha 0.85 --out "$CSV" > "$REPO/results/emit_fp16_7_emit.log" 2>&1
if [ $? -ne 0 ]; then log "  ❌ 出件失败，见 results/emit_fp16_7_emit.log"; tail -8 "$REPO/results/emit_fp16_7_emit.log" | sed 's/^/    /' | tee -a "$SUMMARY"; exit 5; fi
log "  csv $(stat -c%s "$CSV") B  sha256=$(sha256sum "$CSV" | awk '{print $1}')"

log ""
log "===== ③ 新 cost.py 官方三参数形式实测（关键：验证不再复算）====="
cd "$REPO/submit/code" || exit 6
t0=$(date +%s)
"$CXR_PYTHON" cost.py "$CSV" "$PICROOT/pictures_100" "$PICROOT/pictures_5" \
    --model-dir "$WORK/model" --data-root "$CXR_DATA" > "$REPO/results/emit_fp16_7_cost.log" 2>&1
RC=$?
t1=$(date +%s)
log "  cost rc=$RC   整脚本墙钟 $((t1 - t0)) s（这是主办方会量的东西）"
grep -E "第 [0-9] 轮|每图 3 轮|上限|比对|CONCLUSION" "$REPO/results/emit_fp16_7_cost.log" | tail -10 | sed 's/^/    /' | tee -a "$SUMMARY"

log ""
log "回传：results/emit_fp16_7_summary.txt；results/emit_fp16_7_emit.log；results/emit_fp16_7_cost.log；"
log "      $CSV（这一份要放进材料包，和上面那套权重同版本）；model/ 的字节与 sha256 见上"
echo "汇总：$SUMMARY"
