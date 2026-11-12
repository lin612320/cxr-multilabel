#!/usr/bin/env bash
# 干净窗口测 78.06 那件（7 员）的真实耗时 —— 同窗口同时测 5 员作对照
#
# 为什么要重测：历史上「7 员 = 149~165 ms」是从这些数推出来的：
#     X3（3 员）93.09 ms ，X5P（5 员）83.49 ms  ⇒  3 员比 5 员还慢 9.6 ms（物理上不可能）
#     s04 边际 = X4(154.64) − X3(93.09) = 61.55 ms
# 2026-11-12 复测已证明同一件在脏窗口能测出 83.20 / 106.81 / 182.16 三个数。
# ⇒ 上面那组数不可信，判死 78.06 的依据不成立，必须重测。
#
# 本轮只做三件事，不训练、不改权重：
#   ① 找出/重出 78.06 那件（sha 2259c9e6…）与 77.32 那件（sha 3332f14b…）
#   ② 体积硬门卫（7 员 fp16 折算应约 484 MB）
#   ③ 同一个窗口里交替各测 3 次，每次全新进程
#
# 判据：7 员三次里最小值 ≤100 ms ⇒ 可以交（那就是 78.06 认定得住）；>150 判死；中间档如实报告。
# 用法：bash ops/run_measure_7of7.sh
#       bash ops/run_measure_7of7.sh --list
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}"

MO="$REPO/submit/model"
# s04 从来不在 submit/model 里（它在 model_s04 / model_x4 / zwork/m8）。
# 规则禁止改 submit/model 里的权重，所以这里**另建软链目录**，权重本体一个字节都不动。
MO7="$REPO/submit/model_m7"      # 7 员（78.06 那件）
MO5="$REPO/submit/model_m5"      # 5 员（77.32 那件）
T7="$REPO/ops/perclass_s04.json"       # 78.06 那件的逐类表（7 员，含 s04 + i05）
T5="$REPO/ops/perclass_x5p.json"       # 77.32 那件的逐类表（5 员）
OUT="$HOME/zwork/measure"
PICROOT="$HOME/zwork/pics100"
SUMMARY="$REPO/results/measure_7_summary.txt"
BLEND_W=0.65
ALPHA=0.85
SHA_7806="2259c9e6e793ca56a594023f00588d925742eb938065234bbe6cb62a53c9a4fc"
SHA_7732="3332f14b8c9717068a6586a39ae91d72957c00241651f13309041883246d68eb"
log() { echo "$*" | tee -a "$SUMMARY"; }

[ "${1:-}" = "--list" ] && {
  echo "同一个窗口：7 员（78.06 那件）测 3 次 + 5 员（77.32 那件）测 3 次"
  echo "目的：判明 78.06 到底是不是 ≤100 ms。7 员 ≤100 就交，+0.74"
  echo "预计 25~35 分钟（含最多一次重出件）；不训练、不改权重"
  exit 0
}

: > "$SUMMARY"
{
  echo "########## 7员/5员 同窗口耗时测量 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "git HEAD: $(cd "$REPO" && git rev-parse HEAD 2>/dev/null)"
} >> "$SUMMARY"
mkdir -p "$OUT"

# ---------- ① 前置：按成员名找权重，建真名软链目录 ----------
log "===== ① 前置：7 员权重 + 建软链目录 ====="
# s04 从来不在 submit/model 里，它在 model_s04 / model_x4 / zwork/m8。
# 规则禁止改 submit/model 的权重，所以另建软链目录，权重本体一个字节不动。
CANDIRS=("$REPO/submit/model" "$REPO/submit/model_s04" "$REPO/submit/model_x4"
         "$REPO/submit/model_x5c" "$REPO/submit/model_mv" "$HOME/zwork/m8")

members_of() {   # $1=逐类表 -> 打印成员并集
  "$CXR_PYTHON" - "$1" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
p = d.get("per_class_members") or d
for m in sorted({m for v in p.values() for m in v}):
    print(m)
PY
}

find_weight() {   # $1=rid -> 打印路径
  local rid="$1" d hit
  for d in "${CANDIRS[@]}"; do
    if [ -s "$d/$rid.pth" ]; then echo "$d/$rid.pth"; return 0; fi
  done
  hit=$(find "$REPO/submit" "$HOME/zwork" -maxdepth 3 -name "$rid.pth" -size +1M 2>/dev/null | head -1)
  if [ -n "$hit" ]; then echo "$hit"; return 0; fi
  return 1
}

members_of "$T7" > "$OUT/members7.txt"
members_of "$T5" > "$OUT/members5.txt"

MISS=0
while read -r rid; do
  SRC=$(find_weight "$rid") || SRC=""
  if [ -n "$SRC" ]; then
    log "  ✅ $rid  ← $SRC  $(stat -c%s "$SRC") B"
  else
    log "  ❌ 找不到 $rid.pth"; MISS=$((MISS+1))
  fi
done < "$OUT/members7.txt"
if [ "$MISS" -ne 0 ]; then log "[FATAL] 缺 $MISS 个权重，停止"; exit 3; fi

build_dir() {   # $1=目标目录 $2=成员清单文件
  local dst="$1" list="$2" rid src
  rm -rf "$dst"; mkdir -p "$dst"
  while read -r rid; do
    src=$(find_weight "$rid") || src=""
    if [ -z "$src" ]; then log "  ❌ $dst 找不到 $rid"; exit 4; fi
    ln -sf "$src" "$dst/$rid.pth"
  done < "$list"
  cp -f "$MO/norm_stats.json" "$dst/" 2>/dev/null
  log "  ✅ $dst 成员 $(ls -1 "$dst"/*.pth 2>/dev/null | wc -l) 个（软链，权重本体未动）"
}
build_dir "$MO7" "$OUT/members7.txt"
build_dir "$MO5" "$OUT/members5.txt"

# ---------- ② 找件：优先用现成的（按 sha 认） ----------
log ""
log "===== ② 找 78.06（7 员）与 77.32（5 员）那两件 ====="
find_by_sha() {   # $1=目标sha -> 打印路径
  local want="$1" c
  for c in $(find "$HOME/zwork" "$REPO/results" "$REPO/11.03作业" -name '*.csv' -size +400k 2>/dev/null | head -400); do
    [ -f "$c" ] || continue
    [ "$(sha256sum "$c" | awk '{print $1}')" = "$want" ] && { echo "$c"; return 0; }
  done
  return 1
}
CSV7=$(find_by_sha "$SHA_7806") || CSV7=""
CSV5=$(find_by_sha "$SHA_7732") || CSV5=""

if [ -n "$CSV7" ]; then
  log "  ✅ 找到 78.06 那件 $CSV7（sha 对得上，不用重出）"
else
  log "  ⚠️ 没找到 sha=$SHA_7806 的现成件，重新出一份（逐类表 perclass_s04 + blend0.65 + α0.85）"
  CSV7="$OUT/emit_7.csv"
  "$CXR_PYTHON" "$REPO/submit/code/predict.py" \
      --data-root "$CXR_DATA" --model-dir "$MO" --per-class-json "$T7" \
      --blend-w "$BLEND_W" --alpha "$ALPHA" --out "$CSV7" \
      --model-dir "$MO7" \
      > "$REPO/results/measure_emit7.log" 2>&1
  if [ $? -ne 0 ]; then
    log "  ❌ 7 员出件失败，见 results/measure_emit7.log"
    tail -12 "$REPO/results/measure_emit7.log" | sed 's/^/    /' | tee -a "$SUMMARY"
    exit 5
  fi
  GOT=$(sha256sum "$CSV7" | awk '{print $1}')
  log "  emit_7.csv sha256=$GOT"
  if [ "$GOT" = "$SHA_7806" ]; then
    log "  ✅ 与线上 78.06 那件逐字节一致 —— 复现链干净"
  else
    log "  ⚠️ 与线上 78.06 的指纹不同（期望 $SHA_7806）"
    log "     ⇒ 这份是新算的，线上分未必还是 78.06，交之前我会先看这个差异"
  fi
fi

if [ -n "$CSV5" ]; then
  log "  ✅ 找到 77.32 那件 $CSV5"
else
  log "  ⚠️ 没找到 sha=$SHA_7732 的现成件，重新出一份"
  CSV5="$OUT/emit_5.csv"
  "$CXR_PYTHON" "$REPO/submit/code/predict.py" \
      --data-root "$CXR_DATA" --model-dir "$MO" --per-class-json "$T5" \
      --blend-w "$BLEND_W" --alpha "$ALPHA" --out "$CSV5" \
      --model-dir "$MO5" \
      > "$REPO/results/measure_emit5.log" 2>&1 || { log "  ❌ 5 员出件失败"; exit 5; }
  log "  emit_5.csv sha256=$(sha256sum "$CSV5" | awk '{print $1}')"
fi

# ---------- ③ 体积硬门卫 ----------
log ""
log "===== ③ 体积硬门卫（只算 7 员并集，fp16 存储口径）====="
"$CXR_PYTHON" - "$MO7" "$T7" > "$REPO/results/measure_vol.log" 2>&1 <<'PY'
import json, sys
from pathlib import Path
import torch
mo, tj = Path(sys.argv[1]), sys.argv[2]
d = json.load(open(tj, encoding="utf-8"))
p = d.get("per_class_members") or d
rids = sorted({m for v in p.values() for m in v})
tot = 0.0
for rid in rids:
    st = torch.load(mo / f"{rid}.pth", map_location="cpu", weights_only=False)
    sd = st.get("model", st)
    n = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
    mb = n * 2 / 1e6
    tot += mb
    print(f"  {rid:<50} {mb:8.2f} MB / {mb*1e6/1024/1024:7.2f} MiB")
mib = tot * 1e6 / 1024 / 1024
print(f"  7 员 fp16 合计 {tot:.2f} MB（十进制） = {mib:.2f} MiB（1024 进制）")
print("  规则原文只写 500MB，没写单位；按主办方解压后看到的文件大小（MiB）判，")
print("  同时把十进制值一并打印，两种口径都留在证据里，不藏。")
print(f"VERDICT={'OK' if mib <= 500 else 'OVER'} MB={tot:.2f} MiB={mib:.2f}")
PY
sed 's/^/    /' "$REPO/results/measure_vol.log" | tee -a "$SUMMARY"
if grep -q "VERDICT=OK" "$REPO/results/measure_vol.log"; then
  log "  ✅ 体积门卫通过（按 MiB 口径；十进制口径见上，已如实记录）"
else
  log "  ❌ 7 员体积按 MiB 也超 500 ⇒ 78.06 体积档直接不认定"
  exit 7
fi

# ---------- ④ 同窗口交替测量 ----------
log ""
log "===== ④ 同窗口交替测（每次全新进程）====="
for run in 1 2 3; do
  for tag in 7 5; do
    if [ "$tag" = "7" ]; then CSV="$CSV7"; TB="$T7"; MD="$MO7"; else CSV="$CSV5"; TB="$T5"; MD="$MO5"; fi
    "$CXR_PYTHON" "$REPO/submit/code/cost.py" "$CSV" "$CXR_DATA" \
        "$PICROOT/pictures_100" "$PICROOT/pictures_5" \
        --model-dir "$MD" --per-class-json "$TB" \
        --blend-w "$BLEND_W" --alpha "$ALPHA" --skip-repro \
        > "$REPO/results/measure_cost_${tag}_run$run.log" 2>&1
    ROUNDS=$(grep -oE "第 [0-9] 轮 100 图均值 +[0-9.]+" "$REPO/results/measure_cost_${tag}_run$run.log" \
             | grep -oE "[0-9]+\.[0-9]+" | tr '\n' '/' )
    MEAN=$(grep -oE "每图 3 轮均值后再对 100 张平均 = [0-9]+\.[0-9]+" \
           "$REPO/results/measure_cost_${tag}_run$run.log" | tail -1 | grep -oE "[0-9]+\.[0-9]+")
    log "  第 $run 轮  成员=$tag  三轮=${ROUNDS}  官方口径=${MEAN:-NA} ms"
  done
done

# ---------- ⑤ 判据 ----------
log ""
log "===== ⑤ 判据 ====="
M7=$(grep -oE "成员=7 +三轮=[^ ]+ +官方口径=[0-9.]+" "$SUMMARY" | grep -oE "官方口径=[0-9.]+" \
     | cut -d= -f2 | sort -n | head -1)
M5=$(grep -oE "成员=5 +三轮=[^ ]+ +官方口径=[0-9.]+" "$SUMMARY" | grep -oE "官方口径=[0-9.]+" \
     | cut -d= -f2 | sort -n | head -1)
log "  7 员三次最小值 = ${M7:-NA} ms"
log "  5 员三次最小值 = ${M5:-NA} ms（对照；它线上 77.32 是认定得住的，说明测量窗口是干净的）"
if [ -z "${M7:-}" ]; then
  log "  ❌ 解析不出 7 员的读数，如实报告"
elif awk -v x="$M7" 'BEGIN{exit !(x <= 100)}'; then
  log "  ✅ 7 员 ≤100 ms ⇒ **78.06 认定得住，可以交**（+0.74）"
elif awk -v x="$M7" 'BEGIN{exit !(x <= 150)}'; then
  log "  ⚠️ 7 员落在 100~150 ms ⇒ 第二档：暂不认定 + 一次复测；复测只允许编译/算子/量化"
else
  log "  ❌ 7 员 >150 ms ⇒ 第三档，不再复测、直接不认定。78.06 判死，锁 77.32"
fi
log ""
log "回传：results/measure_7_summary.txt 全文 + results/measure_cost_{7,5}_run{1,2,3}.log + measure_vol.log"
[ -n "${CSV7:-}" ] && log "      （若重出过 7 员件，连 $CSV7 一起回传）"
echo "汇总：$SUMMARY"
