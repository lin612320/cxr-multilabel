#!/usr/bin/env bash
# 今晚出件批（零训练）：把 78.08 那次「k01→s04 换血」的机制，用代码重算的方式做干净
#
# 为什么零训练就能出件：
#   77.89 那件用的是 w02 逐类表（c1/c3/c5/c10 里都有 k01）。
#   2026-11-06 那次 78.08 的真实机制 = 把这 4 个类的 k01 换成 s04（MaxViT e12 s999，
#   单模 0.803144 vs k01 0.791569，单模分差 +0.0116），线上 +0.18。
#   那次是在成品 csv 上做加减，所以复算不出来；这里换成「换成员 + 代码从原图重算」。
#   体积 484.04 MiB（479.11 − 53.08 + 58.01），合规。
#
# 纪律：
#   · 绝不 set -e；每一步失败只记一笔继续
#   · 不需要任何人现场判断：s04 找得到就走 E2，找不到自动改出 E4
#   · 预登记提交件写在最后：SUBMIT = <哪个文件>，不靠事后再选
#   · 三个候选各约 13 分钟，合计 ~40 分钟，满足「一轮 ≥40 分钟」
#
# 用法：bash ops/run_emit_night3.sh           全跑
#       bash ops/run_emit_night3.sh --list    只列清单
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}"

MO="$REPO/submit/model"
MD="$REPO/submit/model_s04"
OUT="$HOME/zwork/out"
SUMMARY="$REPO/results/emit_night3_summary.txt"
mkdir -p "$REPO/results" "$OUT"

log() { echo "$*" | tee -a "$SUMMARY"; }

S04="s04_maxvit224_e12_s999"

[ "${1:-}" = "--list" ] && {
  echo "PRE : 找 s04 权重 → 建 model_s04（软链）→ 生成 ops/perclass_s04.json"
  echo "E1  : w02 集 + blend0.65 + α0.85（对照，应≈77.89 那件）  ~13 min"
  echo "E2  : s04 集 + blend0.65 + α0.85（预登记提交件）           ~13 min"
  echo "E3  : s04 集 + blend0.65 + α0.80                           ~13 min"
  echo "E4  : w02 集 + blend0.65 + α0.80（s04 缺失时的替补）        ~13 min"
  exit 0
}

{
  echo "########## 出件批 $(date '+%F %T') ##########"
  echo "REPO=$REPO  PY=$CXR_PYTHON"
  echo "out=$OUT"
} >> "$SUMMARY"

# ---------------- PRE：找 s04 权重 ----------------
log "===== PRE：定位 s04 权重 ====="
S04_PTH=""
for cand in "$MO/$S04.pth" $(find "$REPO/results" -name "best.pth" -path "*s04*" 2>/dev/null | head -5); do
  [ -s "$cand" ] && { S04_PTH="$cand"; break; }
done
if [ -z "$S04_PTH" ]; then
  log "  ⚠️ 没找到 s04 权重（既不在 submit/model 也不在 results/*s04*/best.pth）"
  log "  ⚠️ 本批自动改出 E1（对照）+ E4（w02 α0.80），跳过 E2/E3"
else
  log "  ✅ s04 权重：$S04_PTH  $(stat -c%s "$S04_PTH" 2>/dev/null) B"
fi

# ---------------- PRE：建 model_s04（软链 + s04 本体）----------------
log "===== PRE：建 $MD ====="
rm -rf "$MD"; mkdir -p "$MD"
copied=0
for p in "$MO"/*.pth; do
  [ -e "$p" ] || continue
  b=$(basename "$p")
  [ "$b" = "$S04.pth" ] && continue
  ln -sf "$p" "$MD/$b" && copied=$((copied+1))
done
log "  已链 $copied 个现役成员"
if [ -n "$S04_PTH" ]; then
  ln -sf "$S04_PTH" "$MD/$S04.pth" && log "  已链 s04"
fi
cp -f "$MO/norm_stats.json" "$MD/" 2>/dev/null && log "  已拷 norm_stats.json"
ls -la "$MD" | tail -12 | sed 's/^/    /' | tee -a "$SUMMARY"

# ---------------- PRE：生成 s04 表 ----------------
log "===== PRE：生成 ops/perclass_s04.json ====="
"$CXR_PYTHON" "$REPO/scripts/make_perclass_s04.py" \
    --base "$REPO/ops/perclass_w02.json" --out "$REPO/ops/perclass_s04.json" \
    2>&1 | tee -a "$SUMMARY"
S04_JSON_OK=$?
[ -s "$REPO/ops/perclass_s04.json" ] && S04_JSON_OK=0 || S04_JSON_OK=1

# ---------------- 出件 ----------------
emit_one() {
  local tag="$1" json="$2" alpha="$3" mdir="$4"
  local out="$OUT/emit_n3_${tag}.csv"
  local logf="$REPO/results/emit_n3_${tag}.log"
  log "[$tag] START $(date '+%F %T')  json=$(basename "$json") alpha=$alpha"
  local t0=$(date +%s)
  "$CXR_PYTHON" "$REPO/submit/code/predict.py" \
      --data-root "$CXR_DATA" --model-dir "$mdir" \
      --per-class-json "$json" --fp16 \
      --blend-w 0.65 --alpha "$alpha" --out "$out" > "$logf" 2>&1
  local rc=$?; local dt=$(( ($(date +%s)-t0)/60 ))
  if [ $rc -ne 0 ]; then
    log "[$tag] FAIL rc=$rc 墙钟=${dt}m"
    tail -8 "$logf" | sed 's/^/    /' | tee -a "$SUMMARY"
    return 0
  fi
  "$CXR_PYTHON" - "$out" "$tag" "$SUMMARY" "$dt" <<'PY'
import csv, hashlib, sys
p, tag, summ, mins = sys.argv[1:5]
rows = list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
n_study = len({r["Study_id"] for r in rows})
vals = [float(r["Probability"]) for r in rows]
b = open(p, "rb").read()
sha = hashlib.sha256(b).hexdigest()
ok = (len(rows) == 14140 and n_study == 1414 and min(vals) >= 0 and max(vals) <= 1)
line = (f"[{tag}] OK 墙钟={mins}m 行={len(rows)} study={n_study} "
        f"prob=[{min(vals):.6f},{max(vals):.6f}] 字节={len(b)} sha256={sha} 自检={'PASS' if ok else 'FAIL'}")
print(line); open(summ, "a", encoding="utf-8").write(line + "\n")
PY
  log "[$tag] END $(date '+%F %T')"
}

# E1 对照（w02 集）—— 应与已提交的 77.89 那件同族
emit_one E1_w02_a085 "$REPO/ops/perclass_w02.json" 0.85 "$MO"

# E2/E3 只在 s04 齐备时出
SUBMIT=""
if [ -n "$S04_PTH" ] && [ "$S04_JSON_OK" = "0" ]; then
  emit_one E2_s04_a085 "$REPO/ops/perclass_s04.json" 0.85 "$MD"
  emit_one E3_s04_a080 "$REPO/ops/perclass_s04.json" 0.80 "$MD"
  SUBMIT="emit_n3_E2_s04_a085.csv"
else
  log "  s04 或表不可用 → 改出 E4"
  emit_one E4_w02_a080 "$REPO/ops/perclass_w02.json" 0.80 "$MO"
  SUBMIT="emit_n3_E4_w02_a080.csv"
fi

# ---------------- 预登记提交件 ----------------
{
  echo "=================================================================="
  echo "预登记提交件（不靠事后再选）：$SUBMIT"
  echo "理由：78.08 那次的真实机制就是 k01→s04 换血（单模 +0.0116，线上 +0.18），"
  echo "      这一件是它的干净实现：换成员 + 代码从原图重算 + 484.04 MiB 合规。"
  echo "      若 s04 不可用，则用 E4（w02 + α0.80，α0.80 在 2026-11-03 有过线上 +0.16 的实测）。"
  echo
  echo "取件路径（SCOW 文件管理可直接下载）："
  ls -la "$OUT"/emit_n3_*.csv 2>/dev/null | sed 's/^/  /'
  echo
  echo "汇总："
  grep -E "^\[E[0-9]\] (OK|FAIL)" "$SUMMARY" | sed 's/^/  /'
} >> "$SUMMARY" 2>&1

echo "汇总：$SUMMARY"
grep -E "^预登记提交件" -A3 "$SUMMARY" | tail -4
