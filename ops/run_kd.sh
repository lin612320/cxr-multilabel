#!/usr/bin/env bash
# 蒸馏 S1 —— 单学生（ConvNeXt-Small @320 + 22k 初始化，8 员教师）
#
# 为什么有这一轮：现役 7 员集成线上 78.06，但端到端 164 ms（A100）/≈445 ms（T4 外推），
# 硬线 100 ms ⇒ 认定不了。学生单次前向 ≈65 ms（T4 + draft 解码），是唯一能同时拿分和拿认定的组态。
#
# 纪律（与 run_night2.sh 一致）：
#   · 绝不 set -e；每步失败只记一笔
#   · 缺教师就**停**（不许少教师继续训，否则这一轮答不了「干净 teacher 蒸馏值多少」）
#   · OOM 自动减半 batch 重试一次；超时保留 best.pth
#   · 不需要任何人现场判断
#
# 用法：bash ops/run_kd.sh S1        跑 S1
#       bash ops/run_kd.sh --list    只列清单
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}" "${CXR_SPLIT:?}"

SUMMARY="$REPO/results/kd_summary.txt"
mkdir -p "$REPO/results"
log() { echo "$*" | tee -a "$SUMMARY"; }

KD_CFG="configs/kd_s_320_22k_a095.yaml"
S1_INIT="$HOME/weights/tv/convnext_small_fb_in22k_ft_in1k_tv.pth"

# 教师 = 77.89 的 7 员 + s04（全部 ImageNet 系、非医学）
TEACHERS=(
  "$REPO/submit/model/g04_densenet201_320_e10_s42_full.pth"
  "$REPO/submit/model/i05_efficientnetv2s_full_e6_grouped_hflip_s7.pth"
  "$REPO/submit/model/k01_convnext_t_320_e25_s7_full.pth"
  "$REPO/submit/model/k04_convnext_s_320_e25_s42_full.pth"
  "$REPO/submit/model/m02_convnext_t_ssl_320_e10_s42_full.pth"
  "$REPO/submit/model/t02_efficientnetv2s_full_e8_grouped_hflip_s7.pth"
  "$REPO/submit/model/w02_convnextbase_full_e10_grouped_hflip_s7.pth"
  "$REPO/results/batch_20261124_s/train/s04_maxvit224_e12_s999/best.pth"
)

[ "${1:-}" = "--list" ] && {
  echo "S1 : 蒸馏 ConvNeXt-Small@320 + 22k 初始化，8 员教师，alpha=0.95 T=2，30ep seed42（约 125 min）"
  echo "前置：8 个教师权重 + 22k 转换件必须都在，缺一个就 [BLOCKED] 不跑"
  exit 0
}

{
  echo "########## 蒸馏批 $(date '+%F %T') mode=${1:-S1} ##########"
  echo "REPO=$REPO  PY=$CXR_PYTHON"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "df: $(df -h "$HOME" | tail -1)"
} >> "$SUMMARY"

MODE="${1:-S1}"
if [ "$MODE" != "S1" ]; then log "[FATAL] 只支持 S1，收到 $MODE"; exit 2; fi

# ---------- 前置：教师与初始化权重 ----------
log "===== 前置：教师 ${#TEACHERS[@]} 个 ====="
MISS=0
for t in "${TEACHERS[@]}"; do
  if [ -s "$t" ]; then
    log "  ✅ $(basename "$t")  $(stat -c%s "$t") B  sha256=$(sha256sum "$t" | awk '{print $1}')"
  else
    log "  ❌ 缺 $t"
    MISS=$((MISS+1))
  fi
done
if [ "$MISS" -gt 0 ]; then
  log "[BLOCKED] 有 $MISS 个教师权重缺失 → 不训（少教师就答不了本轮问题）"
  log "[BLOCKED] 请停在这里回传：上面这段清单 + ls -l submit/model/"
  exit 0
fi
if [ ! -s "$S1_INIT" ]; then
  log "[BLOCKED] 缺 22k 初始化权重 $S1_INIT → 不训（本轮要的是「22k + 蒸馏」这个组合）"
  exit 0
fi
log "  ✅ 初始化 $(basename "$S1_INIT")  sha256=$(sha256sum "$S1_INIT" | awk '{print $1}')"

# ---------- 训练 ----------
halve_batch_cfg() {
  local cfg="$1" bs nb out
  bs=$(grep -m1 '^batch_size:' "$REPO/$cfg" | awk '{print $2}')
  case "$bs" in ''|*[!0-9]*) echo ""; return 0 ;; esac
  [ "$bs" -le 8 ] && { echo ""; return 0; }
  nb=$(( bs / 2 ))
  out="${cfg%.yaml}_b${nb}.yaml"
  sed "s/^batch_size:.*$/batch_size: $nb/" "$REPO/$cfg" > "$REPO/$out"
  echo "$out"
}

run_s1() {
  local tag="$1" cfg="$2" tmo="$3"
  local out="$REPO/results/$tag" logf="$REPO/results/$tag.log"
  mkdir -p "$out"
  log "[$tag] START $(date '+%F %T')  cfg=$cfg"
  local t0=$(date +%s)
  timeout "${tmo}m" "$CXR_PYTHON" "$REPO/src/train.py" \
      --config "$REPO/$cfg" --out "$out" --run-id "$tag" \
      --data-split "$CXR_SPLIT" --data-dir "$CXR_DATA" > "$logf" 2>&1
  local rc=$?; local dt=$(( ($(date +%s) - t0) / 60 ))
  log "[$tag] 墙钟=${dt}m rc=$rc"

  if [ $rc -ne 0 ]; then
    if grep -qiE 'out of memory|OutOfMemory' "$logf" 2>/dev/null && [ "$dt" -lt $(( tmo / 2 )) ]; then
      local ncfg; ncfg="$(halve_batch_cfg "$cfg")"
      if [ -n "$ncfg" ]; then
        log "[$tag] [OOM] 改用 $ncfg 重试一次"
        run_s1 "$tag" "$ncfg" "$tmo"
        return 0
      fi
    fi
    [ $rc -eq 124 ] && log "[$tag] FAIL 超时 ${tmo}m" || log "[$tag] FAIL rc=$rc"
    if [ -s "$out/best.pth" ]; then
      log "[$tag] [PARTIAL] best.pth 仍在（$(du -h "$out/best.pth" | cut -f1)），目录不要删"
    fi
    # 教师没加载上 / init_from 骨干缺口都会在这里显形，必须原样贴给人看
    grep -iE 'teacher|骨干|未初始化|RuntimeError|\u274c' "$logf" 2>/dev/null | tail -12 | sed 's/^/    /' | tee -a "$SUMMARY"
    tail -8 "$logf" 2>/dev/null | sed 's/^/    /' | tee -a "$SUMMARY"
    return 0
  fi

  "$CXR_PYTHON" - "$out/metrics.json" "$tag" "$SUMMARY" "$dt" <<'PY'
import json, sys
mp, tag, summ, mins = sys.argv[1:5]
try:
    d = json.load(open(mp, encoding="utf-8"))
except Exception as e:
    line = f"[{tag}] OK 但 metrics 读不出 {type(e).__name__}"; print(line); open(summ,"a",encoding="utf-8").write(line+"\n"); sys.exit(0)
# per_class_auc 是 dict（键 "1".."10"），不是 list —— 2026-11-09 已在本脚本里避开这个坑
per = d.get("per_class_auc") or {}
vals = [float(per[k]) for k in sorted(per, key=lambda x: int(str(x)))] if isinstance(per, dict) else []
m9 = sum(vals[:9]) / 9 if len(vals) >= 9 else float("nan")
weak = {k: round(vals[i], 4) for k, i in (("c1",0),("c4",3),("c6",5),("c8",7)) if len(vals) > 7}
line = (f"[{tag}] OK 墙钟={mins}m macro9={m9:.6f} macro10={d.get('macro_auc')} "
        f"weak={weak} best_epoch={d.get('best_epoch')} best_sha256={d.get('best_sha256')} "
        f"init_sha256={d.get('init_weights_sha256')} train_images={d.get('train_images')}")
print(line); open(summ, "a", encoding="utf-8").write(line + "\n")
PY
  log "[$tag] END $(date '+%F %T')"
}

run_s1 S1 "$KD_CFG" 210

{
  echo "########## 结束 $(date '+%F %T') ##########"
  grep -E "^\[S1\] (OK|FAIL|\[OOM\]|\[PARTIAL\])" "$SUMMARY" | tail -6 | sed 's/^/  /'
} >> "$SUMMARY" 2>&1

echo "汇总：$SUMMARY"
