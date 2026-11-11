#!/usr/bin/env bash
# 正例过采样批（pos_balanced）：k04 同配方，只改采样；两个 seed
#
# 为什么换这条（2026-11-11）：
#   ASL 两个 seed 都崩了：ASL42 epoch15 train_loss=nan 终止、best val_macro_auc 只有 0.7691；
#   ASL7 epoch21 nan、best 0.7510 —— 远低于 k04 的 0.793979，且 AMP 下 ASL 数值不稳定。
#   ⇒ 换一个理论更硬、数值更稳的方向：**正例过采样**。
#   依据：AUC 是逐类排序指标，对「逐类单调变换」免疫 ⇒ pos_weight/logit adjustment 无效；
#         但**改训练数据分布**会真的改变模型，AUC 会动，且规则第 4 条明文允许重采样。
#
# 用法：bash ops/run_pb.sh          跑两个 seed
#       bash ops/run_pb.sh --list
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}" "${CXR_SPLIT:?}"

C320="${CXR_CACHE_ROOT:-$HOME/projects/cxr-cache}/v1_320"
SUMMARY="$REPO/results/pb_summary.txt"
mkdir -p "$REPO/results"
log() { echo "$*" | tee -a "$SUMMARY"; }

[ "${1:-}" = "--list" ] && {
  echo "PB42 : convnext_small@320 25ep seed42，bce + resample=pos_balanced(boost1.0)，~95 min"
  echo "PB7  : 同上 seed7（只差 seed 一行），~95 min"
  echo "对照 : k04(bce, seed42, mean 口径)=0.793979；ASL 已判死（0.7691 / 0.7510，且 NaN）"
  exit 0
}

{
  echo "########## PB 批 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON CACHE=$C320"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
} >> "$SUMMARY"

[ -s "$C320/images.npy" ] || { log "[BLOCKED] 缺 v1_320 缓存"; exit 0; }
log "  ✅ 缓存 $C320 $(du -sh "$C320" | cut -f1)"

run_one() {
  local tag="$1" cfg="$2" tmo="$3"
  local out="$REPO/results/$tag" logf="$REPO/results/$tag.log"
  mkdir -p "$out"
  log "[$tag] START $(date '+%F %T')  cfg=$cfg"
  local t0=$(date +%s)
  timeout "${tmo}m" "$CXR_PYTHON" "$REPO/src/train.py" \
      --config "$REPO/$cfg" --out "$out" --run-id "$tag" \
      --data-split "$CXR_SPLIT" --data-dir "$CXR_DATA" --cache-dir "$C320" > "$logf" 2>&1
  local rc=$?; local dt=$(( ($(date +%s)-t0)/60 ))
  if [ $rc -ne 0 ]; then
    [ $rc -eq 124 ] && log "[$tag] FAIL 超时 ${tmo}m" || log "[$tag] FAIL rc=$rc 墙钟=${dt}m"
    [ -s "$out/best.pth" ] && log "[$tag] [PARTIAL] best.pth 仍在，目录不要删"
    tail -10 "$logf" | sed 's/^/    /' | tee -a "$SUMMARY"
    return 0
  fi
  "$CXR_PYTHON" - "$out/metrics.json" "$tag" "$SUMMARY" "$dt" <<'PY'
import json, sys
mp, tag, summ, mins = sys.argv[1:5]
try:
    d = json.load(open(mp, encoding="utf-8"))
except Exception as e:
    line = f"[{tag}] OK 但 metrics 读不出 {type(e).__name__}"
    print(line); open(summ, "a", encoding="utf-8").write(line + "\n"); sys.exit(0)
per = d.get("per_class_auc") or {}
vals = [float(per[k]) for k in sorted(per, key=lambda x: int(str(x)))] if isinstance(per, dict) else []
m9 = sum(vals[:9]) / 9 if len(vals) >= 9 else float("nan")
weak = {k: round(vals[i], 4) for k, i in (("c1",0),("c4",3),("c6",5),("c8",7)) if len(vals) > 7}
line = (f"[{tag}] OK 墙钟={mins}m macro9={m9:.6f} macro10={d.get('macro_auc')} "
        f"weak={weak} best_sha256={d.get('best_sha256')}")
print(line); open(summ, "a", encoding="utf-8").write(line + "\n")
PY
  log "[$tag] END $(date '+%F %T')"
}

run_one PB42 "configs/pb_s_320_25ep.yaml"    110
run_one PB7  "configs/pb_s_320_25ep_s7.yaml" 110

{
  echo "########## 结束 $(date '+%F %T') ##########"
  grep -E "^\[PB" "$SUMMARY" | tail -6 | sed 's/^/  /'
  echo "对照：k04(bce,s42)=0.793979；ASL 已判死"
} >> "$SUMMARY" 2>&1
echo "汇总：$SUMMARY"
