#!/usr/bin/env bash
# ASL 批：k04 同配方，只把 BCE 换成 Asymmetric Loss（两个 seed）
#
# 为什么是这条（2026-11-11，搜索后定位的盲区）：
#   过去 13 个方向全在「成员组合 / 耗时 / 蒸馏 / SSL」上打转，**从没换过损失函数**。
#   而评价指标是 macro-AUC，BCE 只是代理损失；业界在 CheXpert 上直接用 AUROC loss
#   （LibAUC 官方示例就是 DenseNet121 + AUROC loss）能拉开明显差距。
#   ASL 是多标签长尾的标准做法，项目里 `AsymmetricLoss` 早就实现好了，只是从没启用过。
#   一行 config 就能试，零代码风险 —— 这是当前性价比最高的一次实验。
#
# 两个 seed 一起跑（各约 100 min，合计 ~200 min，4h 墙内）：
#   单 seed 不能下结论（G1 vs G4 的教训）。
#
# 用法：bash ops/run_asl.sh          跑两个 seed
#       bash ops/run_asl.sh --list
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}" "${CXR_SPLIT:?}"

C320="${CXR_CACHE_ROOT:-$HOME/projects/cxr-cache}/v1_320"
SUMMARY="$REPO/results/asl_summary.txt"
mkdir -p "$REPO/results"
log() { echo "$*" | tee -a "$SUMMARY"; }

[ "${1:-}" = "--list" ] && {
  echo "ASL42 : convnext_small@320 25ep seed42，loss=asl(gamma_neg4.0,gamma_pos0.0,clip0.05)，~100 min"
  echo "ASL7  : 同上 seed7（只差 seed 一行），~100 min"
  echo "对照  : k04（bce, seed42）= 0.793979（mean 口径，859 study）；G1（bce+22k@512）= 0.803274"
  exit 0
}

{
  echo "########## ASL 批 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON CACHE=$C320"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
} >> "$SUMMARY"

if [ ! -s "$C320/images.npy" ]; then
  log "[BLOCKED] 缺 v1_320 缓存（$C320/images.npy）"; exit 0
fi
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
  local rc=$?; local dt=$(( ($(date +%s) - t0) / 60 ))
  if [ $rc -ne 0 ]; then
    [ $rc -eq 124 ] && log "[$tag] FAIL 超时 ${tmo}m" || log "[$tag] FAIL rc=$rc 墙钟=${dt}m"
    [ -s "$out/best.pth" ] && log "[$tag] [PARTIAL] best.pth 仍在，目录不要删"
    tail -8 "$logf" | sed 's/^/    /' | tee -a "$SUMMARY"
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

run_one ASL42 "configs/asl_s_320_25ep.yaml"    115
run_one ASL7  "configs/asl_s_320_25ep_s7.yaml" 115

{
  echo "########## 结束 $(date '+%F %T') ##########"
  grep -E "^\[ASL" "$SUMMARY" | tail -6 | sed 's/^/  /'
  echo "对照：k04(bce,s42)=0.793978  G1(bce+22k@512)=0.803274  S1(蒸馏)=0.805708"
} >> "$SUMMARY" 2>&1
echo "汇总：$SUMMARY"
