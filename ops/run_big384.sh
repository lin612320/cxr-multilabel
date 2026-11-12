#!/usr/bin/env bash
# 大骨干 x 高分辨率 x 长训（唯一没跑过、又合规、又装得进 100ms 的一维）
#
# 历史事实：base 这一档只在 320 / 10 轮上跑过（w02），然后就记成「容量过拟合」。
# 用 10 轮 + 320 给一个大骨干下这个结论，混淆了「容量」和「训练预算」。
# 本轮的变量只有两个：size 320->384、epochs 10->20（或 18）。lr/wd/batch/增广/种子照抄。
#
# 合规：两个模型都是 torchvision ImageNet-1k 官方权重（非医学、BSD-3、非 gated）。
# 本轮**不并入**验证集：valid_official: true 表示训练用全部 train、官方验证集只做监控
# 并存 val_pred.npz。此时验证集仍可用于选择（并入是下一轮的事），选完再并入才合规。
#
# 产出：每个模型的 best.pth、val_pred.npz（官方 859 study 的逐图概率）、逐类 AUC
#
# 用法：bash ops/run_big384.sh
#       bash ops/run_big384.sh --list
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}" "${CXR_SPLIT:?}"

CACHE384="${CXR_CACHE_384:-$HOME/projects/cxr-cache/v1_384}"
OUTROOT="$REPO/results/big384"
SUMMARY="$REPO/results/big384_summary.txt"
mkdir -p "$OUTROOT" "$REPO/results"
log() { echo "$*" | tee -a "$SUMMARY"; }

RUNS=(
  "b1_convnextbase_384_e20_s7|$REPO/configs/big_cb384_20ep_s7.yaml"
  "b2_effv2m_384_e18_s42|$REPO/configs/big_ev2m384_18ep_s42.yaml"
)

[ "${1:-}" = "--list" ] && {
  echo "两个大骨干 @384：convnext_base 20ep seed7 / efficientnet_v2_m 18ep seed42"
  echo "变量只有 size 和 epochs；其余照抄 w02 配置"
  echo "预计：建 384 缓存 20~30 min + 每个模型 1.5~2 h，合计 4~4.5 h"
  exit 0
}

: > "$SUMMARY"
{
  echo "########## 大骨干@384 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON DATA=$CXR_DATA CACHE384=$CACHE384"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "git HEAD: $(cd "$REPO" && git rev-parse HEAD 2>/dev/null)"
} >> "$SUMMARY"

# ---------- ① 384 缓存：有就用，没有就建 ----------
log "===== ① 384 缓存 ====="
export CXR_CACHE_384="$CACHE384"
_ok_cache() {   # $1=目录
  [ -d "$1" ] || return 1
  "$CXR_PYTHON" - "$1" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
for name in ("meta.json", "index.json"):
    p = d / name
    if p.exists():
        try:
            m = json.loads(p.read_text())
        except Exception:
            continue
        sz = m.get("size") or m.get("img_size")
        if sz is None and isinstance(m.get("args"), dict):
            sz = m["args"].get("size")
        if sz is not None and int(sz) == 384:
            sys.exit(0)
        sys.exit(1)
sys.exit(1)
PY
}
if _ok_cache "$CACHE384"; then
  log "  ✅ 已有 384 缓存 $CACHE384"
else
  FOUND=""
  for c in "$HOME"/projects/cxr-cache/*384*; do
    [ -d "$c" ] || continue
    if _ok_cache "$c"; then FOUND="$c"; break; fi
  done
  if [ -n "$FOUND" ]; then
    CACHE384="$FOUND"; export CXR_CACHE_384="$CACHE384"
    log "  ✅ 找到现成 384 缓存 $CACHE384"
  else
    log "  ⚠️ 没有 384 缓存，开始生成：$CACHE384（预计 20~30 分钟）"
    "$CXR_PYTHON" "$REPO/scripts/make_cache.py" --data "$CXR_DATA" \
        --out "$CACHE384" --size 384 --workers 8 > "$REPO/results/make_cache384.log" 2>&1
    if [ $? -ne 0 ]; then
      log "  ❌ 建缓存失败，见 results/make_cache384.log"
      tail -10 "$REPO/results/make_cache384.log" | sed 's/^/    /' | tee -a "$SUMMARY"
      exit 3
    fi
    log "  ✅ 缓存建好 $(du -sh "$CACHE384" | awk '{print $1}')"
  fi
fi
log "  CXR_CACHE_384=$CXR_CACHE_384"

# ---------- ② 逐个训练 ----------
declare -A RES
for item in "${RUNS[@]}"; do
  RID="${item%%|*}"; CFG="${item#*|}"
  out="$OUTROOT/$RID"
  log ""
  log "===== 训练 $RID START $(date '+%F %T') ====="
  log "  配置 $(basename "$CFG")  sha256=$(sha256sum "$CFG" | awk '{print $1}')"
  "$CXR_PYTHON" "$REPO/submit/code/train.py" \
      --config "$CFG" --out "$out" --run-id "$RID" --data-split "$CXR_SPLIT" \
      > "$REPO/results/big384_$RID.log" 2>&1
  RC=$?
  if [ $RC -ne 0 ]; then
    log "  ❌ rc=$RC，见 results/big384_$RID.log"
    tail -10 "$REPO/results/big384_$RID.log" | sed 's/^/    /' | tee -a "$SUMMARY"
    RES[$RID]="FAIL(rc=$RC)"; continue
  fi
  if grep -qiE "nan|inf" "$REPO/results/big384_$RID.log"; then
    log "  ❌ 日志出现 nan/inf"; RES[$RID]="FAIL(nan)"; continue
  fi
  BEST=$(grep -oE "最佳 epoch=[0-9]+" "$REPO/results/big384_$RID.log" | tail -1)
  MACRO=$(grep -oE "val_macro_auc=[0-9.]+" "$REPO/results/big384_$RID.log" | tail -1)
  log "  ✅ $RID  $BEST  $MACRO"
  grep -E "per-class AUC" "$REPO/results/big384_$RID.log" | tail -1 | sed 's/^/    /' | tee -a "$SUMMARY"
  grep -oE "train_loss=[0-9.]+" "$REPO/results/big384_$RID.log" | tail -1 | sed 's/^/     末轮 /' | tee -a "$SUMMARY"
  if [ -s "$out/val_pred.npz" ]; then
    log "  ✅ val_pred.npz $(stat -c%s "$out/val_pred.npz") B  sha256=$(sha256sum "$out/val_pred.npz" | awk '{print $1}')"
    RES[$RID]="OK"
  else
    log "  ❌ 没有 val_pred.npz（我本地算不了逐类表，这一件用不上）"
    RES[$RID]="FAIL(no_npz)"
  fi
  if [ -s "$out/best.pth" ]; then
    log "     best.pth $(stat -c%s "$out/best.pth") B  sha256=$(sha256sum "$out/best.pth" | awk '{print $1}')"
  fi
done

# ---------- ③ 汇总 ----------
log ""
log "===== 汇总 ====="
NOK=0
for item in "${RUNS[@]}"; do
  RID="${item%%|*}"
  log "  $RID -> ${RES[$RID]:-MISSING}"
  case "${RES[$RID]:-}" in OK) NOK=$((NOK+1)) ;; esac
done
log "  成功 $NOK / ${#RUNS[@]}"
if [ "$NOK" -eq 0 ]; then
  log "  ❌ 两个都没成 ⇒ 这一维当场判死，回到并入验证集那一轮"
else
  log "  ⇒ 有 val_pred.npz 的模型都回传，我在本地把它们加进逐类表重搜一遍，"
  log "     能涨就并入现有 5 员件，涨不了就只用并入验证集那轮的结果"
fi

{
  echo ""
  echo "########## 结束 $(date '+%F %T') ##########"
  echo "回传：$(basename "$SUMMARY") 全文；results/big384_<rid>.log 两份；"
  echo "      results/big384/<rid>/val_pred.npz 与 best.pth 的字节与 sha256（summary 已打印）"
} >> "$SUMMARY"
echo "汇总：$SUMMARY"
