#!/usr/bin/env bash
# 无人值守流水线：合成数据 + fold-0 选模 + 换架构（2026-11-11 夜）
#
# 一轮一个 sbatch（4 小时墙），用 afterany 串起来，挂了也能自己往下走。
# 每个 mode 都自带前置检查、失败跳过、汇总，不需要人盯。
#
# 用法：
#   bash ops/run_unattended.sh --list
#   bash ops/run_unattended.sh ddpm      # A：类别条件 DDPM 训练（~4.6h）
#   bash ops/run_unattended.sh sample    # B：采样稀有类合成图（~40min）
#   bash ops/run_unattended.sh synth     # C：用合成图重训分类器（~100min）
#   bash ops/run_unattended.sh fold0     # D：fold-0 选模（~100min）
#   bash ops/run_unattended.sh swin      # E：Swin-V2-B（~120min）
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}" "${CXR_SPLIT:?}"

C320="${CXR_CACHE_ROOT:-$HOME/projects/cxr-cache}/v1_320"
TRAIN_CSV="$CXR_DATA/cxr_first/train.csv"
[ -f "$TRAIN_CSV" ] || TRAIN_CSV="$CXR_DATA/train.csv"
DDPM_DIR="$REPO/results/ddpm"
SUMMARY="$REPO/results/unattended_summary.txt"
mkdir -p "$REPO/results" "$DDPM_DIR"
log() { echo "$*" | tee -a "$SUMMARY"; }

MODE="${1:-}"
[ "$MODE" = "--list" ] && {
  echo "ddpm   : DDPM 训练 60ep，320，条件=类别 multi-hot，max-hours 3.6    ~3.7h"
  echo "sample : 采样 c1/c2/c3/c4 各 300 张（DDIM 50 步）                    ~40min"
  echo "synth  : 合成图混入训练（第三类数据源，仅训练用）                     ~100min"
  echo "fold0  : 用 fold-0（3703 study）选模，替代 859 study 的官方 valid     ~100min"
  echo "swin   : Swin-V2-B@320 16ep（换架构族）                              ~120min"
  exit 0
}

{
  echo "########## unattended $(date '+%F %T') mode=$MODE ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON CACHE=$C320 TRAIN_CSV=$TRAIN_CSV"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
} >> "$SUMMARY"

[ -s "$C320/images.npy" ] || { log "[BLOCKED] 缺缓存 $C320"; exit 0; }
[ -s "$TRAIN_CSV" ] || { log "[BLOCKED] 找不到 train.csv（试过 $CXR_DATA/cxr_first/train.csv 与 $CXR_DATA/train.csv）"; exit 0; }
log "  ✅ 缓存 $(du -sh "$C320" | cut -f1)  train.csv $(stat -c%s "$TRAIN_CSV") B"

# ---------------- A：DDPM 训练 ----------------
if [ "$MODE" = "ddpm" ]; then
  log "===== A：DDPM 训练（60ep，320，条件=类别）====="
  "$CXR_PYTHON" "$REPO/src/ddpm_synth.py" train \
      --cache-dir "$C320" --train-csv "$TRAIN_CSV" \
      --out "$DDPM_DIR/ddpm_cxr.pth" --size 320 --epochs 60 \
      --batch-size 16 --lr 2e-4 --workers 3 --max-hours 3.6 --resume \
      > "$REPO/results/ddpm_train.log" 2>&1
  rc=$?
  log "  ddpm train rc=$rc"
  grep -E "^\[ddpm\]" "$REPO/results/ddpm_train.log" | tail -12 | sed 's/^/    /' | tee -a "$SUMMARY"
  [ -s "$DDPM_DIR/ddpm_cxr.pth" ] && log "  ✅ 权重 $(stat -c%s "$DDPM_DIR/ddpm_cxr.pth") B sha256=$(sha256sum "$DDPM_DIR/ddpm_cxr.pth" | awk '{print $1}')"
  [ -s "$DDPM_DIR/ddpm_cxr.resume.pth" ] && log "  断点仍在，可再跑 ddpm 续训"
fi

# ---------------- B：采样合成图 ----------------
if [ "$MODE" = "sample" ]; then
  if [ ! -s "$DDPM_DIR/ddpm_cxr.pth" ]; then
    log "[BLOCKED] 没有 $DDPM_DIR/ddpm_cxr.pth（ddpm 那轮未完成），采样无从谈起"
    exit 0
  fi
  log "===== B：采样 c1/c2/c3/c4 各 300 张（DDIM 50 步）====="
  "$CXR_PYTHON" "$REPO/src/ddpm_synth.py" sample \
      --ckpt "$DDPM_DIR/ddpm_cxr.pth" --classes 1,2,3,4 --per-class 300 \
      --out-dir "$DDPM_DIR/synth" --size 320 --ddim-steps 50 \
      > "$REPO/results/ddpm_sample.log" 2>&1
  log "  sample rc=$?"
  grep -E "^\[ddpm\]" "$REPO/results/ddpm_sample.log" | tail -6 | sed 's/^/    /' | tee -a "$SUMMARY"
  log "  生成 $(ls -1 "$DDPM_DIR/synth"/*.png 2>/dev/null | wc -l) 张"
fi

# ---------------- C：合成图混入训练（本轮**不做**）----------------
# 说明：把合成图混进训练需要改 train.py 的数据集组装（ConcatDataset 会破坏
# study_labels_from / compute_pos_weight 等对 CXRDataset 的依赖），风险高。
# 本轮只产出合成图，等 DDPM 训完、人看过质量、再决定怎么用。
if [ "$MODE" = "synth" ]; then
  NSYN=$(ls -1 "$DDPM_DIR/synth"/*.png 2>/dev/null | wc -l)
  log "  [跳过] synth 模式本轮不执行（避免改 train.py 引入新 bug）；当前已有合成图 $NSYN 张"
  log "  合成图在 $DDPM_DIR/synth，请先抽样看一眼质量再决定是否混入训练"
  exit 0
fi

# ---------------- D：fold-0 选模 ----------------
if [ "$MODE" = "fold0" ]; then
  log "===== D：fold-0 选模（3703 study，噪声约为 859 study 的一半）====="
  "$CXR_PYTHON" "$REPO/src/train.py" \
      --config "$REPO/configs/fold0_s_320_25ep.yaml" --out "$REPO/results/FOLD0" \
      --run-id FOLD0 --data-split "$CXR_SPLIT" --data-dir "$CXR_DATA" --cache-dir "$C320" \
      > "$REPO/results/FOLD0.log" 2>&1
  rc=$?
  log "  fold0 train rc=$rc"
  if [ $rc -ne 0 ]; then tail -10 "$REPO/results/FOLD0.log" | sed 's/^/    /' | tee -a "$SUMMARY"; fi
  grep -E "best|macro" "$REPO/results/FOLD0.log" | tail -8 | sed 's/^/    /' | tee -a "$SUMMARY"
fi

# ---------------- E：Swin-V2-B ----------------
if [ "$MODE" = "swin" ]; then
  log "===== E：Swin-V2-B@320 16ep（换架构族，第一次试）====="
  "$CXR_PYTHON" "$REPO/src/train.py" \
      --config "$REPO/configs/swinv2b_320_16ep.yaml" --out "$REPO/results/SWINB" \
      --run-id SWINB --data-split "$CXR_SPLIT" --data-dir "$CXR_DATA" --cache-dir "$C320" \
      > "$REPO/results/SWINB.log" 2>&1
  rc=$?
  log "  swin rc=$rc"
  if [ $rc -ne 0 ]; then tail -10 "$REPO/results/SWINB.log" | sed 's/^/    /' | tee -a "$SUMMARY"; fi
  "$CXR_PYTHON" - "$REPO/results/SWINB/metrics.json" "$SUMMARY" <<'PY'
import json, sys
mp, summ = sys.argv[1:3]
try:
    d = json.load(open(mp, encoding="utf-8"))
except Exception as e:
    line = f"[SWINB] 读不出 metrics（{type(e).__name__}）"; print(line); open(summ,"a",encoding="utf-8").write(line+"\n"); sys.exit(0)
per = d.get("per_class_auc") or {}
vals = [float(per[k]) for k in sorted(per, key=lambda x: int(str(x)))] if isinstance(per, dict) else []
m9 = sum(vals[:9])/9 if len(vals) >= 9 else float("nan")
line = f"[SWINB] OK macro9={m9:.6f} macro10={d.get('macro_auc')}"
print(line); open(summ, "a", encoding="utf-8").write(line + "\n")
PY
fi

{
  echo "########## 结束 $(date '+%F %T') ##########"
  grep -E "^\[(ddpm|SYNTH|FOLD0|SWINB)\]|✅ 权重|生成 " "$SUMMARY" | tail -8 | sed 's/^/  /'
} >> "$SUMMARY" 2>&1
echo "汇总：$SUMMARY"
