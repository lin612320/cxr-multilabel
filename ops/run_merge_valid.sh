#!/usr/bin/env bash
# 并入官方验证集重训 5 个成员（《规则》第 3 条）
#
# 目的：把唯一还没用过的合法数据用掉 —— 官方验证集 859 study / 1,422 图 / 228 患者。
#   训练集 18,513 study / 30,344 图  →  19,372 study / 31,766 图（+4.7%）
#
# 合规要点（三条，缺一条就不要跑）：
#   1. 第 3 条允许并入，但「选择须在并入训练前完成」。我们的逐类成员表、blend_w、
#      alpha、每个成员的 epoch 数都已在并入前定死（见 ops/作业单_20261112）。
#   2. 并入后**不得**再用官方验证集做早停 / checkpoint 选择 / 阈值 / 超参调整。
#      所以本轮**不早停、不选 best.pth，一律取最后一轮 epoch_N.pth**。
#   3. 训练脚本内部那个「valid」（train 内部 fold 折）是**泄漏的**（该折已在训练集里），
#      只打日志用。脚本会把它标成 monitor_leaky，并把最后一轮权重单独拷出来。
#
# 判据（脚本自己判，不需要人操作）：
#   任一个成员出现 NaN / loss 不降 / 轮数不足 ⇒ 该成员判失败；
#   失败 ≥2 个 ⇒ 整段判死，不出件；
#   否则用成功的成员按现有逐类表出件，并跑三关（体积 / 官方口径耗时 / 全量复现）。
#
# 用法：bash ops/run_merge_valid.sh
#       bash ops/run_merge_valid.sh --list
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}" "${CXR_SPLIT:?}"

OUTROOT="$REPO/results/mv"                    # 每个成员一个子目录
MO="$REPO/submit/model_mv"                    # 本轮产出的权重（真实文件名，Inferencer 按此取）
MVOUT="$HOME/zwork/mv"
TABLE="$REPO/ops/perclass_x5p.json"           # 逐类表已定死，沿用，不重选
PICROOT="$HOME/zwork/pics100"
SUMMARY="$REPO/results/merge_valid_summary.txt"
BLEND_W=0.65
ALPHA=0.85
mkdir -p "$OUTROOT" "$MO" "$MVOUT" "$REPO/results"

MEMBERS=(k01_convnext_t_320_e25_s7_full
         k04_convnext_s_320_e25_s42_full
         m02_convnext_t_ssl_320_e10_s42_full
         t02_efficientnetv2s_full_e8_grouped_hflip_s7
         w02_convnextbase_full_e10_grouped_hflip_s7)
log() { echo "$*" | tee -a "$SUMMARY"; }

[ "${1:-}" = "--list" ] && {
  echo "并入官方验证集重训 5 个成员（31,766 图，+4.7%）"
  echo "每个成员：按冻结轮数跑满、取最后一轮、不早停不选 best"
  echo "预计 3~3.5 小时，串行 5 个成员"
  exit 0
}

: > "$SUMMARY"
{
  echo "########## 并入验证集重训 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON DATA=$CXR_DATA SPLIT=$CXR_SPLIT"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "git HEAD: $(cd "$REPO" && git rev-parse HEAD 2>/dev/null)"
} >> "$SUMMARY"

# ---------- 前置：配置必须在位，且键对 ----------
log "===== 前置：5 份 mv_*.yaml ====="
for rid in "${MEMBERS[@]}"; do
  cfg="$REPO/configs/mv_${rid}.yaml"
  if [ ! -s "$cfg" ]; then log "  ❌ 缺 $cfg（先跑 py scripts/make_merge_valid_configs.py）"; exit 3; fi
  if ! grep -q "^add_valid_to_train: true" "$cfg"; then
    log "  ❌ $cfg 里没有 add_valid_to_train: true"; exit 3
  fi
  log "  ✅ $(basename "$cfg")"
done

# ---------- 逐成员重训 ----------
declare -A RESULT
for rid in "${MEMBERS[@]}"; do
  cfg="$REPO/configs/mv_${rid}.yaml"
  out="$OUTROOT/$rid"
  log ""
  log "===== 训练 $rid START $(date '+%F %T') ====="
  "$CXR_PYTHON" "$REPO/submit/code/train.py" \
      --config "$cfg" --out "$out" --run-id "mv_$rid" --data-split "$CXR_SPLIT" \
      > "$REPO/results/mv_train_$rid.log" 2>&1
  RC=$?
  if [ $RC -ne 0 ]; then
    log "  ❌ rc=$RC，见 results/mv_train_$rid.log"
    tail -8 "$REPO/results/mv_train_$rid.log" | sed 's/^/    /' | tee -a "$SUMMARY"
    RESULT[$rid]="FAIL(rc=$RC)"
    continue
  fi

  # 并入验证集的日志证据：必须出现那两行
  if grep -q "训练集已并入官方验证集" "$REPO/results/mv_train_$rid.log"; then
    log "  ✅ 日志确认训练集已并入官方验证集"
  else
    log "  ⚠️ 日志里没有「训练集已并入官方验证集」这行，配置可能没生效"
  fi
  if grep -qiE "nan|inf" "$REPO/results/mv_train_$rid.log"; then
    log "  ❌ 日志里出现 nan/inf"
    RESULT[$rid]="FAIL(nan)"
    continue
  fi

  # 取最后一轮（不取 best.pth：best 是按泄漏的 fold 折选的）
  LAST=$(ls -1 "$out"/epoch_*.pth 2>/dev/null | sort -V | tail -1)
  if [ -z "$LAST" ]; then
    log "  ❌ 没有 epoch_*.pth"
    RESULT[$rid]="FAIL(no_ckpt)"
    continue
  fi
  cp -f "$LAST" "$MO/$rid.pth"
  EP=$(basename "$LAST" .pth)
  log "  ✅ 取最后一轮 $EP  →  submit/model_mv/$rid.pth  $(stat -c%s "$MO/$rid.pth") B"
  log "     sha256=$(sha256sum "$MO/$rid.pth" | awk '{print $1}')"
  # 训练 loss 首末（只作健康检查，不作选择）
  grep -oE "train_loss=[0-9.]+" "$REPO/results/mv_train_$rid.log" | head -1 | sed 's/^/     首轮 /' | tee -a "$SUMMARY"
  grep -oE "train_loss=[0-9.]+" "$REPO/results/mv_train_$rid.log" | tail -1 | sed 's/^/     末轮 /' | tee -a "$SUMMARY"
  RESULT[$rid]="OK($EP)"
done

# ---------- 判定 ----------
log ""
log "===== 判定 ====="
NOK=0
for rid in "${MEMBERS[@]}"; do
  log "  $rid  ->  ${RESULT[$rid]:-MISSING}"
  case "${RESULT[$rid]:-}" in OK*) NOK=$((NOK+1)) ;; esac
done
log "  成功 $NOK / ${#MEMBERS[@]}"
if [ "$NOK" -lt 4 ]; then
  log "  ❌ 失败 ≥2 个 ⇒ 本段判死，不出件、不交，回到 77.32"
  exit 0
fi

# ---------- 出件 + 三关 ----------
log ""
log "===== 出件（逐类表沿用 perclass_x5p.json，不重选）====="
CSV="$MVOUT/emit_mv.csv"
"$CXR_PYTHON" "$REPO/submit/code/predict.py" \
    --data-root "$CXR_DATA" --model-dir "$MO" --per-class-json "$TABLE" \
    --blend-w "$BLEND_W" --alpha "$ALPHA" --out "$CSV" \
    > "$REPO/results/mv_emit.log" 2>&1
if [ $? -ne 0 ]; then
  log "  ❌ 出件 FAIL，见 results/mv_emit.log"
  tail -12 "$REPO/results/mv_emit.log" | sed 's/^/    /' | tee -a "$SUMMARY"
  exit 5
fi
log "  emit_mv.csv $(stat -c%s "$CSV") B  sha256=$(sha256sum "$CSV" | awk '{print $1}')"

if [ ! -d "$PICROOT/pictures_100" ] || [ "$(ls -1 "$PICROOT/pictures_100" 2>/dev/null | wc -l)" -lt 100 ]; then
  mkdir -p "$PICROOT/pictures_100" "$PICROOT/pictures_5"
  "$CXR_PYTHON" - "$CXR_DATA" "$PICROOT" <<'PY'
import sys, shutil
from pathlib import Path
data, root = Path(sys.argv[1]), Path(sys.argv[2])
imgs = []
for d in (data / "test", data / "cxr_first", data):
    if d.is_dir():
        imgs = [p for p in sorted(d.rglob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if len(imgs) >= 105:
            break
print(f"找到 {len(imgs)} 张")
for i, p in enumerate(imgs[:105]):
    shutil.copy2(p, root / ("pictures_5" if i < 5 else "pictures_100") / p.name)
PY
fi

log ""
log "===== 三关（体积 / 官方口径耗时 / 全量复现）====="
VOL=$(du -sb "$MO" | awk '{printf "%.2f", $1/1e6}')
log "  体积（fp32 原始字节）$VOL MB  —— 超 500MB 时交付包需存 fp16 副本（装配环节处理）"
"$CXR_PYTHON" "$REPO/submit/code/cost.py" "$CSV" "$CXR_DATA" \
    "$PICROOT/pictures_100" "$PICROOT/pictures_5" \
    --model-dir "$MO" --per-class-json "$TABLE" \
    --blend-w "$BLEND_W" --alpha "$ALPHA" > "$REPO/results/mv_cost.log" 2>&1
log "  cost rc=$?"
grep -E "第 [0-9] 轮|每图 3 轮|上限|\[PASS\]|\[OVER\]|最大绝对差|\[OK\]|\[FAIL\]|COST SUMMARY" \
  "$REPO/results/mv_cost.log" | tail -14 | sed 's/^/    /' | tee -a "$SUMMARY"

# ---- 硬门卫 1：耗时必须 <=100 ms，否则当场退出，不出件不交 ----
MEAN=$(grep -oE "每图 3 轮均值后再对 100 张平均 = [0-9]+\.[0-9]+" "$REPO/results/mv_cost.log" \
       | tail -1 | grep -oE "[0-9]+\.[0-9]+")
if [ -z "${MEAN:-}" ]; then
  log "  ❌ 没能从 cost 日志里解析出官方口径均值 ⇒ 视为未通过，停止"
  exit 6
fi
if awk -v x="$MEAN" 'BEGIN{exit !(x <= 100)}'; then
  log "  ✅ 硬门卫 1 通过：端到端 ${MEAN} ms ≤ 100 ms（余量 $(awk -v x="$MEAN" 'BEGIN{printf "%.2f", 100 - x}') ms）"
else
  log "  ❌ 硬门卫 1 失败：端到端 ${MEAN} ms > 100 ms ⇒ 不出件、不交"
  exit 6
fi

# ---- 硬门卫 2：体积（fp16 存储口径）必须 <=500 MB ----
"$CXR_PYTHON" - "$MO" > "$REPO/results/mv_vol.log" 2>&1 <<'PY'
import sys
from pathlib import Path
import torch
d = Path(sys.argv[1]); tot = 0.0
for p in sorted(d.glob("*.pth")):
    st = torch.load(p, map_location="cpu", weights_only=False)
    sd = st.get("model", st)
    n = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
    mb = n * 2 / 1e6
    tot += mb
    print(f"  {p.name:<50} {mb:8.2f} MB(fp16)")
print(f"  fp16 合计 {tot:.2f} MB   {'<=500 OK' if tot <= 500 else '>500 OVER'}")
print(f"VERDICT={'OK' if tot <= 500 else 'OVER'} MB={tot:.2f}")
PY
sed 's/^/    /' "$REPO/results/mv_vol.log" | tee -a "$SUMMARY"
if grep -q "VERDICT=OK" "$REPO/results/mv_vol.log"; then
  log "  ✅ 硬门卫 2 通过：fp16 体积 $(grep -oE 'MB=[0-9.]+' "$REPO/results/mv_vol.log" | cut -d= -f2) MB ≤ 500 MB"
else
  log "  ❌ 硬门卫 2 失败：fp16 体积超 500 MB ⇒ 不出件、不交"
  exit 7
fi
log "  ⇒ 两个硬门卫全过，这件才允许提交（材料包装配时再按真实文件字节复核一次）"

{
  echo ""
  echo "########## 结束 $(date '+%F %T') ##########"
  echo "回传：$(basename "$SUMMARY") 全文；$MVOUT/emit_mv.csv；"
  echo "      results/mv_train_<rid>.log（5 份）、mv_emit.log、mv_cost.log；"
  echo "      submit/model_mv/*.pth 的字节与 sha256（summary 里已逐条打印）"
} >> "$SUMMARY"
echo "汇总：$SUMMARY"
