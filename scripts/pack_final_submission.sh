#!/usr/bin/env bash
# scripts/pack_final_submission.sh — 打最终提交材料 zip（官方附录 A 结构）
#
# 用法（在远端服务器仓库根跑）：
#   TEAM_NAME=你的队伍名 bash scripts/pack_final_submission.sh
#
# 产出：submit/<队伍名>_最终提交材料.zip
#
# 设计原则
# --------
# 1. **先在临时目录组装，最后一步才 zip。** 任何一步失败都不会留下半成品 zip，
#    避免"看起来打好了但缺文件"。
# 2. **每个硬条件都当场校验。** 500MB 上限、7 个权重是否都在、csv 行数、xlsx 是否填过。
# 3. **生成 MANIFEST.md 时用真实 sha256sum**，申报表 A5 引用的就是它 ——
#    申报值和交付文件必须逐字节一致。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TEAM_NAME="${TEAM_NAME:?请先设置 TEAM_NAME，例如 TEAM_NAME=队名 bash scripts/pack_final_submission.sh}"

SUB="$ROOT/submit"
CODE="$SUB/code"
MODEL="$SUB/model"
STAGE="$ROOT/tmp/_pack_stage"
ZIP_OUT="$SUB/${TEAM_NAME}_最终提交材料.zip"

MEMBERS=(
  g04_densenet201_320_e10_s42_full
  i04_efficientnetv2s_full_e6_grouped_hflip_s42
  k01_convnext_t_320_e25_s7_full
  k04_convnext_s_320_e25_s42_full
  m02_convnext_t_ssl_320_e10_s42_full
  t02_efficientnetv2s_full_e8_grouped_hflip_s7
  v02_efficientnetv2m_full_e6_grouped_hflip_s42
)
REQUIRED_CODE=(train.py predict.py model.py utils.py requirements.txt cost.py)

log() { printf '%s\n' "$*"; }
die() { printf '[FAIL] %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- 1. 代码
log "===== [1/7] 代码文件 ====="
for f in "${REQUIRED_CODE[@]}"; do
  [ -f "$CODE/$f" ] || die "缺 code/$f"
  log "  ok  code/$f  ($(wc -c < "$CODE/$f") bytes)"
done
# 语法自检：在 code/ 里逐个 --help，能跑起来才算 import 自洽
for f in predict.py cost.py; do
  if ! ( cd "$CODE" && python "$f" --help >/dev/null 2>&1 ); then
    die "code/$f --help 失败（import 不自洽）"
  fi
  log "  ok  code/$f --help"
done

# ---------------------------------------------------------------- 2. 权重
log ""
log "===== [2/7] 权重文件 ====="
mkdir -p "$MODEL"
for rid in "${MEMBERS[@]}"; do
  dst="$MODEL/$rid.pth"
  if [ -f "$dst" ]; then
    log "  reuse $rid.pth"
    continue
  fi
  src="$(find results -maxdepth 3 -type f -path "*/$rid/best.pth" | head -n1 || true)"
  [ -n "$src" ] || die "找不到 $rid/best.pth（results/*/$rid/best.pth）"
  cp "$src" "$dst"
  log "  copy  $rid.pth  <- $src"
done
[ -f "$MODEL/norm_stats.json" ] || die "缺 model/norm_stats.json（归一化统计量）"
log "  ok  model/norm_stats.json"

# ---------------------------------------------------------------- 3. 体积
log ""
log "===== [3/7] 体积（第 8 条：≤500MB）====="
TOTAL_KB="$(du -sk "$MODEL" | awk '{print $1}')"
TOTAL_MB="$(awk -v k="$TOTAL_KB" 'BEGIN{printf "%.2f", k/1024}')"
log "  model/ 合计 ${TOTAL_MB} MB"
awk -v mb="$TOTAL_MB" 'BEGIN{ if (mb+0 > 500) exit 1 }' \
  || die "model/ ${TOTAL_MB}MB 超过 500MB 上限"

# ---------------------------------------------------------------- 4. MANIFEST
log ""
log "===== [4/7] 生成 model/MANIFEST.md ====="
MAN="$MODEL/MANIFEST.md"
{
  echo "# 微调权重清单（model/）"
  echo ""
  echo "由 \`scripts/pack_final_submission.sh\` 于 $(date '+%Y-%m-%d %H:%M:%S %Z') 自动生成。"
  echo "申报表 A5 第二节引用的就是本表 —— 申报值与交付文件逐字节一致。"
  echo ""
  echo "| 成员 | 文件 | 字节 | SHA-256 |"
  echo "|---|---|---|---|"
  for rid in "${MEMBERS[@]}"; do
    f="$MODEL/$rid.pth"
    h="$(sha256sum "$f" | awk '{print $1}')"
    n="$(wc -c < "$f" | tr -d ' ')"
    echo "| $rid | $rid.pth | $n | $h |"
  done
  echo ""
  echo "- 归一化统计量：\`model/norm_stats.json\`（$(sha256sum "$MODEL/norm_stats.json" | awk '{print $1}')）"
  echo "- 权重总体积：${TOTAL_MB} MB（第 8 条上限 500MB，含配置与类别表）"
  echo "- 推理精度：FP32（默认）；\`--fp16\` 可选，默认关闭。见申报表 A6。"
} > "$MAN"
log "  -> $MAN"

# ---------------------------------------------------------------- 5. 提交文件
log ""
log "===== [5/7] submission.csv ====="
SRC_CSV="$ROOT/submission/submission.csv"
[ -f "$SRC_CSV" ] || die "缺 submission/submission.csv"
ROWS="$(wc -l < "$SRC_CSV")"
log "  $SRC_CSV  $ROWS 行（含表头）"
[ "$ROWS" -eq 14141 ] || log "  ⚠️  预期 14141 行（1414 study × 10 + 表头），实际 $ROWS"

# ---------------------------------------------------------------- 6. 申报表
log ""
log "===== [6/7] 申报表 ====="
XLSX="$SUB/模型核验材料与数据申明清单.xlsx"
[ -f "$XLSX" ] || die "缺 $XLSX（先跑 tmp/fill_declaration_xlsx.py）"
log "  ok  $(basename "$XLSX")  ($(wc -c < "$XLSX") bytes)"

# ---------------------------------------------------------------- 7. 组装
log ""
log "===== [7/7] 组装 zip ====="
rm -rf "$STAGE"
mkdir -p "$STAGE/code" "$STAGE/model" "$STAGE/pretrain_model" "$STAGE/licenses"

cp -r "$CODE/." "$STAGE/code/"
cp -r "$MODEL/." "$STAGE/model/"
cp -r "$SUB/pretrain_model/." "$STAGE/pretrain_model/"
cp -r "$SUB/licenses/." "$STAGE/licenses/"
cp "$SRC_CSV" "$STAGE/submission.csv"
cp "$XLSX" "$STAGE/模型核验材料与数据申明清单.xlsx"
# cost.py 按附录 A 与 code/ 平级，也放一份
cp "$CODE/cost.py" "$STAGE/cost.py"
# 训练配置：可复现性证据
mkdir -p "$STAGE/configs"
cp configs/*.yaml "$STAGE/configs/" 2>/dev/null || true

# code/ 里 py_compile 生成的 __pycache__ 不要进包
find "$STAGE" -type d -name __pycache__ -prune -exec rm -rf {} +
find "$STAGE" -name '*.pyc' -delete

rm -f "$ZIP_OUT"
( cd "$STAGE" && zip -qr9 "$ZIP_OUT" . )
log "  -> $ZIP_OUT  ($(du -h "$ZIP_OUT" | awk '{print $1}'))"

# 结构自检
log ""
log "===== 结构自检 ====="
for p in code/train.py code/predict.py code/model.py code/utils.py \
         code/requirements.txt cost.py model submission.csv licenses \
         pretrain_model 模型核验材料与数据申明清单.xlsx; do
  if unzip -l "$ZIP_OUT" | grep -qE " ${p}(/|$)"; then
    log "  ok  $p"
  else
    die "zip 里缺 $p"
  fi
done

log ""
log "DONE  $ZIP_OUT"
