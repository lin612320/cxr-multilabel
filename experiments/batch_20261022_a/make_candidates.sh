#!/bin/bash
# make_candidates.sh — 训练全部跑完后，一次性生成 3 个候选提交文件
#
#   cd <仓库根>
#   bash experiments/batch_20261022_a/make_candidates.sh
#
# ⚠️ make_submission.py 只接受一个 --cache-dir，所以 @320 与 @384 不能混。
#    本批 10 个模型：@320 有 7 个（01,02,04,05,06,07,08），@384 有 3 个（03,09,10）。
#
# 只生成文件，不上传。上传由林子航决定（每天 1 次）。
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

PY="${CXR_PYTHON:-python3}"
R="$REPO/results/$BATCH_ID"
SUB="$REPO/submission"
mkdir -p "$SUB"

# ---- 前置：10 个 best.pth 都要在
MISSING=0
for d in "$R"/*/; do
  [ -d "$d" ] || continue
  if [ ! -f "$d/best.pth" ]; then
    echo "[MISSING] $d/best.pth" >&2
    MISSING=$((MISSING + 1))
  fi
done
NDIR=$(ls -d "$R"/*/ 2>/dev/null | wc -l)
echo "=============================================================="
echo "生成候选提交文件   批次=$BATCH_ID   目录数=$NDIR   缺失=$MISSING"
echo "=============================================================="
if [ "$MISSING" -gt 0 ]; then
  echo "[FAIL] 有 $MISSING 个 run 缺 best.pth，训练没跑完。" >&2
  exit 2
fi

run() {
  local tag="$1"; shift
  local out="$SUB/$tag.csv"
  echo ""
  echo "---------- [$tag] ----------"
  echo "ckpt 数: $#"
  "$PY" "$REPO/src/make_submission.py" \
    --ckpt "$@" \
    --cache-dir "${CACHE}" \
    --out "$out" \
    --test-csv "$CXR_DATA/cxr_first/test.csv" \
    --batch-size 32 --workers 4
  echo "[done] $out"
}

# ============ 候选 1：全部 7 个 @320 ============
CACHE="$CXR_CACHE_320"
run sub_20261022_xrv_320_all7 \
  "$R/01_dn121_xrv_all_320_e10_s42/best.pth" \
  "$R/02_dn121_xrv_all_320_e20_s42/best.pth" \
  "$R/04_dn121_xrv_chex_320_e10_s42/best.pth" \
  "$R/05_dn121_xrv_nih_320_e10_s42/best.pth" \
  "$R/06_dn121_xrv_pc_320_e10_s42/best.pth" \
  "$R/07_dn121_xrv_all_320_e10_s7/best.pth" \
  "$R/08_dn121_xrv_all_320_e10_s42_rs/best.pth"

# ============ 候选 2：4 个权重变体（同架构、只差预训练源）============
# 这是"最干净"的多样性来源：all / chex / nih / pc 四种预训练
CACHE="$CXR_CACHE_320"
run sub_20261022_xrv_variants4 \
  "$R/01_dn121_xrv_all_320_e10_s42/best.pth" \
  "$R/04_dn121_xrv_chex_320_e10_s42/best.pth" \
  "$R/05_dn121_xrv_nih_320_e10_s42/best.pth" \
  "$R/06_dn121_xrv_pc_320_e10_s42/best.pth"

# ============ 候选 3：全部 3 个 @384 ============
CACHE="$CXR_CACHE_384"
run sub_20261022_xrv_384_all3 \
  "$R/03_dn121_xrv_all_384_e14_s42/best.pth" \
  "$R/09_dn121_xrv_chex_384_e14_s42/best.pth" \
  "$R/10_dn121_xrv_all_384_e14_s7/best.pth"

# ============ 候选 4：按 fold-0 分数自动挑 top4（@320 内）============
CACHE="$CXR_CACHE_320"
echo ""
echo "---------- 按 fold-0 分数排序（@320 的 7 个） ----------"
mapfile -t SORTED < <("$PY" - "$R" <<'PYEOF'
import json, sys
from pathlib import Path
r = Path(sys.argv[1])
rows = []
for d in sorted(r.iterdir()):
    m = d / "metrics.json"
    if d.is_dir() and m.exists():
        j = json.load(open(m, encoding="utf-8"))
        rows.append((j.get("macro_auc", -1), d.name))
rows.sort(reverse=True)
for auc, name in rows:
    print(f"{auc:.6f}  {name}", file=sys.stderr)
for _, name in rows[:4]:
    print(name)
PYEOF
)
echo "top4: ${SORTED[*]}"

run sub_20261022_xrv_top4 \
  "$R/${SORTED[0]}/best.pth" \
  "$R/${SORTED[1]}/best.pth" \
  "$R/${SORTED[2]}/best.pth" \
  "$R/${SORTED[3]}/best.pth"

echo ""
echo "=============================================================="
echo "4 个候选已生成于 submission/ :"
ls -l "$SUB"/sub_20261022_xrv_*.csv | sed 's/^/  /'
echo ""
echo "⚠️ 全部只生成文件，未上传。上传由林子航决定。"
echo "=============================================================="
