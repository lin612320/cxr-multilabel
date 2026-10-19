#!/bin/bash
# make_candidates.sh — 批次 D 跑完后，一次性生成 4 个候选提交文件
#
#   cd <仓库根>
#   bash experiments/batch_20261024_a/make_candidates.sh
#
# ⚠️ make_submission.py 只接受一个 --cache-dir，@320 与 @384 不能混。
#    本批 10 个：@320 有 8 个（01,02,04,05,06,07,08,09），@384 有 2 个（03,10）。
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

MISSING=0
for d in "$R"/*/; do
  [ -d "$d" ] || continue
  [ -f "$d/best.pth" ] || { echo "[MISSING] $d/best.pth" >&2; MISSING=$((MISSING+1)); }
done
NDIR=$(ls -d "$R"/*/ 2>/dev/null | wc -l)
echo "=============================================================="
echo "生成候选提交   批次=$BATCH_ID   目录=$NDIR   缺失=$MISSING"
echo "=============================================================="
[ "$MISSING" -gt 0 ] && { echo "[FAIL] 训练没跑完" >&2; exit 2; }

run() {
  local tag="$1"; shift
  echo ""
  echo "---------- [$tag]  ckpt 数: $#  ----------"
  "$PY" "$REPO/src/make_submission.py" \
    --ckpt "$@" \
    --cache-dir "${CACHE}" \
    --out "$SUB/$tag.csv" \
    --test-csv "$CXR_DATA/cxr_first/test.csv" \
    --batch-size 32 --workers 4
  echo "[done] $SUB/$tag.csv"
}

# ---- 候选 1：全部 8 个 @320（明确路径，不用通配符避免歧义）
CACHE="$CXR_CACHE_320"
run sub_20261025_moco_320_all8 \
  "$R"/01_resnet50_moco_resnet50_r5w_320_e10_s42/best.pth \
  "$R"/02_resnet50_moco_resnet50_r5w_320_e10_s7/best.pth \
  "$R"/04_resnet50_moco_resnet50_r5w_320_e10_s42_rs/best.pth \
  "$R"/05_resnet50_moco_resnet50_r5w_320_e20_s42/best.pth \
  "$R"/06_resnet18_moco_resnet18_r8w_320_e10_s42/best.pth \
  "$R"/07_densenet121_moco_densenet121_d1w_320_e10_s42/best.pth \
  "$R"/08_densenet121_xrvdensenet121_chex_320_e10_s42/best.pth \
  "$R"/09_densenet121_xrvdensenet121_all_320_e10_s42/best.pth

# ---- 候选 2：3 个 ResNet50（主力架构，不含重采样版）
CACHE="$CXR_CACHE_320"
run sub_20261025_moco_resnet50_3 \
  "$R"/01_resnet50_moco_resnet50_r5w_320_e10_s42/best.pth \
  "$R"/02_resnet50_moco_resnet50_r5w_320_e10_s7/best.pth \
  "$R"/05_resnet50_moco_resnet50_r5w_320_e20_s42/best.pth

# ---- 候选 3：全部 2 个 @384
CACHE="$CXR_CACHE_384"
run sub_20261025_moco_384_all2 \
  "$R"/03_resnet50_moco_resnet50_r5w_384_e14_s42/best.pth \
  "$R"/10_resnet50_moco_resnet50_r5w_384_e14_s7/best.pth

# ---- 候选 4：按 fold-0 分数自动挑 top4（@320 内）
CACHE="$CXR_CACHE_320"
echo ""
echo "---------- fold-0 排序（@320 的 8 个） ----------"
mapfile -t SORTED < <("$PY" - "$R" <<'PYEOF'
import json, sys
from pathlib import Path
r = Path(sys.argv[1])
rows = []
for d in sorted(r.iterdir()):
    m = d / "metrics.json"
    if d.is_dir() and m.exists() and "384" not in d.name:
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
run sub_20261025_moco_top4 \
  "$R/${SORTED[0]}/best.pth" \
  "$R/${SORTED[1]}/best.pth" \
  "$R/${SORTED[2]}/best.pth" \
  "$R/${SORTED[3]}/best.pth"

echo ""
echo "=============================================================="
echo "4 个候选："
ls -l "$SUB"/sub_20261025_*.csv | sed 's/^/  /'
echo "⚠️ 只生成，未上传。"
echo "=============================================================="
