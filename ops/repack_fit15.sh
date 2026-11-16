#!/usr/bin/env bash
# 只换包内 cost.py / utils.py / data/test.csv，然后重打 zip（不动权重、不重出件）
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 env" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}"
SRC="$HOME/zwork/fp16_7_out/林子航_最终提交材料_fit15.zip"
OUTZIP="$HOME/zwork/fp16_7_out/林子航_最终提交材料_fixed.zip"
[ -s "$SRC" ] || { echo "[FATAL] 缺 $SRC"; exit 3; }
W="$HOME/zwork/repack"; rm -rf "$W"; mkdir -p "$W"
"$CXR_PYTHON" - "$SRC" "$W" <<'PY'
import sys, zipfile
from pathlib import Path
with zipfile.ZipFile(sys.argv[1]) as f: f.extractall(sys.argv[2])
print("  已解包")
PY
ROOT="$W/林子航_最终提交材料"
[ -d "$ROOT" ] || { echo "[FATAL] 包内目录名不对"; ls "$W"; exit 4; }
cp -f "$REPO/submit/code/cost.py"  "$ROOT/cost.py"
cp -f "$REPO/submit/code/cost.py"  "$ROOT/code/cost.py"
cp -f "$REPO/submit/code/utils.py" "$ROOT/code/utils.py"
cp -f "$REPO/submit/code/predict.py" "$ROOT/code/predict.py"
mkdir -p "$ROOT/data"
[ -f "$REPO/submit/code/data/test.csv" ] && cp -f "$REPO/submit/code/data/test.csv" "$ROOT/data/test.csv"
echo "  cost.py 里是否含 study 级聚合修复: $(grep -c "postprocess_study(mats" "$ROOT/cost.py")"
"$CXR_PYTHON" - "$ROOT" <<'PY'
import sys, hashlib
from pathlib import Path
d = Path(sys.argv[1])
with open(d/"SHA256SUMS.txt", "w", encoding="utf-8") as fh:
    for p in sorted(d.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            fh.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(d)}\n")
print("  校验和已重算")
PY
rm -f "$OUTZIP"
"$CXR_PYTHON" - "$W" "林子航_最终提交材料" "$OUTZIP" <<'PY'
import sys, zipfile, hashlib
from pathlib import Path
root, name, zp = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); src = root / name
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(src.rglob("*")):
        if p.is_file(): z.write(p, Path(name) / p.relative_to(src))
b = zp.stat().st_size
print(f"  ZIP {zp}  {b} B = {b/1e9:.3f} GB  sha256={hashlib.sha256(zp.read_bytes()).hexdigest()}")
print(f"  上限1.5GB => {'OK' if b <= 1.5e9 else 'OVER'}")
PY
VOL=$(find "$ROOT/model" -maxdepth 1 -type f -printf '%s\n' | awk '{s+=$1} END{print s}')
echo "  推理权重 $VOL B = $(awk -v x="$VOL" 'BEGIN{printf "%.2f", x/1048576}') MiB"
echo "  包内 csv sha256: $(sha256sum "$ROOT/submission.csv" | awk '{print $1}')"
