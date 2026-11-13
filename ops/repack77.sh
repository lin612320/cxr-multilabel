#!/usr/bin/env bash
# 重打 77.32 的包：去掉 5 成员用不到的预训练权重（densenet/maxvit），把 zip 压到 1.5GB 以内
set -u
TEAM="林子航"
PKGROOT="$HOME/zwork/pkgs"
STAGE="$PKGROOT/${TEAM}_最终提交材料"
[ -d "$STAGE" ] || { echo "[FATAL] 缺 $STAGE"; exit 2; }
PY_BIN="${CXR_PYTHON:-python3}"
rm -f "$STAGE"/pretrain_model/densenet*.pth "$STAGE"/pretrain_model/maxvit*.pth 2>/dev/null
echo "=== 保留的 pretrain 权重 ==="
ls -1 "$STAGE"/pretrain_model/*.pth 2>/dev/null | while read -r f; do echo "  $(basename "$f") $(stat -c%s "$f") B"; done
( cd "$STAGE" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt )
ZIP="$PKGROOT/${TEAM}_最终提交材料_small.zip"
rm -f "$ZIP"
"$PY_BIN" - "$PKGROOT" "${TEAM}_最终提交材料" "$ZIP" <<'PY'
import sys, zipfile, hashlib
from pathlib import Path
root, name, zp = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
src = root / name
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(src.rglob("*")):
        if p.is_file():
            z.write(p, Path(name) / p.relative_to(src))
b = zp.stat().st_size
print(f"  {zp.name}  {b} B = {b/1e9:.3f} GB  sha256={hashlib.sha256(zp.read_bytes()).hexdigest()}")
print(f"  平台上限 1.5GB => {'OK' if b <= 1.5e9 else 'OVER'}")
PY
VOL=$(find "$STAGE/model" -maxdepth 1 -type f -printf '%s\n' | awk '{s+=$1} END{print s}')
echo "推理权重 = $VOL B = $(awk -v x="$VOL" 'BEGIN{printf "%.2f", x/1048576}') MiB"
