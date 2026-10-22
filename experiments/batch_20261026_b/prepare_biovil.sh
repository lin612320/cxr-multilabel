#!/bin/bash
# prepare_biovil.sh — 在 L2 上准备 BioViL-T 的 resnet50 权重（幂等，可重复跑）
#
# 为什么不把 98MB 权重塞进 git：仓库会被撑爆。改成在节点上下载 + 本地转换。
# 源已验证（2026-10-22）：
#   HF 官方 LFS oid = sha256 = b2399d73dc2a68b9f3a1950e864ae0ecd24093fb07aa459d7e65807ebdc0fb77
#   大小 109,745,561 字节
#   huggingface.co 直连在本机被 DNS 污染，用 hf-mirror.com（官方镜像）
set -euo pipefail

: "${CXR_DATA:?需要先 source l2_paths.env}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"

DIR="$REPO/weights/biovil"
SRC="$DIR/biovil_t_image_model_proj_size_128.pt"
OUT="$DIR/biovil_t_resnet50.pth"
EXPECT="b2399d73dc2a68b9f3a1950e864ae0ecd24093fb07aa459d7e65807ebdc0fb77"
URL="https://hf-mirror.com/microsoft/BiomedVLP-BioViL-T/resolve/main/biovil_t_image_model_proj_size_128.pt"

mkdir -p "$DIR"

if [ -f "$OUT" ]; then
  echo "✅ 已存在转换后的权重：$OUT（$(du -h "$OUT" | cut -f1)），跳过"
  exit 0
fi

if [ ! -f "$SRC" ]; then
  echo "[prep] 下载 BioViL-T 图像编码器（约 105MB）..."
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 3 --retry-delay 5 -o "$SRC.part" "$URL"
  else
    "${CXR_PYTHON:-python3}" - "$URL" "$SRC.part" <<'PY'
import sys, urllib.request
urllib.request.urlretrieve(sys.argv[1], sys.argv[2])
PY
  fi
  mv "$SRC.part" "$SRC"
fi

echo "[prep] 校验 sha256..."
GOT="$(sha256sum "$SRC" | cut -d' ' -f1)"
if [ "$GOT" != "$EXPECT" ]; then
  echo "[FAIL] sha256 不匹配" >&2
  echo "  期望 $EXPECT" >&2
  echo "  实际 $GOT" >&2
  echo "  文件不完整或被篡改，删掉重下：rm -f $SRC" >&2
  exit 2
fi
echo "✅ sha256 与 HF 官方 LFS oid 一致"

echo "[prep] 转换成 torchvision resnet50 格式..."
"${CXR_PYTHON:-python3}" "$REPO/scripts/convert_biovil_weights.py" \
  --src "$SRC" --out "$OUT"

echo "[prep] 完成：$OUT"
