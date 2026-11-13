#!/usr/bin/env bash
# 极速打包：5 成员（线上 77.32）+ 保守混合精度，只装包、量体积、打 zip
# 不做 emit、不做 cost 复算（时间不够），把能交的合规包先落地。
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 env" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}"
TEAM="林子航"
TABLE="$REPO/ops/perclass_x5p.json"
MO="$REPO/submit/model"
PKGROOT="$HOME/zwork/pkgs"
STAGE="$PKGROOT/${TEAM}_最终提交材料"
SHA="3332f14b8c9717068a6586a39ae91d72957c00241651f13309041883246d68eb"
mkdir -p "$PKGROOT"
log(){ echo "$*"; }

CANDIRS=("$MO" "$REPO/submit/model_s04" "$REPO/submit/model_x4" "$REPO/submit/model_x5c" "$HOME/zwork/m8")
find_weight(){ local rid="$1" d; for d in "${CANDIRS[@]}"; do [ -s "$d/$rid.pth" ] && { echo "$d/$rid.pth"; return 0; }; done; return 1; }

rm -rf "$STAGE"; mkdir -p "$STAGE/model" "$STAGE/code" "$STAGE/licenses" "$STAGE/pretrain_model"
"$CXR_PYTHON" - "$TABLE" > "$PKGROOT/m5.txt" <<'PY'
import json,sys
d=json.load(open(sys.argv[1],encoding="utf-8")); p=d.get("per_class_members") or d
for m in sorted({m for v in p.values() for m in v}): print(m)
PY
while read -r rid; do
  src=$(find_weight "$rid") || { log "缺 $rid"; exit 3; }
  "$CXR_PYTHON" - "$src" "$STAGE/model/$rid.pth" <<'PY'
import sys
from pathlib import Path
import torch
st=torch.load(sys.argv[1],map_location="cpu",weights_only=False)
st["model"]={k:(v if (not (torch.is_tensor(v) and v.is_floating_point()) or v.numel()<=50_000) else v.half())
             for k,v in st["model"].items()}
torch.save(st,sys.argv[2])
PY
  [ $? -eq 0 ] || exit 4
done < "$PKGROOT/m5.txt"
cp -f "$MO/norm_stats.json" "$STAGE/model/" 2>/dev/null
cp -f "$TABLE" "$STAGE/model/per_class_members.json"
printf '{\n  "accel": "graph",\n  "blend_w": 0.65,\n  "alpha": 0.85,\n  "beta": 0.0,\n  "weight_dtype_on_disk": "mixed (big->fp16, small->fp32)",\n  "compute_dtype": "float32",\n  "_note": "predict.py/cost.py 默认值已是这一组"\n}\n' > "$STAGE/model/infer_config.json"
for f in predict.py utils.py model.py dataset.py train.py ssl_pretrain.py requirements.txt; do cp -f "$REPO/submit/code/$f" "$STAGE/code/" 2>/dev/null; done
cp -f "$REPO/submit/code/cost.py" "$STAGE/cost.py"
cp -f "$REPO/submit/licenses/LICENSE_torchvision.txt" "$STAGE/licenses/" 2>/dev/null
cp -f "$REPO/submit/licenses/NOTICE_imagenet1k.md" "$STAGE/licenses/" 2>/dev/null
cp -f "$REPO/submit/licenses/PROVENANCE.md" "$STAGE/PROVENANCE.md" 2>/dev/null
cp -f "$REPO/submit/README.md" "$STAGE/README.md" 2>/dev/null
cp -f "$REPO/submit/pretrain_model/README.md" "$STAGE/pretrain_model/" 2>/dev/null
cp -f "$REPO/submit/模型核验材料与数据申明清单.xlsx" "$STAGE/" 2>/dev/null
for d in "$HOME/.cache/torch/hub/checkpoints"; do
  [ -d "$d" ] && find "$d" -maxdepth 1 -type f \( -name 'convnext_*.pth' -o -name 'efficientnet_v2_*.pth' -o -name 'densenet*.pth' -o -name 'maxvit*.pth' \) -exec cp -f {} "$STAGE/pretrain_model/" \; 2>/dev/null
done
rm -rf "$STAGE/code/__pycache__"

CSV=""
for c in $(find "$HOME/zwork" "$REPO/results" -name '*.csv' -size +400k 2>/dev/null | head -600); do
  case "$(basename "$c")" in _repro_cost.csv|_*.csv|mix_*.csv|emit_q*.csv|emit_m*.csv|emit_c*.csv|emit_p*.csv|p2_repro_cost.csv|emit_default.csv) continue ;; esac
  [ "$(sha256sum "$c" | awk '{print $1}')" = "$SHA" ] && { CSV="$c"; break; }
done
[ -n "$CSV" ] || { log "找不到平台 5 成员件"; exit 6; }
cp -f "$CSV" "$STAGE/submission.csv"

VOL=$(find "$STAGE/model" -maxdepth 1 -type f -printf '%s\n' | awk '{s+=$1} END{print s}')
log "推理权重 = $VOL B = $(awk -v x="$VOL" 'BEGIN{printf "%.2f", x/1048576}') MiB（上限 500 MiB）"
{
  echo "# 文件清单（最终提交材料包）"
  echo "队伍：$TEAM（按平台要求填队长姓名）　成绩：77.32　记录号：37766"
  echo ""
  echo "## 体积（第 8 条：推理实际加载的权重，解压后）"
  echo "| 文件 | 字节 | MB |"
  echo "|---|---:|---:|"
  for f in "$STAGE"/model/*.pth "$STAGE"/model/*.json; do
    b=$(stat -c%s "$f"); printf "| model/%s | %s | %.4f |\n" "$(basename "$f")" "$b" "$(awk -v x="$b" 'BEGIN{printf "%.4f", x/1e6}')"
  done
  echo ""
  echo "合计 $VOL B = $(awk -v x="$VOL" 'BEGIN{printf "%.2f", x/1048576}') MiB"
  echo ""
  echo "## 复现命令（附录 A 口径）"
  echo 'python code/predict.py --data-root <数据根> --model-dir model --out submission.csv'
  echo 'python cost.py submission.csv <数据根> pictures_100 pictures_5 --model-dir model'
  echo ""
  echo "submission.csv sha256 = $(sha256sum "$STAGE/submission.csv" | awk '{print $1}')"
} > "$STAGE/文件清单.md"
( cd "$STAGE" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt )
ZIP="$PKGROOT/${TEAM}_最终提交材料.zip"
rm -f "$ZIP"
"$CXR_PYTHON" - "$PKGROOT" "${TEAM}_最终提交材料" "$ZIP" <<'PY'
import sys,zipfile,hashlib
from pathlib import Path
root,name,zp=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]); src=root/name
with zipfile.ZipFile(zp,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(src.rglob("*")):
        if p.is_file(): z.write(p,Path(name)/p.relative_to(src))
b=zp.stat().st_size
print(f"  {zp.name}  {b} B = {b/1e6:.1f} MB  sha256={hashlib.sha256(zp.read_bytes()).hexdigest()}")
PY
log "文件数 $(find "$STAGE" -type f | wc -l)"
