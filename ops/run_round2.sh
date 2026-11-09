#!/usr/bin/env bash
# 第二轮：换表出件（A1）+ G 系列单图耗时实测（A2）+ 回传包（A3）+ 蒸馏 S1（A4）
#
# A1 是唯一确定的增分：逐类表原来在 valid_tta（带 TTA 的评估口径）上选，
#    而 predict.py 出件不做 TTA —— 换成 valid_plain 口径重选，同成员同体积同耗时，+0.25 线上。
# A2 是唯一可能突破组合上限的动作：G1(small@512·22k) 在 c1 上 +0.023、c7 +0.016，
#    但 512 输入耗时未知（估 35.8 ms，而预算只剩 0.3 ms）。量它一次，就知道这条路是死是活。
# A3 解锁 α/blend 扫描（我现有只有 study 级概率，扫不了 blend）。
# A4 是唯一能让「单模本身更强」的路。
#
# 用法：bash ops/run_round2.sh          全跑
#       bash ops/run_round2.sh --list   只列清单
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}" "${CXR_SPLIT:?}"

MO="$REPO/submit/model"
OUT="$HOME/zwork/outr2"
PICROOT="$HOME/zwork/pics100"
SUMMARY="$REPO/results/round2_summary.txt"
mkdir -p "$REPO/results" "$OUT"
BLEND_W=0.65; ALPHA=0.85
log() { echo "$*" | tee -a "$SUMMARY"; }

[ "${1:-}" = "--list" ] && {
  echo "A1 : X5P 出件（ops/perclass_x5p.json，成员同 X5C）+ 三关验证   ~22 min  → 77.96"
  echo "A2 : G1/G2/G3/G4 单图端到端耗时实测                          ~12 min"
  echo "A3 : 打包回传 val_pred.npz(img 级) + valid 的 subject 列        ~1 min"
  echo "A4 : 蒸馏 S1（7 员教师）                                     ~125 min"
  exit 0
}

{
  echo "########## round2 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON OUT=$OUT"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
} >> "$SUMMARY"

# ---------- 计时图（复用上一轮的）----------
if [ ! -d "$PICROOT/pictures_100" ] || [ "$(ls -1 "$PICROOT/pictures_100" 2>/dev/null | wc -l)" -lt 100 ]; then
  mkdir -p "$PICROOT/pictures_100" "$PICROOT/pictures_5"
  "$CXR_PYTHON" - "$CXR_DATA" "$PICROOT" <<'PY'
import sys, shutil
from pathlib import Path
data, root = Path(sys.argv[1]), Path(sys.argv[2])
imgs = []
for d in (data / "test", data / "valid", data):
    if d.is_dir():
        imgs = [p for p in sorted(d.rglob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if len(imgs) >= 105: break
print(f"找到 {len(imgs)} 张")
for i, p in enumerate(imgs[:105]):
    shutil.copy2(p, root / ("pictures_5" if i < 5 else "pictures_100") / p.name)
PY
fi

# ================= A1：X5P 出件 + 三关 =================
log "===== A1：X5P 出件（成员与 X5C 相同，只换逐类表）====="
M5="$REPO/submit/model_x5c"
if [ ! -d "$M5" ] || [ "$(ls -1 "$M5"/*.pth 2>/dev/null | wc -l)" -lt 5 ]; then
  rm -rf "$M5"; mkdir -p "$M5"
  for rid in k01_convnext_t_320_e25_s7_full k04_convnext_s_320_e25_s42_full \
             m02_convnext_t_ssl_320_e10_s42_full \
             t02_efficientnetv2s_full_e8_grouped_hflip_s7 \
             w02_convnextbase_full_e10_grouped_hflip_s7; do
    [ -s "$MO/$rid.pth" ] && ln -sf "$MO/$rid.pth" "$M5/$rid.pth" || log "  ❌ 缺 $rid"
  done
  cp -f "$MO/norm_stats.json" "$M5/" 2>/dev/null
fi
log "  model_x5c 成员 $(ls -1 "$M5"/*.pth 2>/dev/null | wc -l) 个"

X5P="$OUT/emit_X5P.csv"
log "[X5P] 出件 START $(date '+%F %T')"
"$CXR_PYTHON" "$REPO/submit/code/predict.py" \
    --data-root "$CXR_DATA" --model-dir "$M5" \
    --per-class-json "$REPO/ops/perclass_x5p.json" \
    --blend-w "$BLEND_W" --alpha "$ALPHA" --out "$X5P" > "$REPO/results/emit_X5P.log" 2>&1
if [ $? -ne 0 ]; then
  log "[X5P] 出件 FAIL"; tail -8 "$REPO/results/emit_X5P.log" | sed 's/^/    /' | tee -a "$SUMMARY"
else
  "$CXR_PYTHON" - "$X5P" "$SUMMARY" <<'PY'
import csv, hashlib, sys
p, summ = sys.argv[1:3]
rows = list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
n = len({r["Study_id"] for r in rows}); vals = [float(r["Probability"]) for r in rows]
b = open(p, "rb").read()
ok = len(rows) == 14140 and n == 1414 and min(vals) >= 0 and max(vals) <= 1
line = (f"[X5P] 出件 OK 行={len(rows)} study={n} prob=[{min(vals):.6f},{max(vals):.6f}] "
        f"字节={len(b)} sha256={hashlib.sha256(b).hexdigest()} 自检={'PASS' if ok else 'FAIL'}")
print(line); open(summ, "a", encoding="utf-8").write(line + "\n")
PY
fi

if [ -s "$X5P" ]; then
  log "[X5P] 三关：耗时 + 全量复现（同表同后处理）"
  "$CXR_PYTHON" "$REPO/submit/code/cost.py" "$X5P" "$CXR_DATA" \
      "$PICROOT/pictures_100" "$PICROOT/pictures_5" \
      --model-dir "$M5" --per-class-json "$REPO/ops/perclass_x5p.json" \
      --blend-w "$BLEND_W" --alpha "$ALPHA" --verify-full > "$REPO/results/cost_X5P.log" 2>&1
  log "[X5P] cost rc=$?"
  grep -E "每图 3 轮|上限|\[PASS\]|\[OVER\]|REPRODUCE|最大绝对差|\[OK\]|\[FAIL\]|COST SUMMARY" \
    "$REPO/results/cost_X5P.log" | tail -14 | sed 's/^/    /' | tee -a "$SUMMARY"
fi

# ================= A2：G 系列单图耗时 =================
log "===== A2：G1/G2/G3/G4 单图端到端耗时（只测耗时，不求复现）====="
for g in G1 G2 G3 G4; do
  src=$(find "$REPO/results" -path "*/$g/best.pth" 2>/dev/null | head -1)
  if [ -z "$src" ]; then log "  [$g] 找不到 best.pth，跳过"; continue; fi
  rid="g_$(echo "$g" | tr 'A-Z' 'a-z')"
  md="$REPO/submit/model_$rid"
  rm -rf "$md"; mkdir -p "$md"
  ln -sf "$src" "$md/$rid.pth"; cp -f "$MO/norm_stats.json" "$md/" 2>/dev/null
  echo "{\"c1\": [\"$rid\"], \"c2\": [\"$rid\"], \"c3\": [\"$rid\"], \"c4\": [\"$rid\"], \"c5\": [\"$rid\"], \"c6\": [\"$rid\"], \"c7\": [\"$rid\"], \"c8\": [\"$rid\"], \"c9\": [\"$rid\"], \"c10\": [\"$rid\"]}" > "$REPO/results/_tbl_$g.json"
  log "  [$g] $src $(stat -c%s "$src") B"
  # --blend-w 0.65 会触发「局部复现跳过」分支，避免拿无混合口径硬比出假 FAIL
  "$CXR_PYTHON" "$REPO/submit/code/cost.py" "$X5P" "$CXR_DATA" \
      "$PICROOT/pictures_100" "$PICROOT/pictures_5" \
      --model-dir "$md" --per-class-json "$REPO/results/_tbl_$g.json" \
      --blend-w "$BLEND_W" > "$REPO/results/cost_$g.log" 2>&1
  log "  [$g] cost rc=$?"
  grep -E "每图 3 轮|上限|\[PASS\]|\[OVER\]|单图前向" "$REPO/results/cost_$g.log" | tail -6 | sed 's/^/      /' | tee -a "$SUMMARY"
done

# ================= A3：回传包（img 级 npz + subject 列）=================
log "===== A3：打包 val_pred.npz(img 级) + valid 的 subject 列 ====="
PKG="$REPO/results/round2_sidecar_$(date '+%Y%m%d_%H%M').tgz"
STAGE="$HOME/zwork/sidecar_$$"
mkdir -p "$STAGE"
( cd "$REPO" && find results -name val_pred.npz 2>/dev/null | while read -r f; do
    mkdir -p "$STAGE/$(dirname "$f")"; cp -f "$f" "$STAGE/$f"
  done )
"$CXR_PYTHON" - "$CXR_DATA" "$STAGE" "$REPO/splits/cv5.json" <<'PY'
import json, sys
from pathlib import Path
import pandas as pd
data, stage, split = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
csv = None
for c in (data / "train.csv", data / "valid.csv"):
    if c.exists(): csv = c; break
if csv is None:
    print("找不到 train.csv"); raise SystemExit(0)
df = pd.read_csv(csv)
cols = {c.lower(): c for c in df.columns}
need = [cols.get("study"), cols.get("subject")]
if not all(need):
    print("train.csv 里没有 study/subject 列，跳过"); raise SystemExit(0)
sub = df[[need[0], need[1]]].drop_duplicates()
sp = json.loads(split.read_text(encoding="utf-8"))
val = set(sp.get("val_studies") or [])
sub = sub[sub[need[0]].astype(str).isin(val)] if val else sub
out = stage / "valid_subject_map.csv"
sub.to_csv(out, index=False)
print(f"subject 映射行数 {len(sub)} → {out}")
PY
( cd "$STAGE" && tar czf "$PKG" . ) 2>/dev/null
if [ -s "$PKG" ]; then
  log "  ✅ $(basename "$PKG")  $(stat -c%s "$PKG") B  sha256=$(sha256sum "$PKG" | awk '{print $1}')"
  log "  内含 $(cd "$STAGE" && find . -name '*.npz' | wc -l) 个 npz + valid_subject_map.csv"
fi
rm -rf "$STAGE"

# ================= A4：蒸馏 S1 =================
log "===== A4：蒸馏 S1（7 员教师）====="
bash "$REPO/ops/run_kd.sh" S1 || log "[S1] run_kd.sh 非零退出（详见 kd_summary）"

{
  echo "########## 结束 $(date '+%F %T') ##########"
  ls -la "$OUT" 2>/dev/null | sed 's/^/  /'
  echo "回传：$OUT/emit_X5P.csv, results/round2_summary.txt, results/cost_X5P.log, results/cost_G{1,2,3,4}.log, $(basename "$PKG"), results/S1/*"
} >> "$SUMMARY" 2>&1
echo "汇总：$SUMMARY"
