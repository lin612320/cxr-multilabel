#!/usr/bin/env bash
# 终局三选一：X3P（3 员）/ X5C（5 员）/ 蒸馏 S1 —— 每件都做完整合规验证
#
# 为什么要一锅出：队长要「三个都试，都要做完整合规性验证」。三件的耗时都不长
# （GPU 节点上出件 5~9 min/件），装进一个 4 小时作业里正合适。
#
# 每件必须过的三关（缺一不可）：
#   ① 体积 ≤500 MiB（fp16 实际加载 + norm_stats）
#   ② 耗时 ≤100 ms（cost.py 官方口径：100 张 × batch=1 × 3 轮，含读图→出结果）
#   ③ cost.py 与 csv 逐值一致（**必须 --verify-full**：本轮件带 blend0.65 + α0.85，
#      局部复现的口径做不到 study 内 mean/max 混合与患者平滑，比了只会是假 FAIL）
#
# 用法：bash ops/run_final3.sh          全跑
#       bash ops/run_final3.sh --list   只列清单
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}" "${CXR_SPLIT:?}"

MO="$REPO/submit/model"
OUT="$HOME/zwork/outf3"
PICROOT="$HOME/zwork/pics100"
SUMMARY="$REPO/results/final3_summary.txt"
mkdir -p "$REPO/results" "$OUT"

BLEND_W=0.65
ALPHA=0.85
log() { echo "$*" | tee -a "$SUMMARY"; }

[ "${1:-}" = "--list" ] && {
  echo "A : 出 X3P（3 员逐类选优，预估 77.94 / 94 ms）"
  echo "B : 出 X5C（5 员逐类选优，预估 77.99 / 99.7 ms ⚠️贴线）"
  echo "V : 两件各做 --verify-full 复现 + 官方口径耗时"
  echo "K : 蒸馏 S1（small@320 + 22k + 8 员教师，α0.95 T2，~125 min）"
  exit 0
}

{
  echo "########## final3 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON OUT=$OUT"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
} >> "$SUMMARY"

# ---------- 建成员目录（软链，不动 submit/model/）----------
build_dir() {
  local d="$1"; shift
  rm -rf "$d"; mkdir -p "$d"
  for rid in "$@"; do
    [ -s "$MO/$rid.pth" ] && ln -sf "$MO/$rid.pth" "$d/$rid.pth" || log "  ❌ 缺 $rid"
  done
  cp -f "$MO/norm_stats.json" "$d/" 2>/dev/null
  log "  $d 成员 $(ls -1 "$d"/*.pth 2>/dev/null | wc -l) 个"
}
log "===== 建成员目录 ====="
build_dir "$REPO/submit/model_x3p" \
  t02_efficientnetv2s_full_e8_grouped_hflip_s7 \
  g04_densenet201_320_e10_s42_full \
  w02_convnextbase_full_e10_grouped_hflip_s7
build_dir "$REPO/submit/model_x5c" \
  k01_convnext_t_320_e25_s7_full \
  k04_convnext_s_320_e25_s42_full \
  m02_convnext_t_ssl_320_e10_s42_full \
  t02_efficientnetv2s_full_e8_grouped_hflip_s7 \
  w02_convnextbase_full_e10_grouped_hflip_s7

# ---------- 体积实测 ----------
log "===== ① 体积实测（fp16，推理实际加载）====="
"$CXR_PYTHON" - "$REPO/submit/model_x3p" "$REPO/submit/model_x5c" "$SUMMARY" <<'PY'
import sys
from pathlib import Path
import torch
lines = []
for tag, d in (("X3P", Path(sys.argv[1])), ("X5C", Path(sys.argv[2]))):
    if not d.exists() or not any(d.glob("*.pth")):
        lines.append(f"[{tag}] 目录空，跳过"); continue
    tot = 0.0
    for p in sorted(d.glob("*.pth")):
        st = torch.load(p, map_location="cpu", weights_only=False)
        sd = st.get("model", st)
        n = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
        mb = n * 2 / 1024 / 1024
        tot += mb
        lines.append(f"[{tag}]   {p.name:<52}{mb:8.2f} MiB")
    for e in d.glob("*.json"):
        tot += e.stat().st_size / 1024 / 1024
    lines.append(f"[{tag}] 合计 {tot:.2f} MiB  {'✅≤500' if tot <= 500 else '❌超500'}")
txt = "\n".join(lines); print(txt); open(sys.argv[3], "a", encoding="utf-8").write(txt + "\n")
PY

# ---------- 出件 ----------
emit_one() {
  local tag="$1" json="$2" mdir="$3"
  local out="$OUT/emit_${tag}.csv" logf="$REPO/results/emit_${tag}.log"
  log "[$tag] 出件 START $(date '+%F %T')"
  local t0=$(date +%s)
  "$CXR_PYTHON" "$REPO/submit/code/predict.py" \
      --data-root "$CXR_DATA" --model-dir "$mdir" \
      --per-class-json "$json" --blend-w "$BLEND_W" --alpha "$ALPHA" \
      --out "$out" > "$logf" 2>&1
  local rc=$?; local dt=$(( ($(date +%s)-t0)/60 ))
  if [ $rc -ne 0 ]; then log "[$tag] 出件 FAIL rc=$rc 墙钟=${dt}m"; tail -8 "$logf" | sed 's/^/    /' | tee -a "$SUMMARY"; return 0; fi
  "$CXR_PYTHON" - "$out" "$tag" "$SUMMARY" "$dt" <<'PY'
import csv, hashlib, sys, collections
p, tag, summ, mins = sys.argv[1:5]
rows = list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
n = len({r["Study_id"] for r in rows}); vals = [float(r["Probability"]) for r in rows]
b = open(p, "rb").read()
ok = len(rows) == 14140 and n == 1414 and min(vals) >= 0 and max(vals) <= 1
line = (f"[{tag}] 出件 OK 墙钟={mins}m 行={len(rows)} study={n} "
        f"prob=[{min(vals):.6f},{max(vals):.6f}] 字节={len(b)} "
        f"sha256={hashlib.sha256(b).hexdigest()} 自检={'PASS' if ok else 'FAIL'}")
print(line); open(summ, "a", encoding="utf-8").write(line + "\n")
PY
  log "[$tag] 出件 END $(date '+%F %T')"
}

# ---------- 准备 100 张计时图 ----------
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
print("pictures_5", len(list((root/'pictures_5').iterdir())),
      "pictures_100", len(list((root/'pictures_100').iterdir())))
PY
fi

# ---------- ② + ③ 耗时 + 全量复现 ----------
verify_one() {
  local tag="$1" json="$2" mdir="$3" csv="$4"
  [ -s "$csv" ] || { log "[$tag] 没有 csv，跳过验证"; return 0; }
  local logf="$REPO/results/cost_${tag}.log"
  log "[$tag] ②③ 耗时+全量复现 START $(date '+%F %T')"
  "$CXR_PYTHON" "$REPO/submit/code/cost.py" "$csv" "$CXR_DATA" \
      "$PICROOT/pictures_100" "$PICROOT/pictures_5" \
      --model-dir "$mdir" --per-class-json "$json" \
      --blend-w "$BLEND_W" --alpha "$ALPHA" --verify-full > "$logf" 2>&1
  local rc=$?
  log "[$tag] cost rc=$rc"
  grep -E "每图 3 轮|上限|\[PASS\]|\[OVER\]|REPRODUCE|最大绝对差|\[OK\]|\[FAIL\]|不一致|COST SUMMARY" "$logf" \
    | tail -20 | sed 's/^/    /' | tee -a "$SUMMARY"
}

# A/B 先出件
emit_one X3P "$REPO/ops/perclass_x3p.json" "$REPO/submit/model_x3p"
emit_one X5C "$REPO/ops/perclass_x5c.json" "$REPO/submit/model_x5c"

# 再验证
verify_one X3P "$REPO/ops/perclass_x3p.json" "$REPO/submit/model_x3p" "$OUT/emit_X3P.csv"
verify_one X5C "$REPO/ops/perclass_x5c.json" "$REPO/submit/model_x5c" "$OUT/emit_X5C.csv"

# ---------- K：蒸馏 S1 ----------
if [ "${RUN_KD:-1}" = "1" ]; then
  log "===== K：蒸馏 S1 ====="
  bash "$REPO/ops/run_kd.sh" S1 || log "[S1] run_kd.sh 返回非零（详见 kd_summary）"
fi

{
  echo "########## 结束 $(date '+%F %T') ##########"
  ls -la "$OUT" 2>/dev/null | sed 's/^/  /'
  echo "回传：$OUT/emit_X3P.csv, emit_X5C.csv, results/final3_summary.txt, results/cost_X3P.log, results/cost_X5C.log, results/S1/*"
} >> "$SUMMARY" 2>&1
echo "汇总：$SUMMARY"
