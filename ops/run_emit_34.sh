#!/usr/bin/env bash
# 3 员 / 4 员 出件 + 一致性 + 耗时实测（2026-11-09）
#
# 目标（队长原话）：这一轮结束要看到**完全合规**的 3 成员和 4 成员的预估分数。
# 所以本轮不只出件，还要把三个合规判据的实测证据一起带回来：
#   ① 体积 ≤500 MiB（按推理实际加载的权重算 fp16 字节）
#   ② 耗时 ≤100 ms（官方口径：100 张 × batch=1 × 3 轮，含读图→出结果，cost.py）
#   ③ cost.py 与 submission.csv 逐张一致（门槛 4）
#
# 顺序按队长要求：**先出 X4（4 员），再出 X3（3 员）**。
# X4 里多出来的 s04（maxvit@224）有两个未知：valid 分数与单图前向耗时（全解码预算只剩 6.03 ms），
# 所以 X4 是「先出、后判」——实测超线就淘汰，不交。
#
# 纪律同前：绝不 set -e；失败只记一笔继续；不需要任何人现场判断。
#
# 用法：bash ops/run_emit_34.sh          全跑
#       bash ops/run_emit_34.sh --list   只列清单
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}"

MO="$REPO/submit/model"
M3="$REPO/submit/model_x3"
M4="$REPO/submit/model_x4"
OUT="$HOME/zwork/out34"
SUMMARY="$REPO/results/emit_x34_summary.txt"
mkdir -p "$REPO/results" "$OUT"

BLEND_W=0.65
ALPHA=0.85
T02="t02_efficientnetv2s_full_e8_grouped_hflip_s7"
G04="g04_densenet201_320_e10_s42_full"
W02="w02_convnextbase_full_e10_grouped_hflip_s7"
S04="s04_maxvit224_e12_s999"

log() { echo "$*" | tee -a "$SUMMARY"; }

[ "${1:-}" = "--list" ] && {
  echo "PRE : 定位 s04 权重 → 建 model_x3 / model_x4 → 体积实测"
  echo "X4  : 4 员（t02+g04+w02+s04）blend0.65 α0.85 全解码   ~50 min（先做）"
  echo "X3  : 3 员（t02+g04+w02）      同后处理                ~50 min"
  echo "COST: cost.py 跑 X4 / X3，官方口径 100 张 × 3 轮（耗时 + 与 csv 逐张一致性）"
  echo "NPZ : 打包回传 s04 的 results/**/val_pred.npz（本地算 X4 分数的唯一原料）"
  exit 0
}

{
  echo "########## 3员4员出件 $(date '+%F %T') ##########"
  echo "REPO=$REPO  PY=$CXR_PYTHON  out=$OUT"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "df: $(df -h "$HOME" | tail -1)"
} >> "$SUMMARY"

# ---------------- PRE-1：定位 s04 权重 ----------------
log "===== PRE：定位 s04 权重 ====="
S04_PTH=""
for cand in "$MO/$S04.pth" \
            "$REPO/results/batch_20261124_s/train/$S04/best.pth" \
            $(find "$REPO/results" -name "best.pth" -path "*$S04*" 2>/dev/null | head -3); do
  [ -s "$cand" ] && { S04_PTH="$cand"; break; }
done
if [ -n "$S04_PTH" ]; then
  log "  ✅ s04: $S04_PTH  $(stat -c%s "$S04_PTH") B  sha256=$(sha256sum "$S04_PTH" | awk '{print $1}')"
else
  log "  ❌ 找不到 s04 权重 → X4 无法出件（X3 不受影响，照跑）"
fi

# ---------------- PRE-2：打包回传 s04 的 valid 概率 ----------------
log "===== PRE：打包 s04 的 val_pred.npz（本地算 X4 预估分用）====="
S04_NPZ=$(find "$REPO/results" -path "*$S04*" -name "val_pred.npz" 2>/dev/null | head -1)
if [ -n "$S04_NPZ" ]; then
  TARBALL="$REPO/results/s04_valnpz_$(date '+%Y%m%d_%H%M').tgz"
  ( cd "$REPO" && tar czf "$TARBALL" "${S04_NPZ#$REPO/}" ) 2>/dev/null && \
    log "  ✅ 已打包 $(basename "$TARBALL") $(stat -c%s "$TARBALL") B sha256=$(sha256sum "$TARBALL" | awk '{print $1}')" && \
    log "  内含 ${S04_NPZ#$REPO/}  sha256=$(sha256sum "$S04_NPZ" | awk '{print $1}')"
else
  log "  ⚠️ 找不到 s04 的 val_pred.npz（X4 的 valid 分数将无法在本地精算，需换别的口径）"
fi

# ---------------- PRE-3：建两个成员目录 ----------------
build_dir() {
  local d="$1"; shift
  rm -rf "$d"; mkdir -p "$d"
  local n=0
  for rid in "$@"; do
    local src="$MO/$rid.pth"
    if [ "$rid" = "$S04" ]; then src="$S04_PTH"; fi
    if [ -s "$src" ]; then ln -sf "$src" "$d/$rid.pth" && n=$((n+1));
    else log "  ❌ 缺成员权重 $rid"; fi
  done
  cp -f "$MO/norm_stats.json" "$d/" 2>/dev/null && log "  已拷 norm_stats.json"
  log "  $d 已链 $n 个成员"
  ls -l "$d" | sed 's/^/    /' | tee -a "$SUMMARY" >/dev/null
}
log "===== PRE：建成员目录 ====="
build_dir "$M3" "$T02" "$G04" "$W02"
if [ -n "$S04_PTH" ]; then build_dir "$M4" "$T02" "$G04" "$W02" "$S04"; fi

# ---------------- PRE-4：体积实测（fp16，推理实际加载）----------------
log "===== PRE：体积实测（fp16 = 参数数 × 2 字节 + 必要配套）====="
"$CXR_PYTHON" - "$M3" "$M4" "$SUMMARY" <<'PY'
import json, sys
from pathlib import Path
import torch
m3, m4, summ = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]

def vol(d: Path) -> tuple[float, list[str]]:
    total, rows = 0, []
    for p in sorted(d.glob("*.pth")):
        st = torch.load(p, map_location="cpu", weights_only=False)
        sd = st.get("model", st)
        n = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
        mb = n * 2 / 1024 / 1024
        total += mb
        rows.append(f"{p.name:<52}{mb:8.2f} MiB  {n:,} 参数")
    for extra in d.glob("*.json"):          # norm_stats.json 等必要配套
        total += extra.stat().st_size / 1024 / 1024
        rows.append(f"{extra.name:<52}{extra.stat().st_size/1024/1024:8.4f} MiB  配套")
    return total, rows

lines = []
for tag, d in (("X3", m3), ("X4", m4)):
    if not d.exists() or not any(d.glob("*.pth")):
        lines.append(f"[{tag}] 目录不存在或为空，跳过体积实测"); continue
    total, rows = vol(d)
    lines.append(f"[{tag}] 体积合计 {total:.2f} MiB  {'✅ ≤500' if total <= 500 else '❌ 超 500'}")
    lines.extend("    " + r for r in rows)
txt = "\n".join(lines)
print(txt)
open(summ, "a", encoding="utf-8").write(txt + "\n")
PY

# ---------------- 出件 ----------------
emit_one() {
  local tag="$1" json="$2" mdir="$3"
  local out="$OUT/emit_x_${tag}.csv"
  local logf="$REPO/results/emit_x_${tag}.log"
  log "[$tag] START $(date '+%F %T')  json=$(basename "$json")  members=$(ls -1 "$mdir"/*.pth 2>/dev/null | wc -l)"
  local t0=$(date +%s)
  "$CXR_PYTHON" "$REPO/submit/code/predict.py" \
      --data-root "$CXR_DATA" --model-dir "$mdir" \
      --per-class-json "$json" \
      --blend-w "$BLEND_W" --alpha "$ALPHA" --out "$out" > "$logf" 2>&1
  local rc=$?; local dt=$(( ($(date +%s)-t0)/60 ))
  if [ $rc -ne 0 ]; then
    log "[$tag] FAIL rc=$rc 墙钟=${dt}m"
    tail -10 "$logf" | sed 's/^/    /' | tee -a "$SUMMARY"
    return 0
  fi
  "$CXR_PYTHON" - "$out" "$tag" "$SUMMARY" "$dt" <<'PY'
import csv, hashlib, sys, collections
p, tag, summ, mins = sys.argv[1:5]
rows = list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
n_study = len({r["Study_id"] for r in rows})
vals = [float(r["Probability"]) for r in rows]
b = open(p, "rb").read()
ok = (len(rows) == 14140 and n_study == 1414 and min(vals) >= 0 and max(vals) <= 1)
# 类别覆盖与 4 位小数的一致性口径
cls = collections.Counter(r.get("Class_id") for r in rows)
line = (f"[{tag}] OK 墙钟={mins}m 行={len(rows)} study={n_study} 类={sorted(cls)[:3]}..{len(cls)} "
        f"prob=[{min(vals):.6f},{max(vals):.6f}] 字节={len(b)} "
        f"sha256={hashlib.sha256(b).hexdigest()} 自检={'PASS' if ok else 'FAIL'}")
print(line); open(summ, "a", encoding="utf-8").write(line + "\n")
PY
  log "[$tag] END $(date '+%F %T')"
}

# 先 4 再 3（队长指定顺序）
if [ -n "$S04_PTH" ]; then
  emit_one X4 "$REPO/ops/perclass_x4.json" "$M4"
else
  log "[X4] 跳过（无 s04 权重）"
fi
emit_one X3 "$REPO/ops/perclass_x3.json" "$M3"

# ---------------- 耗时实测 + 与 csv 一致性（cost.py，官方口径）----------------
log "===== COST：官方口径耗时实测（100 张 × batch=1 × 3 轮，含解码）====="
PICROOT="$HOME/zwork/pics100"
if [ ! -d "$PICROOT/pictures_100" ]; then
  mkdir -p "$PICROOT/pictures_100" "$PICROOT/pictures_5"
  "$CXR_PYTHON" - "$CXR_DATA" "$PICROOT" <<'PY'
import sys, shutil
from pathlib import Path
data, root = Path(sys.argv[1]), Path(sys.argv[2])
imgs = []
for d in (data / "test", data / "valid", data):
    if d.is_dir():
        imgs = [p for p in sorted(d.rglob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if len(imgs) >= 105:
            break
print(f"找到 {len(imgs)} 张图")
for i, p in enumerate(imgs[:105]):
    dst = root / ("pictures_5" if i < 5 else "pictures_100") / p.name
    shutil.copy2(p, dst)
print(f"pictures_5={len(list((root/'pictures_5').iterdir()))} pictures_100={len(list((root/'pictures_100').iterdir()))}")
PY
fi

cost_one() {
  local tag="$1" json="$2" mdir="$3" csv="$4"
  [ -s "$csv" ] || { log "[COST-$tag] 没有 csv，跳过"; return 0; }
  local logf="$REPO/results/cost_${tag}.log"
  log "[COST-$tag] START $(date '+%F %T')"
  "$CXR_PYTHON" "$REPO/submit/code/cost.py" "$csv" "$CXR_DATA" \
      "$PICROOT/pictures_100" "$PICROOT/pictures_5" \
      --model-dir "$mdir" --per-class-json "$json" > "$logf" 2>&1
  local rc=$?
  log "[COST-$tag] rc=$rc"
  grep -E "单图延迟|端到端|LIMIT|判定|不一致|ms|逐成员|前向" "$logf" | tail -25 | sed 's/^/    /' | tee -a "$SUMMARY"
}
cost_one X3 "$REPO/ops/perclass_x3.json" "$M3" "$OUT/emit_x_X3.csv"
if [ -n "$S04_PTH" ]; then
  cost_one X4 "$REPO/ops/perclass_x4.json" "$M4" "$OUT/emit_x_X4.csv"
fi

{
  echo "########## 结束 $(date '+%F %T') ##########"
  echo "取件目录：$OUT"
  ls -la "$OUT" 2>/dev/null | sed 's/^/  /'
  echo "回传：emit_x_X3.csv / emit_x_X4.csv / s04_valnpz_*.tgz / 本 summary / cost_*.log"
} >> "$SUMMARY" 2>&1

echo "汇总：$SUMMARY"
