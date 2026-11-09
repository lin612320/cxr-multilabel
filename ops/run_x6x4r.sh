#!/usr/bin/env bash
# X6 vs X4R：干净的 A/B —— 只差一个成员（S1 ↔ k04），体积与前向完全相同
#
#   X6  = k01 + w02 + g04 + S1    valid(plain) 0.812786  线上预估 77.99
#   X4R = k01 + k04 + w02 + g04   valid(plain) 0.812374  线上预估 77.94
#   两件体积都是 349.44 MiB、前向都是 67.33 ms（S1 与 k04 同为 convnext_small@320）
#
# 每件照旧过三关：体积 / 官方口径耗时 / --verify-full 全量复现。
#
# 用法：bash ops/run_x6x4r.sh             两件都出
#       bash ops/run_x6x4r.sh --list      只列清单
#       RUN_S1B=1 bash ops/run_x6x4r.sh   额外训 S1 的第二个 seed（+125 min，默认关）
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}" "${CXR_SPLIT:?}"

MO="$REPO/submit/model"
OUT="$HOME/zwork/outab"
PICROOT="$HOME/zwork/pics100"
SUMMARY="$REPO/results/x6x4r_summary.txt"
mkdir -p "$REPO/results" "$OUT"
BLEND_W=0.65; ALPHA=0.85
S1_EXPECT="a9787cbd49f29b6449d92d3d9414532a4f89e35907877be74680c38eefce756c"
log() { echo "$*" | tee -a "$SUMMARY"; }

[ "${1:-}" = "--list" ] && {
  echo "X6  : k01+w02+g04+S1   0.812786 / 77.99 / 97.9ms / 349.44MiB   ~9 min + 验证 ~10 min"
  echo "X4R : k01+k04+w02+g04  0.812374 / 77.94 / 97.9ms / 349.44MiB   ~9 min + 验证 ~10 min"
  echo "S1 权重：results/S1/best.pth（sha256 $S1_EXPECT）"
  exit 0
}

{
  echo "########## X6 vs X4R $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON OUT=$OUT"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
} >> "$SUMMARY"

# ---------- 前置：S1 权重 ----------
log "===== 前置：定位 S1 权重 ====="
S1_PTH=""
for c in "$REPO/results/S1/best.pth" $(find "$REPO/results" -path "*/S1*/best.pth" 2>/dev/null | head -3); do
  [ -s "$c" ] && { S1_PTH="$c"; break; }
done
if [ -z "$S1_PTH" ]; then
  log "  ❌ 找不到 S1 的 best.pth（期望 $REPO/results/S1/best.pth）"
  log "  ⇒ X6 需要 S1，本轮只能出 X4R（它不含 S1）"
else
  got=$(sha256sum "$S1_PTH" | awk '{print $1}')
  log "  ✅ S1: $S1_PTH  $(stat -c%s "$S1_PTH") B  sha256=$got"
  [ "$got" = "$S1_EXPECT" ] && log "  ✅ sha256 与预期一致" || log "  ⚠️ sha256 与预期 $S1_EXPECT 不一致，请核对是否 epoch17 那份"
fi

# ---------- 计时图 ----------
if [ ! -d "$PICROOT/pictures_100" ] || [ "$(ls -1 "$PICROOT/pictures_100" 2>/dev/null | wc -l)" -lt 100 ]; then
  mkdir -p "$PICROOT/pictures_100" "$PICROOT/pictures_5"
  "$CXR_PYTHON" - "$CXR_DATA" "$PICROOT" <<'PY'
import sys, shutil
from pathlib import Path
data, root = Path(sys.argv[1]), Path(sys.argv[2])
imgs = []
for d in (data / "test", data / "cxr_first", data):
    if d.is_dir():
        imgs = [p for p in sorted(d.rglob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if len(imgs) >= 105: break
print(f"找到 {len(imgs)} 张")
for i, p in enumerate(imgs[:105]):
    shutil.copy2(p, root / ("pictures_5" if i < 5 else "pictures_100") / p.name)
PY
fi

# ---------- 建两个成员目录 ----------
# ⚠️ 2026-11-10 修（黄建豪本轮踩到的真 bug）：`Inferencer.load()` 是按
#    `model_dir / f"{rid}.pth"` 取权重的，而 `rid` 是逐类 JSON 里的**完整成员 id**
#    （`k01_convnext_t_320_e25_s7_full` 这种全名）。上一版这里建的是**短名软链**
#    （`k01.pth`），所以原脚本必然 `FileNotFoundError: 权重缺失 …/k01_convnext_t_…pth`。
#    让他改成等价手工版才跑通 —— 这是我的错。现在软链一律用真名，并加一道自检：
#    建完目录后逐个核对 JSON 里出现的成员是否都有对应 .pth，缺一个就 exit 4。
build_dir() {   # $1=目录 $2..=成员短名（内部映射到真名）
  local d="$1"; shift
  rm -rf "$d"; mkdir -p "$d"
  local x real
  for x in "$@"; do
    case "$x" in
      S1)  [ -n "$S1_PTH" ] && ln -sf "$S1_PTH" "$d/S1.pth" ;;
      k01) real="k01_convnext_t_320_e25_s7_full";        ln -sf "$MO/$real.pth" "$d/$real.pth" ;;
      k04) real="k04_convnext_s_320_e25_s42_full";       ln -sf "$MO/$real.pth" "$d/$real.pth" ;;
      w02) real="w02_convnextbase_full_e10_grouped_hflip_s7"; ln -sf "$MO/$real.pth" "$d/$real.pth" ;;
      g04) real="g04_densenet201_320_e10_s42_full";      ln -sf "$MO/$real.pth" "$d/$real.pth" ;;
    esac
  done
  cp -f "$MO/norm_stats.json" "$d/" 2>/dev/null
  log "  $d 成员 $(ls -1 "$d"/*.pth 2>/dev/null | wc -l) 个"
  ls -1 "$d"/*.pth 2>/dev/null | sed 's/^/      /' | tee -a "$SUMMARY"
}

# 门卫：JSON 里出现的每个成员都必须有对应 .pth，否则不要出件
check_dir_matches_json() {   # $1=目录 $2=JSON
  local d="$1" js="$2" miss=0 rid
  for rid in $("$CXR_PYTHON" -c "
import json,sys
d=json.load(open(sys.argv[1],encoding='utf-8'))
d=d.get('per_class_members') or d
print(' '.join(sorted({m for v in d.values() for m in v})))
" "$js"); do
    [ -s "$d/$rid.pth" ] || { log "  ❌ $d 缺 $rid.pth"; miss=$((miss+1)); }
  done
  [ "$miss" -eq 0 ] && log "  ✅ $d 与 $(basename "$js") 的成员一一对应" || return 4
}

log "===== 建成员目录 ====="
build_dir "$REPO/submit/model_x4r" k01 k04 w02 g04
check_dir_matches_json "$REPO/submit/model_x4r" "$REPO/ops/perclass_x4r.json" || {
  log "[FATAL] model_x4r 与 perclass_x4r.json 不匹配，停止"; exit 4; }
if [ -n "$S1_PTH" ]; then
  build_dir "$REPO/submit/model_x6" k01 w02 g04 S1
  check_dir_matches_json "$REPO/submit/model_x6" "$REPO/ops/perclass_x6.json" || {
    log "[FATAL] model_x6 与 perclass_x6.json 不匹配，停止"; exit 4; }
fi

# ---------- 体积 ----------
log "===== ① 体积（fp16 实际加载）====="
"$CXR_PYTHON" - "$REPO/submit/model_x6" "$REPO/submit/model_x4r" "$SUMMARY" <<'PY'
import sys
from pathlib import Path
import torch
out = []
for tag, d in (("X6", Path(sys.argv[1])), ("X4R", Path(sys.argv[2]))):
    if not d.exists() or not any(d.glob("*.pth")):
        out.append(f"[{tag}] 目录空/不存在"); continue
    tot = 0.0
    for p in sorted(d.glob("*.pth")):
        st = torch.load(p, map_location="cpu", weights_only=False)
        sd = st.get("model", st)
        n = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
        mb = n * 2 / 1024 / 1024; tot += mb
        out.append(f"[{tag}]   {p.name:<14}{mb:8.2f} MiB")
    for e in d.glob("*.json"): tot += e.stat().st_size / 1024 / 1024
    out.append(f"[{tag}] 合计 {tot:.2f} MiB  {'✅≤500' if tot <= 500 else '❌超500'}")
t = "\n".join(out); print(t); open(sys.argv[3], "a", encoding="utf-8").write(t + "\n")
PY

# ---------- 出件 + 三关 ----------
emit_and_check() {
  local tag="$1" tbl="$2" mdir="$3"
  local csv="$OUT/emit_${tag}.csv"
  log "[$tag] 出件 START $(date '+%F %T')"
  "$CXR_PYTHON" "$REPO/submit/code/predict.py" \
      --data-root "$CXR_DATA" --model-dir "$mdir" --per-class-json "$tbl" \
      --blend-w "$BLEND_W" --alpha "$ALPHA" --out "$csv" > "$REPO/results/emit_$tag.log" 2>&1
  if [ $? -ne 0 ]; then
    log "[$tag] 出件 FAIL"; tail -8 "$REPO/results/emit_$tag.log" | sed 's/^/    /' | tee -a "$SUMMARY"; return 0
  fi
  "$CXR_PYTHON" - "$csv" "$tag" "$SUMMARY" <<'PY'
import csv, hashlib, sys
p, tag, summ = sys.argv[1:4]
rows = list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
n = len({r["Study_id"] for r in rows}); v = [float(r["Probability"]) for r in rows]
b = open(p, "rb").read()
ok = len(rows) == 14140 and n == 1414 and min(v) >= 0 and max(v) <= 1
line = (f"[{tag}] 出件 OK 行={len(rows)} study={n} prob=[{min(v):.6f},{max(v):.6f}] "
        f"字节={len(b)} sha256={hashlib.sha256(b).hexdigest()} 自检={'PASS' if ok else 'FAIL'}")
print(line); open(summ, "a", encoding="utf-8").write(line + "\n")
PY
  log "[$tag] ②③ 耗时 + 全量复现 START $(date '+%F %T')"
  "$CXR_PYTHON" "$REPO/submit/code/cost.py" "$csv" "$CXR_DATA" \
      "$PICROOT/pictures_100" "$PICROOT/pictures_5" \
      --model-dir "$mdir" --per-class-json "$tbl" \
      --blend-w "$BLEND_W" --alpha "$ALPHA" --verify-full > "$REPO/results/cost_$tag.log" 2>&1
  log "[$tag] cost rc=$?"
  grep -E "每图 3 轮|上限|\[PASS\]|\[OVER\]|最大绝对差|\[OK\]|\[FAIL\]|COST SUMMARY" \
    "$REPO/results/cost_$tag.log" | tail -12 | sed 's/^/    /' | tee -a "$SUMMARY"
}

emit_and_check X6  "$REPO/ops/perclass_x6.json"  "$REPO/submit/model_x6"
emit_and_check X4R "$REPO/ops/perclass_x4r.json" "$REPO/submit/model_x4r"

# ---------- 可选：S1 第二 seed ----------
if [ "${RUN_S1B:-0}" = "1" ]; then
  log "===== 可选：S1 第二 seed ====="
  bash "$REPO/ops/run_kd.sh" S1 || log "[S1b] 非零退出，见 kd_summary"
fi

{
  echo "########## 结束 $(date '+%F %T') ##########"
  ls -la "$OUT" 2>/dev/null | sed 's/^/  /'
  echo "回传：$OUT/emit_X6.csv, emit_X4R.csv, results/x6x4r_summary.txt, results/cost_X6.log, results/cost_X4R.log"
} >> "$SUMMARY" 2>&1
echo "汇总：$SUMMARY"
