#!/usr/bin/env bash
# 加速 benchmark：7 员（78.06 那件）能不能从 ~149 ms 压到 ≤100 ms
#
# 规则依据（tmp/_buchong_utf8.txt 第九条）：
#   「100ms＜平均耗时≤150ms 的，成绩暂不认定，允许限期优化后复测一次，复测达标予以认定」
#   「复测仅允许优化推理实现（精度、算子、量化、编译），不得更换已提交模型权重或改变预测结果」
#   「复测时允许因精度优化导致的概率值变化在 |Δp|≤1e-3 且不改变二值判定和排序的前提下通过」
# ⇒ 只要不换权重、不动预测，编译/多流/融合都在允许范围内。
#
# 一轮约 30-45 分钟（含 torch.compile 首次编译）。纯测量，不消耗提交次数、不出件。
#
# 用法：bash ops/run_bench.sh          全跑
#       bash ops/run_bench.sh --list
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}"

# ⚠️ 2026-11-11 修：78.06 那件的 7 员在 submit/model_s04（s04 指向 results 下的 best.pth），
#    不在 submit/model（那里是换 s04 之前的 k01 版）。上一版指错目录，门卫必 BLOCKED。
MO="$REPO/submit/model_s04"
PICROOT="$HOME/zwork/pics100"
SUMMARY="$REPO/results/bench_speedup_summary.txt"
OUTJSON="$REPO/results/bench_speedup.json"
mkdir -p "$REPO/results"
log() { echo "$*" | tee -a "$SUMMARY"; }

MODE="${1:-quick}"

[ "$MODE" = "--list" ] && {
  echo "PRE : 备 100+5 张计时图 → 确认 7 员权重齐全"
  echo "quick : 只跑 A32_base（fp32 现状），约 3-5 分钟 —— 先判 78.06 是不是已经 >150ms"
  echo "full  : 五组都跑（A32 / B32_compile / C32_multistream / A16 / B16），约 40-60 分钟"
  echo "口径：100 张 × batch=1 × 3 轮，含解码+裁边+resize，逐张跑（不是 batch=100 摊薄）"
  exit 0
}

{
  echo "########## bench_speedup $(date '+%F %T') mode=$MODE ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
} >> "$SUMMARY"

# ---------- 前置：78.06 那件的逐类表要求的成员 ----------
log "===== 前置：成员权重 ====="
MISS=0
for rid in $("$CXR_PYTHON" -c "
import json,sys
d=json.load(open('$REPO/ops/perclass_s04.json',encoding='utf-8'))
d=d.get('per_class_members') or d
print(' '.join(sorted({m for v in d.values() for m in v})))
"); do
  # -s 会跟随软链；断链时 -s 为假，所以这里分两句把「缺文件」和「断链」区分开
  if [ ! -e "$MO/$rid.pth" ]; then
    log "  ❌ 缺 $MO/$rid.pth"
    MISS=$((MISS+1))
  elif [ ! -s "$MO/$rid.pth" ]; then
    log "  ❌ $MO/$rid.pth 是断链或空文件（readlink → $(readlink -f "$MO/$rid.pth" 2>/dev/null || echo 失败)）"
    MISS=$((MISS+1))
  else
    log "  ✅ $rid.pth  $(stat -c%s "$MO/$rid.pth") B  → $(readlink -f "$MO/$rid.pth" 2>/dev/null)"
  fi
done
if [ "$MISS" -gt 0 ]; then
  log "[BLOCKED] 有 $MISS 个成员权重缺失，无法复现 78.06 那件的配置"
  exit 0
fi

# ---------- 前置：计时图 ----------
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
log "  pictures_100=$(ls -1 "$PICROOT/pictures_100" | wc -l)  pictures_5=$(ls -1 "$PICROOT/pictures_5" | wc -l)"

# ---------- 跑 benchmark ----------
if [ "$MODE" = "quick" ]; then
  log "===== QUICK：只测 A32_base（fp32 现状），判 78.06 是不是已经 >150ms ====="
  EXTRA="--quick"
else
  log "===== FULL：五组（fp32 三组 + fp16 两组），每组 100 张 × 3 轮 ====="
  EXTRA=""
fi
"$CXR_PYTHON" "$REPO/scripts/bench_speedup.py" \
    --model-dir "$MO" \
    --per-class-json "$REPO/ops/perclass_s04.json" \
    --pictures100 "$PICROOT/pictures_100" \
    --pictures5 "$PICROOT/pictures_5" \
    --out "$OUTJSON" $EXTRA > "$REPO/results/bench_speedup.log" 2>&1
rc=$?
log "  bench rc=$rc"
grep -E "^\[bench\]" "$REPO/results/bench_speedup.log" | sed 's/^/    /' | tee -a "$SUMMARY"
if [ -f "$OUTJSON" ]; then
  log "  json: $(stat -c%s "$OUTJSON") B  sha256=$(sha256sum "$OUTJSON" | awk '{print $1}')"
fi

{
  echo "########## 结束 $(date '+%F %T') ##########"
  echo "回传：results/bench_speedup_summary.txt, results/bench_speedup.log, results/bench_speedup.json"
} >> "$SUMMARY" 2>&1
echo "汇总：$SUMMARY"
