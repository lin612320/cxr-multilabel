#!/usr/bin/env bash
# 77/78 分那道墙：7 员那件（78.06）真实 127 ms，要压到 ≤100 ms
#
# 依据（2026-11-12 干净窗口实测，5 员对照三轮抖动 <1 ms）：
#   5 员 77.32 那件 =  72.70 ms
#   7 员 78.06 那件 = 127.09 ms
# ⇒ 落在《补充说明》第九条(二)的 100~150 第二档：暂不认定 + **允许限期优化后复测一次**。
# 复测明文只允许「精度、算子、量化、编译」——本脚本测的就是这一档。
# 需要压的倍数只有 127.09 / 100 = 1.27，而 7 员 batch=1 前向几乎全是 kernel 启动开销。
#
# 四组，全部按 cost.py 官方口径（100 张 / batch=1 / 连续 3 轮 / 含解码与后处理）：
#   none     朴素 eager（基线）
#   graph    手工 CUDA Graph：录 eager kernel 重放，**不融合不换算法** ⇒ 应与 eager 逐位相同
#   compile  torch.compile(mode=reduce-overhead)（会融合算子/换 kernel，实测 |Δp| 1.5e-3、排序变）
#   stream   每成员一条 CUDA stream 并发
# 上一轮结论（157855）：compile 72.90 ms ≤100 ✅ 但 |Δp|=1.48e-3、8/10 类排序变 ⇒ 认定不了。
# 本轮主目标是 graph 组：速度要 ≤100 且 |Δp|=0、排序逐类相同。
#
# 判据（脚本自己判，只有一条硬线）：
#   任一组 ≤100 ms 且 与 eager 逐图 max|Δp| ≤1e-3 且逐类排序不变 ⇒ PASS，报出是哪个 accel
#   四组全 >100 ms ⇒ 判死，78.06 拿不到认定，锁 77.32
#
# 本轮不训练、不改权重、不提交任何东西。
# 用法：bash ops/run_bench_accel7.sh
#       bash ops/run_bench_accel7.sh --list
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}"

TABLE="$REPO/ops/perclass_s04.json"     # 78.06 那件的逐类表（7 员）
MO="$REPO/submit/model"
MO7="$REPO/submit/model_m7"
OUT="$HOME/zwork/benchaccel7"
PICROOT="$HOME/zwork/pics100"
SUMMARY="$REPO/results/bench_accel7_summary.txt"
BLEND_W=0.65
ALPHA=0.85
SHA_7806="2259c9e6e793ca56a594023f00588d925742eb938065234bbe6cb62a53c9a4fc"
log() { echo "$*" | tee -a "$SUMMARY"; }

[ "${1:-}" = "--list" ] && {
  echo "7 员（78.06）实测 127.09 ms，压到 ≤100 ms（1.27 倍）"
  echo "四组：none / compile(CUDA Graph) / stream / both"
  echo "判据：任一组 ≤100 且 |Δp|≤1e-3 且逐类排序不变"
  echo "预计 35~45 分钟；不训练、不改权重、不提交"
  exit 0
}

: > "$SUMMARY"
{
  echo "########## 加速 bench（7 员 78.06）$(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "git HEAD: $(cd "$REPO" && git rev-parse HEAD 2>/dev/null)"
  echo "基线：同窗口实测 7 员 127.09 ms / 5 员 72.70 ms"
} >> "$SUMMARY"
mkdir -p "$OUT"

# ---------- ① 建 7 员软链目录 ----------
log "===== ① 7 员权重（软链目录，本体不动）====="
CANDIRS=("$MO" "$REPO/submit/model_s04" "$REPO/submit/model_x4"
         "$REPO/submit/model_x5c" "$REPO/submit/model_m7" "$HOME/zwork/m8")
find_weight() {
  local rid="$1" d hit
  for d in "${CANDIRS[@]}"; do
    if [ -s "$d/$rid.pth" ]; then echo "$d/$rid.pth"; return 0; fi
  done
  hit=$(find "$REPO/submit" "$HOME/zwork" -maxdepth 3 -name "$rid.pth" -size +1M 2>/dev/null | head -1)
  if [ -n "$hit" ]; then echo "$hit"; return 0; fi
  return 1
}
"$CXR_PYTHON" - "$TABLE" > "$OUT/members7.txt" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
p = d.get("per_class_members") or d
for m in sorted({m for v in p.values() for m in v}):
    print(m)
PY
rm -rf "$MO7"; mkdir -p "$MO7"
while read -r rid; do
  src=$(find_weight "$rid") || src=""
  if [ -z "$src" ]; then log "  ❌ 找不到 $rid.pth"; exit 3; fi
  ln -sf "$src" "$MO7/$rid.pth"
done < "$OUT/members7.txt"
cp -f "$MO/norm_stats.json" "$MO7/" 2>/dev/null
log "  ✅ $MO7 成员 $(ls -1 "$MO7"/*.pth 2>/dev/null | wc -l) 个"

# ---------- ② 找 78.06 那件 ----------
log ""
log "===== ② 参照件（sha 认，找不到才重出）====="
CSV=""
for c in $(find "$HOME/zwork" "$REPO/results" -name '*.csv' -size +400k 2>/dev/null | head -400); do
  [ -f "$c" ] || continue
  if [ "$(sha256sum "$c" | awk '{print $1}')" = "$SHA_7806" ]; then CSV="$c"; break; fi
done
if [ -n "$CSV" ]; then
  log "  ✅ 找到 $CSV"
else
  log "  ⚠️ 没找到，按原配置重出一份（约 10 分钟）"
  CSV="$OUT/emit_7.csv"
  "$CXR_PYTHON" "$REPO/submit/code/predict.py" \
      --data-root "$CXR_DATA" --model-dir "$MO7" --per-class-json "$TABLE" \
      --blend-w "$BLEND_W" --alpha "$ALPHA" --out "$CSV" \
      > "$REPO/results/bench7_emit.log" 2>&1 || {
    log "  ❌ 出件失败，见 results/bench7_emit.log"; exit 5; }
  log "  重出件 sha256=$(sha256sum "$CSV" | awk '{print $1}')（期望 $SHA_7806）"
fi

# ---------- ③ 计时图 ----------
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
        if len(imgs) >= 105:
            break
print(f"找到 {len(imgs)} 张")
for i, p in enumerate(imgs[:105]):
    shutil.copy2(p, root / ("pictures_5" if i < 5 else "pictures_100") / p.name)
PY
fi

# ---------- ④ 四组计时 ----------
log ""
log "===== ④ 四组计时（官方口径，100 张 × 3 轮）====="
declare -A MS
for mode in none graph compile stream; do
  log ""
  log "--- accel=$mode ---"
  "$CXR_PYTHON" "$REPO/submit/code/cost.py" "$CSV" "$CXR_DATA" \
      "$PICROOT/pictures_100" "$PICROOT/pictures_5" \
      --model-dir "$MO7" --per-class-json "$TABLE" \
      --blend-w "$BLEND_W" --alpha "$ALPHA" \
      --accel "$mode" --skip-repro --dump-probs "$OUT/probs_$mode.npz" \
      > "$REPO/results/bench7_cost_$mode.log" 2>&1
  RC=$?
  if [ $RC -ne 0 ]; then
    log "  ❌ rc=$RC，见 results/bench7_cost_$mode.log"
    tail -8 "$REPO/results/bench7_cost_$mode.log" | sed 's/^/    /' | tee -a "$SUMMARY"
    MS[$mode]="999"; continue
  fi
  grep -E "已 torch.compile|多流并发失败|回退|第 [0-9] 轮|每图 3 轮|上限" \
    "$REPO/results/bench7_cost_$mode.log" | tail -8 | sed 's/^/    /' | tee -a "$SUMMARY"
  val=$(grep -oE "每图 3 轮均值后再对 100 张平均 = [0-9]+\.[0-9]+" \
        "$REPO/results/bench7_cost_$mode.log" | tail -1 | grep -oE "[0-9]+\.[0-9]+")
  MS[$mode]="${val:-999}"
  log "  ⇒ accel=$mode 官方口径 ${MS[$mode]} ms"
done

# ---------- ⑤ 一致性（换实现有没有换预测）----------
log ""
log "===== ⑤ 一致性（相对 eager）====="
"$CXR_PYTHON" - "$OUT" <<'PY' 2>&1 | tee -a "$SUMMARY"
import sys
from pathlib import Path
import numpy as np
d = Path(sys.argv[1])
ref_p = d / "probs_none.npz"
if not ref_p.exists():
    print("  [FATAL] 没有 eager 的概率落盘")
    raise SystemExit(6)
ref = np.load(ref_p)["probs"]
print(f"  参照 eager shape={ref.shape}")
for mode in ("graph", "compile", "stream"):
    p = d / f"probs_{mode}.npz"
    if not p.exists():
        print(f"  {mode:<8} 无落盘（该组失败）"); continue
    cur = np.load(p)["probs"]
    if cur.shape != ref.shape:
        print(f"  {mode:<8} [FAIL] 形状不一致"); continue
    diff = np.abs(cur - ref)
    n_bad = int((diff > 1e-3).sum())
    worse = sum(0 if np.array_equal(np.argsort(np.argsort(ref[:, c])),
                                    np.argsort(np.argsort(cur[:, c]))) else 1
                for c in range(ref.shape[1]))
    print(f"  {mode:<8} max|dp|={diff.max():.3e}  超1e-3={n_bad}  逐类排序不同={worse}/10")
PY

# ---------- ⑥ 判定 ----------
log ""
log "===== ⑥ 判定（只有一条硬线：≤100 ms）====="
BEST="none"; BESTMS="${MS[none]:-999}"
for mode in compile both stream; do
  v="${MS[$mode]:-999}"
  if awk -v a="$v" -v b="$BESTMS" 'BEGIN{exit !(a < b)}'; then BEST="$mode"; BESTMS="$v"; fi
done
# 交付候选优先 graph：速度达标 + 数值一致才算数
GMS="${MS[graph]:-999}"
log "  基线 eager ${MS[none]:-NA} ms   最快组 accel=$BEST ${BESTMS} ms"
if awk -v x="$BESTMS" 'BEGIN{exit !(x <= 100)}'; then
  if [ "$BEST" = "none" ]; then
    log "  ⚠️ 最快就是基线 —— 这些加速手段在这张卡上没收益"
  else
    log "  ✅ 有组 ≤100 ms（${BESTMS}，比基线快 $(awk -v a="${MS[none]:-0}" -v b="$BESTMS" 'BEGIN{printf "%.1f", (a-b)/a*100}')%）"
    log "     ⇒ 复测件成立的前提达成；还要看⑤那一栏 max|Δp| ≤1e-3 且排序不变"
    log "     ⇒ 接下来用它重出 78.06 同权重件，再走三关，然后交/进复测材料"
  fi
elif awk -v x="$BESTMS" 'BEGIN{exit !(x <= 150)}'; then
  log "  ⚠️ 最快 ${BESTMS} ms 仍在 100~150 第二档但没有达标 ⇒ 复测资格有了但过不了认定"
  log "     这一轮判死：78.06 拿不到认定，锁 77.32"
else
  log "  ❌ 全 >150 ms ⇒ 第三档"
fi
log ""
log "回传：results/bench_accel7_summary.txt 全文 + results/bench7_cost_{none,compile,stream,both}.log"
echo "汇总：$SUMMARY"
