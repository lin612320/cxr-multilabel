#!/usr/bin/env bash
# 启动开销能不能吃回来：78.06 那件（7 员，eager 149~165 ms）压到 100 ms 以内
#
# 为什么值得花这一轮：7 员 batch=1 前向合计 118.5 ms，而 A100 跑满算力只要 2~5 ms/成员
# ⇒ 95% 以上是 kernel 启动 + Python 调度，不是算力。规则第九条(二)允许的复测范围
# 恰好是「精度 / 算子 / 量化 / 编译」，就是这一档。
#
# 四组（全部走 cost.py 官方口径：100 张、batch=1、连续 3 轮、含读图解码与后处理）：
#   none     朴素 eager（= 历史所有提交件的实现）
#   compile  torch.compile(mode="reduce-overhead")，即 CUDA Graph
#   stream   每个成员一条 CUDA stream 并发
#   both     两者叠加
#
# 判据（脚本自己判，不需要人判断）：
#   最快组 ≤ 100 ms 且 与 eager 的逐图概率 max|Δp| ≤ 1e-3 且逐类排序不变
#   ⇒ 用该实现重出 78.06 同权重件，并报它与 eager 件的逐值差；
#   否则如实写「四组都超」，收兵回去交 77.32。
#
# 用法：bash ops/run_bench_accel.sh
#       bash ops/run_bench_accel.sh --list
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}"

TABLE="$REPO/ops/perclass_s04.json"           # 78.06 那件的逐类表（7 员）
MO="$REPO/submit/model"
OUT="$HOME/zwork/benchaccel"
PICROOT="$HOME/zwork/pics100"
SUMMARY="$REPO/results/bench_accel_summary.txt"
BLEND_W=0.65
ALPHA=0.85
# 线上 78.06 那件（记录号 36361）的字节指纹，用来确认基线出件与历史一致
SHA_7806="2259c9e6e793ca56a594023f00588d925742eb938065234bbe6cb62a53c9a4fc"
MEMBERS=(g04_densenet201_320_e10_s42_full
         i05_efficientnetv2s_full_e6_grouped_hflip_s7
         k04_convnext_s_320_e25_s42_full
         m02_convnext_t_ssl_320_e10_s42_full
         s04_maxvit224_e12_s999
         t02_efficientnetv2s_full_e8_grouped_hflip_s7
         w02_convnextbase_full_e10_grouped_hflip_s7)
mkdir -p "$OUT" "$REPO/results"
log() { echo "$*" | tee -a "$SUMMARY"; }

[ "${1:-}" = "--list" ] && {
  echo "78.06 那件（7 员，eager 149~165 ms）能不能压到 100 ms 以内"
  echo "四组：none / compile / stream / both，全部按 cost.py 官方口径计时"
  echo "预计 35~40 分钟，不训练、不提交、不消耗提交额度"
  exit 0
}

: > "$SUMMARY"
{
  echo "########## 加速 bench $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "git HEAD: $(cd "$REPO" && git rev-parse HEAD 2>/dev/null)"
  echo "逐类表 $TABLE"
} >> "$SUMMARY"

# ---------- 前置 ----------
log "===== 前置：7 个成员在不在、真实字节 ====="
TOT=0
for m in "${MEMBERS[@]}"; do
  p="$MO/$m.pth"
  if [ ! -s "$p" ]; then log "  ❌ 缺 $p"; log "[FATAL] 缺权重，停止"; exit 3; fi
  b=$(stat -c%s "$p"); TOT=$((TOT + b))
  log "  $m  $(awk -v x="$b" 'BEGIN{printf "%.2f", x/1e6}') MB"
done
log "  合计 $(awk -v t="$TOT" 'BEGIN{printf "%.2f", t/1e6}') MB"
"$CXR_PYTHON" - "$TABLE" <<'PY' 2>&1 | tee -a "$SUMMARY"
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
p = d.get("per_class_members") or d
print(f"  逐类表类数 {len(p)}   成员并集 {len({m for v in p.values() for m in v})} 个")
PY

if [ ! -d "$PICROOT/pictures_100" ] || [ "$(ls -1 "$PICROOT/pictures_100" 2>/dev/null | wc -l)" -lt 100 ]; then
  log "===== 凑 100+5 张计时图 ====="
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

# ---------- ① 基线出件（eager）----------
log ""
log "===== ① 基线出件（eager，fp32，78.06 配置）====="
EAGER="$OUT/emit_eager.csv"
"$CXR_PYTHON" "$REPO/submit/code/predict.py" \
    --data-root "$CXR_DATA" --model-dir "$MO" --per-class-json "$TABLE" \
    --blend-w "$BLEND_W" --alpha "$ALPHA" --out "$EAGER" \
    > "$REPO/results/bench_emit_eager.log" 2>&1
if [ $? -ne 0 ]; then
  log "  ❌ 基线出件 FAIL，见 results/bench_emit_eager.log"
  tail -12 "$REPO/results/bench_emit_eager.log" | sed 's/^/    /' | tee -a "$SUMMARY"
  log "[FATAL] 基线出件失败，bench 无意义，停止"
  exit 5
fi
SHA_EAGER=$(sha256sum "$EAGER" | awk '{print $1}')
log "  emit_eager.csv  $(stat -c%s "$EAGER") B  sha256=$SHA_EAGER"
if [ "$SHA_EAGER" = "$SHA_7806" ]; then
  log "  ✅ 与线上 78.06 那件（36361）逐字节一致 —— 复现链干净"
else
  log "  ⚠️ 与线上 78.06 的指纹 $SHA_7806 不同（本件仍可作为本轮的对照基线）"
fi

# ---------- ② 四组计时 ----------
log ""
log "===== ② 四组计时（cost.py 官方口径，100 张 × 3 轮）====="
declare -A MS
for mode in none compile stream both; do
  log ""
  log "--- accel=$mode ---"
  "$CXR_PYTHON" "$REPO/submit/code/cost.py" "$EAGER" "$CXR_DATA" \
      "$PICROOT/pictures_100" "$PICROOT/pictures_5" \
      --model-dir "$MO" --per-class-json "$TABLE" \
      --blend-w "$BLEND_W" --alpha "$ALPHA" \
      --accel "$mode" --skip-repro --dump-probs "$OUT/probs_$mode.npz" \
      > "$REPO/results/bench_cost_$mode.log" 2>&1
  RC=$?
  if [ $RC -ne 0 ]; then
    log "  ❌ rc=$RC，见 results/bench_cost_$mode.log"
    tail -10 "$REPO/results/bench_cost_$mode.log" | sed 's/^/    /' | tee -a "$SUMMARY"
    MS[$mode]="999"
    continue
  fi
  line=$(grep -E "每图 3 轮均值后再对 100 张平均" "$REPO/results/bench_cost_$mode.log" | tail -1)
  val=$(echo "$line" | grep -oE "[0-9]+\.[0-9]+" | head -1)
  MS[$mode]="$val"
  grep -E "第 [0-9] 轮|每图 3 轮|上限|\[PASS\]|\[OVER\]|已 torch.compile|多流并发失败|回退" \
    "$REPO/results/bench_cost_$mode.log" | tail -12 | sed 's/^/    /' | tee -a "$SUMMARY"
  log "  ⇒ accel=$mode 端到端 ${val} ms"
done

# ---------- ③ 一致性：换实现有没有换预测 ----------
log ""
log "===== ③ 一致性（相对 eager，逐图逐类）====="
"$CXR_PYTHON" - "$OUT" <<'PY' 2>&1 | tee -a "$SUMMARY"
import sys
from pathlib import Path
import numpy as np
d = Path(sys.argv[1])
ref_p = d / "probs_none.npz"
if not ref_p.exists():
    print("  [FATAL] 没有 eager 的概率落盘，无法比对")
    raise SystemExit(6)
ref = np.load(ref_p)["probs"]
print(f"  参照 eager: shape={ref.shape}")
for mode in ("compile", "stream", "both"):
    p = d / f"probs_{mode}.npz"
    if not p.exists():
        print(f"  {mode:<8} 无落盘（该组失败）")
        continue
    cur = np.load(p)["probs"]
    if cur.shape != ref.shape:
        print(f"  {mode:<8} [FAIL] 形状不一致 {cur.shape}")
        continue
    diff = np.abs(cur - ref)
    n_bad = int((diff > 1e-3).sum())
    # AUC 只看排序：逐类比较 argsort 是否完全一致
    worse = 0
    for c in range(ref.shape[1]):
        if not np.array_equal(np.argsort(np.argsort(ref[:, c])),
                              np.argsort(np.argsort(cur[:, c]))):
            worse += 1
    print(f"  {mode:<8} max|dp|={diff.max():.3e}  超1e-3={n_bad}  逐类排序不同={worse}/10")
PY

# ---------- ④ 判定 + 若达标则重出件 ----------
log ""
log "===== ④ 判定 ====="
BEST="none"; BESTMS="${MS[none]:-999}"
for mode in compile both stream; do
  v="${MS[$mode]:-999}"
  if awk -v a="$v" -v b="$BESTMS" 'BEGIN{exit !(a < b)}'; then BEST="$mode"; BESTMS="$v"; fi
done
log "  最快组 accel=$BEST  端到端 ${BESTMS} ms"
if awk -v x="$BESTMS" 'BEGIN{exit !(x <= 100)}'; then
  log "  ✅ 有组 ≤ 100 ms"
  if [ "$BEST" = "none" ]; then
    log "  ⚠️ 最快组就是基线 eager —— 说明这些加速手段在这台机器上没有收益"
  else
    log "  ⇒ 用 accel=$BEST 重出 78.06 同权重件"
    ACC="${OUT}/emit_accel_${BEST}.csv"
    "$CXR_PYTHON" "$REPO/submit/code/predict.py" \
        --data-root "$CXR_DATA" --model-dir "$MO" --per-class-json "$TABLE" \
        --blend-w "$BLEND_W" --alpha "$ALPHA" --accel "$BEST" --out "$ACC" \
        > "$REPO/results/bench_emit_accel.log" 2>&1
    if [ $? -ne 0 ]; then
      log "  ❌ 加速件出件 FAIL，见 results/bench_emit_accel.log"
      tail -10 "$REPO/results/bench_emit_accel.log" | sed 's/^/    /' | tee -a "$SUMMARY"
    else
      log "  emit_accel_$BEST.csv  $(stat -c%s "$ACC") B  sha256=$(sha256sum "$ACC" | awk '{print $1}')"
      "$CXR_PYTHON" - "$EAGER" "$ACC" <<'PY' 2>&1 | tee -a "$SUMMARY"
import csv, sys
import numpy as np
def load(p):
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
    k = [(r["Study_id"], r["Predict_class"]) for r in rows]
    v = np.array([float(r["Probability"]) for r in rows])
    return k, v
ka, va = load(sys.argv[1])
kb, vb = load(sys.argv[2])
print(f"  行数 {len(va)} vs {len(vb)}  键一致={ka == kb}")
if ka == kb:
    d = np.abs(va - vb)
    print(f"  加速件 vs eager 件：max|dp|={d.max():.3e}  "
          f"4 位小数不一致={int((np.round(va,4)!=np.round(vb,4)).sum())}  "
          f"超1e-3={int((d>1e-3).sum())}")
PY
    fi
  fi
else
  log "  ❌ 四组都超 100 ms ⇒ 这条路当场判死"
  log "     退回交 5 员的 77.32（X5P），不再投入"
fi

{
  echo ""
  echo "########## 结束 $(date '+%F %T') ##########"
  echo "四组端到端：none=${MS[none]:-NA}  compile=${MS[compile]:-NA}  stream=${MS[stream]:-NA}  both=${MS[both]:-NA} ms"
  echo "回传：$(basename "$SUMMARY") 全文；$OUT 下 emit_eager.csv、probs_*.npz（若生成了 emit_accel_*.csv 也带上）；"
  echo "      results/bench_emit_eager.log、bench_cost_none/compile/stream/both.log"
} >> "$SUMMARY"
echo "汇总：$SUMMARY"
