#!/usr/bin/env bash
# run_latency.sh — 单图 batch=1 延迟实测（唯一还欠着的合规项）
#
# 官方口径：每张图 < 100 ms，T4 16GB，单图、batch=1、**取均值**，含 decode+预处理，不含模型加载。
# 我们手里没有 T4，所以在 A100 上量再按 ×3.5 换算，自检线 **A100 均值 ≤ 25 ms**。
#
# 量的是**最终部署的那几个成员**（从 pick_report.json 里读），不是全部候选。
set -euo pipefail

trap 'rc=$?; echo "" >&2; echo "[FAIL] run_latency.sh 在第 $LINENO 行异常退出（RC=${rc}）—— 延迟没量成" >&2' ERR

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${BATCH_ID:?缺少 BATCH_ID}"
: "${CXR_DATA:?缺少 CXR_DATA}"
: "${CXR_CACHE_320:?缺少 CXR_CACHE_320}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"

PY="${CXR_PYTHON:-python3}"
CACHE_ROOT="$(dirname "$CXR_CACHE_320")"
if [ -n "${CXR_CACHE_PAD320:-}" ]; then
  PAD_ROOT="$(dirname "$CXR_CACHE_PAD320")"
else
  PAD_ROOT="$(dirname "$CXR_CACHE_320")/pad_aspect"
fi
OUT="$REPO/results/$BATCH_ID/_latency"
mkdir -p "$OUT"
REPORT="$REPO/results/$BATCH_ID/_final/pick_report.json"
MEM="$BATCH_DIR/ensemble_members.txt"

echo "=============================================================="
echo "[lat] batch = $BATCH_ID"
echo "[lat] host  = $(hostname)"
echo "[lat] start = $(date '+%F %T')"
echo "=============================================================="

# 部署成员：优先用决策脚本选出来的那一组（这才是线上真跑的）
IDS_FILE="$OUT/deploy_members.txt"
if [ -f "$REPORT" ]; then
  "$PY" - "$REPORT" "$IDS_FILE" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
ids = r.get("members_for_submission") or []
if not ids:
    raise SystemExit("[FAIL] pick_report.json 里没有 members_for_submission")
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(ids) + "\n")
print(f"[lat] 部署成员 {len(ids)} 个（来自 pick_report.json，采用方案 = {r.get('adopted')}）")
print(f"[lat] 声明体积 {r.get('mb_for_submission')} MB")
PY
else
  echo "[lat] ⚠️ 没有 pick_report.json（决策任务没跑成？），退回用整个候选清单"
  cp "$MEM" "$IDS_FILE"
fi

N=$(grep -c . "$IDS_FILE" || true)
echo "[lat] 量 $N 个成员"
echo ""

"$PY" "$REPO/ops/measure_latency.py" \
  --run-ids-file "$IDS_FILE" \
  --results-root "$REPO/results" \
  --data-dir "$CXR_DATA" \
  --cache-root "$CACHE_ROOT" "$PAD_ROOT" \
  --split valid \
  --n-images 32 \
  --out "$OUT/latency.json"
RC=$?
[ "$RC" -eq 0 ] || { echo "[FAIL] measure_latency 返回 $RC" >&2; exit "$RC"; }

# ---- 结论硬校验：JSON 必须真的落地，并且必须有 verdict ----
"$PY" - "$OUT/latency.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
e = r.get("ensemble", {})
v = e.get("verdict")
print()
print("=" * 70)
print(f" 设备 {r['device']}  GPU={r['gpu']}")
print(f" 成员 {e.get('members')}  单图均值 {e.get('mean_ms')} ms  "
      f"中位 {e.get('p50_ms')}  p90 {e.get('p90_ms')}")
print(f" 按 ×3.5 估 T4 ≈ {e.get('est_t4_mean_ms')} ms（官方硬线 100 ms）")
print(f" 判定 = {v}")
if v == "PASS":
    print(" ✅ 可以按这个成员数提交")
elif v == "WARN":
    print(" ⚠️ A100 超了自检线但换算后仍在硬线内 —— 必须到 T4 复核后再长期使用")
elif v == "FAIL":
    print(" ❌ 超硬线：必须砍成员数或降输入尺寸，否则有合规风险")
else:
    print(" ⚠️ 无 GPU，这次不算数")
print("=" * 70)
raise SystemExit(0 if v in ("PASS", "WARN", "NO_GPU") else 3)
PY
RC=$?
[ "$RC" -eq 0 ] || { echo "[FAIL] 延迟判定没通过（见上面 ❌）" >&2; exit "$RC"; }

echo ""
echo "[lat] end = $(date '+%F %T')  exit=0"
echo "[lat] -> $OUT/latency.json"
