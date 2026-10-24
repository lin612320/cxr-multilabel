#!/usr/bin/env bash
# run_collect.sh — 给 14 个候选成员跑 **test** 推理，把 study 级概率缓存成一个 npz
#
# 为什么这一步是必需的：search_ensemble_clean.py 只做「选子集 + 平均」，
# 它不跑前向。没有 test 概率 → 出不了 submission.csv（2026-10-24 就是这么翻车的）。
#
# 输出：results/<BATCH_ID>/_infer/test_probs_clean.npz
#       （键形如 <run_id>__probs / <run_id>__meta，外加 study_ids / n_images）
set -euo pipefail

trap 'rc=$?; echo "" >&2; echo "[FAIL] run_collect.sh 在第 $LINENO 行异常退出（RC=${rc}）—— 没有 test 概率，CSV 出不来" >&2' ERR

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${BATCH_ID:?缺少 BATCH_ID}"
: "${CXR_DATA:?缺少 CXR_DATA}"
: "${CXR_CACHE_320:?缺少 CXR_CACHE_320}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"

OUT_DIR="$REPO/results/$BATCH_ID/_infer"
mkdir -p "$OUT_DIR"
PY="${CXR_PYTHON:-python3}"
CACHE_ROOT="$(dirname "$CXR_CACHE_320")"
MEM="$BATCH_DIR/ensemble_members.txt"

[ -f "$MEM" ] || { echo "[FAIL] 缺 ensemble_members.txt" >&2; exit 2; }

# 纯 run_id 列表（剔注释、剔空行）—— 直接拼成 collect 脚本的 --run-ids
mapfile -t IDS < <(awk '/^[[:space:]]*#/{next} /^[[:space:]]*$/{next} {print $1}' "$MEM")
N="${#IDS[@]}"
echo "=============================================================="
echo "[collect] batch    = $BATCH_ID"
echo "[collect] host     = $(hostname)"
echo "[collect] start    = $(date '+%F %T')"
echo "[collect] split    = test"
echo "[collect] 成员数   = $N"
echo "[collect] out      = $OUT_DIR/test_probs_clean.npz"
echo "=============================================================="

[ "$N" -ge 2 ] || { echo "[FAIL] 成员数 $N 太少，检查 ensemble_members.txt" >&2; exit 2; }

# 缺 best.pth 的成员要**提前**报出来并中止 —— 不能让 collect 静默跳过，
# 否则集成里少了成员，报告和 CSV 对不上。
MISS=()
for rid in "${IDS[@]}"; do
  found=""
  for root in "$REPO"/results/*/; do
    if [ -f "$root$rid/best.pth" ]; then found=1; break; fi
  done
  [ -n "$found" ] || MISS+=("$rid")
done
if [ "${#MISS[@]}" -gt 0 ]; then
  echo "[FAIL] 这些成员找不到 best.pth：" >&2
  printf '        - %s\n' "${MISS[@]}" >&2
  echo "       训练是不是没跑完？先修好再跑收集，不要让它静默跳过。" >&2
  exit 2
fi
echo "[collect] ✅ $N 个成员的 best.pth 都在"

"$PY" "$REPO/scripts/collect_member_probs.py" \
  --run-ids "${IDS[@]}" \
  --split test \
  --data-dir "$CXR_DATA" \
  --cache-root "$CACHE_ROOT" \
  --results-root "$REPO/results" \
  --out "$OUT_DIR/test_probs_clean.npz" \
  --batch-size 64 \
  --workers 4

RC=$?
echo "[collect] end = $(date '+%F %T')  exit=$RC"
[ "$RC" -eq 0 ] || { echo "[FAIL] collect 返回 $RC（有成员失败），集成不能继续" >&2; exit "$RC"; }
ls -lh "$OUT_DIR/test_probs_clean.npz"
exit 0
