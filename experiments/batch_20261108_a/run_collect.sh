#!/usr/bin/env bash
# run_collect.sh — 给 13 个成员跑 valid + test 的 study 级概率，各带一份 hflip-TTA
#
# 产物（四个 npz，决策脚本要全部用到）：
#   _infer/valid/valid_probs.npz      _infer/valid/valid_probs_tta.npz
#   _infer/test/test_probs.npz        _infer/test/test_probs_tta.npz
#
# 为什么 valid 也要：决策脚本要拿 official valid 复现 0.81514 那个验收点，
# 并在 valid 上比较「plain vs TTA」和「逐类选成员」——这些都不能用 test 的标签，
# 因为 test 根本没有标签（也永远不许拿来训练或调参）。
set -euo pipefail

trap 'rc=$?; echo "" >&2; echo "[FAIL] run_collect.sh 在第 $LINENO 行异常退出（RC=${rc}）—— 概率没收全，决策做不了" >&2' ERR

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${BATCH_ID:?缺少 BATCH_ID}"
: "${CXR_DATA:?缺少 CXR_DATA}"
: "${CXR_CACHE_320:?缺少 CXR_CACHE_320}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"

PY="${CXR_PYTHON:-python3}"
CACHE_ROOT="$(dirname "$CXR_CACHE_320")"
# 保长宽比（pad）那批成员放在另一个根下，叶目录名仍是 v1_320 —— 所以要多传一个根
if [ -n "${CXR_CACHE_PAD320:-}" ]; then
  PAD_ROOT="$(dirname "$CXR_CACHE_PAD320")"
else
  PAD_ROOT="$(dirname "$CXR_CACHE_320")/pad_aspect"
fi
MEM="$BATCH_DIR/ensemble_members.txt"

[ -f "$MEM" ] || { echo "[FAIL] 缺 ensemble_members.txt" >&2; exit 2; }

mapfile -t IDS < <(awk '/^[[:space:]]*#/{next} /^[[:space:]]*$/{next} {print $1}' "$MEM")
N="${#IDS[@]}"
echo "=============================================================="
echo "[collect] batch  = $BATCH_ID"
echo "[collect] host   = $(hostname)"
echo "[collect] start  = $(date '+%F %T')"
echo "[collect] 成员数 = $N"
echo "[collect] TTA    = hflip（同一批权重多跑一遍翻转前向）"
echo "=============================================================="

[ "$N" -ge 2 ] || { echo "[FAIL] 成员数 $N 太少" >&2; exit 2; }

# 缺 best.pth 必须提前报出来 —— 不许 collect 静默跳过（上一批的教训）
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
  echo "       训练没跑完，或者名字写错了。先修好再说。" >&2
  exit 2
fi
echo "[collect] ✅ $N 个成员的 best.pth 都在"

run_one () {
  local split="$1" outdir="$2"
  mkdir -p "$outdir"
  echo ""
  echo "-------- split=$split → $outdir --------"
  "$PY" "$REPO/scripts/collect_member_probs.py" \
    --run-ids "${IDS[@]}" \
    --split "$split" \
    --data-dir "$CXR_DATA" \
    --cache-root "$CACHE_ROOT" "$PAD_ROOT" \
    --results-root "$REPO/results" \
    --out "$outdir/${split}_probs.npz" \
    --tta-out "$outdir/${split}_probs_tta.npz" \
    --batch-size 64 \
    --workers 4
  local rc=$?
  [ "$rc" -eq 0 ] || { echo "[FAIL] split=$split 的收集返回 $rc" >&2; exit "$rc"; }
  ls -lh "$outdir"
}

run_one valid "$REPO/results/$BATCH_ID/_infer/valid"
run_one test  "$REPO/results/$BATCH_ID/_infer/test"

echo ""
echo "[collect] end = $(date '+%F %T')  exit=0"
echo "[collect] 四个 npz 齐了：valid/test × plain/tta"
