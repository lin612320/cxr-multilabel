#!/usr/bin/env bash
# run_ensemble.sh — 合规集成搜索（纯 GPU 前向 + CPU 搜索，不训练）
#
# 由 job.sh 在**最后一个数组任务**里调用（见 job.sh 的分派逻辑），
# 这样它排在 9 个训练 run 之后、同一个作业内，不需要单独一条提交命令。
set -euo pipefail

trap 'rc=$?; echo "" >&2; echo "[FAIL] run_ensemble.sh 在第 $LINENO 行异常退出（RC=${rc}）—— 集成搜索没做完" >&2' ERR

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${BATCH_ID:?缺少 BATCH_ID}"
: "${CXR_DATA:?缺少 CXR_DATA}"
: "${CXR_CACHE_320:?缺少 CXR_CACHE_320}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"

OUT="$REPO/results/$BATCH_ID/_ensemble"
mkdir -p "$OUT"
PY="${CXR_PYTHON:-python3}"
CACHE_ROOT="$(dirname "$CXR_CACHE_320")"

# 上一步 job_infer 产出的 test 概率。没有它就不能出提交文件，但**仍然**可以搜集成，
# 所以这里只是给个明确提示，不直接退出。
TEST_PROBS="$REPO/results/batch_20261103_a/_infer/test_probs_clean.npz"

# 用 awk 数成员：grep -vc 在 0 匹配时退出码是 1，配 set -e 会静默退出（同类坑）
N_MEM=$(awk 'BEGIN{n=0} /^[[:space:]]*#/{next} /^[[:space:]]*$/{next} {n++} END{print n}' \
        "$BATCH_DIR/ensemble_members.txt")

echo "=============================================================="
echo "[ens] batch      = $BATCH_ID"
echo "[ens] host       = $(hostname)"
echo "[ens] start      = $(date '+%F %T')"
echo "[ens] 候选成员   = ${N_MEM} 个"
echo "[ens] cache root = $CACHE_ROOT"
echo "[ens] test probs = $TEST_PROBS"
echo "=============================================================="

[ -f "$BATCH_DIR/ensemble_members.txt" ] || { echo "[FAIL] 缺 ensemble_members.txt" >&2; exit 2; }
[ -f "$REPO/scripts/search_ensemble_clean.py" ] || { echo "[FAIL] 缺 search_ensemble_clean.py" >&2; exit 2; }
[ -d "$CACHE_ROOT/v1_320" ] || { echo "[FAIL] $CACHE_ROOT/v1_320 不存在" >&2; exit 2; }
[ -d "$CACHE_ROOT/v1_384" ] || { echo "[FAIL] $CACHE_ROOT/v1_384 不存在（h01/h02/h03 三个成员要 384）" >&2; exit 2; }
if [ ! -f "$TEST_PROBS" ]; then
  echo "[WARN] 没找到 $TEST_PROBS —— 只会搜集成，不会出 submission.csv" >&2
fi

"$PY" "$REPO/scripts/search_ensemble_clean.py" \
  --run-ids-file "$BATCH_DIR/ensemble_members.txt" \
  --data-dir "$CXR_DATA" \
  --cache-root "$CACHE_ROOT" \
  --results-root "$REPO/results" \
  --out-dir "$OUT" \
  --test-probs "$TEST_PROBS"

RC=$?
echo "[ens] end = $(date '+%F %T')  exit=$RC"
exit $RC
