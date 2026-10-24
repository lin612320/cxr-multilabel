#!/usr/bin/env bash
# run_ensemble.sh — 重搜合规集成（纯 GPU 前向 + CPU 子集搜索，不训练）
#
# 由 job.sh 在最后一个数组任务里调用，排在 8 个训练 run 之后。
# 复用 scripts/search_ensemble_clean.py（batch_20261104_a 已经跑通的那一个）。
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

# 上一批的 test 概率（14 个成员里只有 6 个旧成员在它里面；新成员没有缓存，
# 所以本批**先只搜集成、不出 submission.csv**，等确定配方后再单独跑一次
# test 推理。这里把路径传进去，能出就出，不能出脚本自己会跳过。）
TEST_PROBS="$REPO/results/batch_20261103_a/_infer/test_probs_clean.npz"

N_MEM=$(awk 'BEGIN{n=0} /^[[:space:]]*#/{next} /^[[:space:]]*$/{next} {n++} END{print n}' \
        "$BATCH_DIR/ensemble_members.txt")

echo "=============================================================="
echo "[ens] batch      = $BATCH_ID"
echo "[ens] host       = $(hostname)"
echo "[ens] start      = $(date '+%F %T')"
echo "[ens] 候选成员   = ${N_MEM} 个（8 新 + 6 旧）"
echo "[ens] cache root = $CACHE_ROOT"
echo "=============================================================="

[ -f "$BATCH_DIR/ensemble_members.txt" ] || { echo "[FAIL] 缺 ensemble_members.txt" >&2; exit 2; }
[ -f "$REPO/scripts/search_ensemble_clean.py" ] || { echo "[FAIL] 缺 search_ensemble_clean.py" >&2; exit 2; }
[ -d "$CACHE_ROOT/v1_320" ] || { echo "[FAIL] $CACHE_ROOT/v1_320 不存在" >&2; exit 2; }
[ -d "$CACHE_ROOT/v1_384" ] || { echo "[FAIL] $CACHE_ROOT/v1_384 不存在" >&2; exit 2; }

# 14 个成员 → 2^14 = 16384 个子集，可以全搜；给 --max-members 16 留余量
"$PY" "$REPO/scripts/search_ensemble_clean.py" \
  --run-ids-file "$BATCH_DIR/ensemble_members.txt" \
  --data-dir "$CXR_DATA" \
  --cache-root "$CACHE_ROOT" \
  --results-root "$REPO/results" \
  --out-dir "$OUT" \
  --test-probs "$TEST_PROBS" \
  --max-members 16

RC=$?
echo "[ens] end = $(date '+%F %T')  exit=$RC"
exit $RC
