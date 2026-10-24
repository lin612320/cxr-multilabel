#!/usr/bin/env bash
# run_ensemble.sh — 合规集成搜索（纯 GPU 前向 + CPU 子集搜索，不训练）+ 出 submission.csv
#
# 由 job.sh 在最后一个数组任务里调用，排在 6 个训练 run 和 test 概率收集之后。
# 复用 scripts/search_ensemble_clean.py（batch_20261104_a 跑通、2026-10-24 修过的那一个）。
#
# 和上一批的区别：这次 **test 概率一定在**（run_collect.sh 刚刚生成），
# 所以本脚本把「出 CSV」当硬要求 —— 出不来就报错，不许静默跳过。
set -euo pipefail

trap 'rc=$?; echo "" >&2; echo "[FAIL] run_ensemble.sh 在第 $LINENO 行异常退出（RC=${rc}）—— 集成搜索/出 CSV 没完成" >&2' ERR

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
TEST_PROBS="$REPO/results/$BATCH_ID/_infer/test_probs_clean.npz"

N_MEM=$(awk 'BEGIN{n=0} /^[[:space:]]*#/{next} /^[[:space:]]*$/{next} {n++} END{print n}' \
        "$BATCH_DIR/ensemble_members.txt")

echo "=============================================================="
echo "[ens] batch      = $BATCH_ID"
echo "[ens] host       = $(hostname)"
echo "[ens] start      = $(date '+%F %T')"
echo "[ens] 候选成员   = ${N_MEM} 个（4 锚点 + 4 个 i 组 + 4 个 SupCon + 2 个补训）"
echo "[ens] cache root = $CACHE_ROOT"
echo "=============================================================="

[ -f "$BATCH_DIR/ensemble_members.txt" ] || { echo "[FAIL] 缺 ensemble_members.txt" >&2; exit 2; }
[ -f "$REPO/scripts/search_ensemble_clean.py" ] || { echo "[FAIL] 缺 search_ensemble_clean.py" >&2; exit 2; }
[ -d "$CACHE_ROOT/v1_320" ] || { echo "[FAIL] $CACHE_ROOT/v1_320 不存在" >&2; exit 2; }

# test 概率是硬要求：上一批就是因为这里没有、又允许静默跳过，导致一个 CSV 都没出。
if [ ! -f "$TEST_PROBS" ]; then
  echo "[FAIL] 缺 test 概率：$TEST_PROBS" >&2
  echo "       上一个任务（收集）是不是失败了？" >&2
  echo "       没有它就只能出一份搜索报告，出不了提交文件 —— 那这一批等于白跑。" >&2
  exit 2
fi
HAVE=$("$PY" -c "
import numpy as np
d = np.load(r'$TEST_PROBS', allow_pickle=True)
print(sum(1 for k in d.files if k.endswith('__probs')))
")
echo "[ens] test 概率里的成员数 = $HAVE（应为 $N_MEM）"
if [ "$HAVE" -ne "$N_MEM" ]; then
  echo "[FAIL] 概率文件里的成员数与清单不一致：$HAVE vs $N_MEM" >&2
  echo "       collect 时可能有成员失败被静默跳过 —— 先查 _infer/ 的日志。" >&2
  exit 2
fi

# 14 个成员 → 2^14 = 16,384 个子集，全搜约 8 分钟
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
[ "$RC" -eq 0 ] || { echo "[FAIL] 搜索脚本返回 $RC" >&2; exit "$RC"; }

# 硬校验：CSV 必须真的落地，否则这一批就没有交付物
# 用 nullglob 数数，不用 `ls | wc -l` —— pipefail 下 ls 找不到文件会让整条管线
# 返回非 0，`set -e` 就会在「其实只是没有文件」的时候莫名其妙退出（2026-10-23 的坑）
shopt -s nullglob
CSVS=("$OUT"/submission_*.csv)
shopt -u nullglob
N_CSV=${#CSVS[@]}
echo ""
echo "[ens] 生成的提交文件：$N_CSV 个"
if [ "$N_CSV" -ge 1 ]; then
  ls -lh "${CSVS[@]}"
fi
if [ "$N_CSV" -lt 1 ]; then
  echo "[FAIL] 一个 submission_*.csv 都没生成 —— 这不是「跳过」，是失败。" >&2
  echo "       看 $OUT/report.json 里的 submission_skipped 字段找原因。" >&2
  exit 2
fi
exit 0
