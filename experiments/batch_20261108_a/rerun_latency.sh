#!/bin/bash
# rerun_latency.sh — 只补跑任务 8（单图 batch=1 延迟实测），不重训、不重收集、不重决策
#
#   cd <仓库根>
#   bash experiments/batch_20261108_a/rerun_latency.sh
#
# 什么时候用：任务 0–7 已经成功、`_final/submission_best.csv` 已在盘上，
# 只有延迟那一步崩了（2026-10-25 就是：`Path(args.cache_root)` 收到 list → TypeError）。
set -euo pipefail

trap 'rc=$?; echo "" >&2; echo "[FAIL] rerun_latency.sh 在第 $LINENO 行异常退出（RC=${rc}）—— 没有提交" >&2' ERR

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"
export CXR_CACHE_PAD320="${CXR_CACHE_PAD320:-$(dirname "$CXR_CACHE_320")/pad_aspect/v1_320}"
export BATCH_DIR="$HERE"
export BATCH_ID

mkdir -p "$HERE/logs"

echo "======================================================================"
echo " 只补跑 $BATCH_ID 的任务 8（延迟实测）"
echo "======================================================================"

FAIL=0

# ---- 前置 1：决策产物必须已经在（延迟要按「部署的那几个成员」量）----
REPORT="$REPO/results/$BATCH_ID/_final/pick_report.json"
if [ -f "$REPORT" ]; then
  echo "  ✅ $REPORT"
else
  echo "  [FAIL] 缺 $REPORT —— 决策任务没成功，那要先补跑决策，不是补延迟" >&2
  FAIL=1
fi

# ---- 前置 2：两个缓存根都要在（v1_320 和 pad_aspect）----
for d in "$CXR_CACHE_320" "$CXR_CACHE_PAD320"; do
  if [ -d "$d" ]; then
    echo "  ✅ 缓存 $d"
  else
    echo "  [WARN] 缺缓存 $d（大模型成员可能用不到 pad 根，但最好两个都在）" >&2
  fi
done

# ---- 前置 3：修复必须在（没有它就还是同样的 TypeError）----
if grep -qF -- 'def load_one(ckpt: Path, device):' "$REPO/ops/measure_latency.py"; then
  echo "  ✅ measure_latency.py 的 load_one 已不再收 cache_root（本次修的正是这里）"
else
  echo "  [FAIL] ops/measure_latency.py 还是旧签名 —— 代码没更新？先 git pull" >&2
  FAIL=1
fi
if grep -qF -- 'Path(args.cache_root)' "$REPO/ops/measure_latency.py"; then
  echo "  [FAIL] 还有 Path(args.cache_root)（list → TypeError）" >&2
  FAIL=1
else
  echo "  ✅ 没有残留的 Path(args.cache_root)"
fi

# ---- 前置 4：本地冒烟 —— 两个 --cache-root 走一遍，能跑通才提交 ----
echo "  冒烟：两个 --cache-root 调 --help …"
if "${CXR_PYTHON:-python3}" -u "$REPO/ops/measure_latency.py" --help >/dev/null 2>/tmp/cxr_lat_err.$$; then
  echo "  ✅ --help 通过"
else
  echo "  [FAIL] --help 都跑不起来：" >&2
  sed 's/^/         /' /tmp/cxr_lat_err.$$ >&2 2>/dev/null || true
  FAIL=1
fi
rm -f /tmp/cxr_lat_err.$$

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置没通过，未提交" >&2; exit 2; }

echo ""
echo "提交（--array=\"8%1\"，只跑 TASK_ID=8）…"
J=$(sbatch \
  --job-name="cxrW8" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=0:30:00 \
  --array="8%1" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh")
echo "  $J"
[ -n "${J:-}" ] || { echo "[FAIL] 未提交（sbatch 没返回 job id）" >&2; exit 2; }

cat <<EOF

======================================================================
 已提交：$J （只跑任务 8，约 1~3 分钟）
======================================================================

起来后看：
  LOGDIR=$HERE/logs
  grep -h "判定 =" -B 3 \$LOGDIR/cxrW8*_8.log
  ls -lh results/$BATCH_ID/_latency/

必须出现 latency.json，并且有一行 `判定 = PASS/WARN/FAIL`：
  PASS → A100 均值 ≤25ms，可以按这 7 个成员提交
  WARN → 换算后仍 <100ms，但必须到 T4 复核
  FAIL → 超硬线，把整段贴回来，不要自己减成员
EOF
