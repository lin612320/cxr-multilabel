#!/bin/bash
# rerun_decide.sh — 只补跑任务 3（决策 + 出 CSV），不重训、不重收集
#
# 什么时候用：任务 0/1/2 已成功、四个 npz 已在盘上，只有决策那一步崩了
# （2026-10-24 就是这样：`ModuleNotFoundError: No module named 'src'`）。
#
#   cd <仓库根>
#   bash experiments/batch_20261107_a/rerun_decide.sh
#
# 它只做一件事：用同一个 job.sh 提交 `--array="3%1"`，即只跑 TASK_ID=3。
set -euo pipefail

trap 'rc=$?; echo "" >&2; echo "[FAIL] rerun_decide.sh 在第 $LINENO 行异常退出（RC=${rc}）—— 没有提交" >&2' ERR

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

export BATCH_DIR="$HERE"
export BATCH_ID

mkdir -p "$HERE/logs"

echo "======================================================================"
echo " 只补跑 $BATCH_ID 的任务 3（决策 + 出 CSV）"
echo "======================================================================"

# ---- 前置：四个 npz 必须都在（任务 2 的产物，不用重跑）----
INF="$REPO/results/$BATCH_ID/_infer"
FAIL=0
for f in "$INF/valid/valid_probs.npz" "$INF/valid/valid_probs_tta.npz" \
         "$INF/test/test_probs.npz" "$INF/test/test_probs_tta.npz"; do
  if [ -f "$f" ]; then
    echo "  ✅ $(du -h "$f" | cut -f1)  $f"
  else
    echo "  [FAIL] 缺 $f —— 说明任务 2 没成功，那要走完整的 submit.sh，不能只补任务 3" >&2
    FAIL=1
  fi
done

# ---- 前置：两个训练 run 的 best.pth 在（决策不加载它们，但要在，便于核对）----
for d in "$REPO"/results/"$BATCH_ID"/v0*/; do
  [ -f "$d/best.pth" ] || { echo "  [WARN] $d 没有 best.pth" >&2; }
done

# ---- 前置：脚本层面的修复必须在（否则补跑还是同样的错）----
if grep -qF -- 'sys.path.insert' "$REPO/scripts/pick_final_ensemble.py"; then
  echo "  ✅ scripts/pick_final_ensemble.py 有 sys.path.insert（本次修的正是这一行）"
else
  echo "  [FAIL] scripts/pick_final_ensemble.py 没有 sys.path.insert —— 代码没更新？" >&2
  echo "         先确认 git pull 到了最新 HEAD，再跑这个脚本。" >&2
  FAIL=1
fi

# ---- 冒烟：从本目录以绝对路径调用一次 --help，必须能 import src ----
echo "  冒烟：绝对路径调用 pick_final_ensemble.py --help …"
if "${CXR_PYTHON:-python3}" -u "$REPO/scripts/pick_final_ensemble.py" --help >/dev/null 2>/tmp/cxr_help_err.$$; then
  echo "  ✅ --help 通过（模块顶层已 import src，路径不对会在这里就失败）"
else
  echo "  [FAIL] --help 都跑不起来：" >&2
  sed 's/^/         /' /tmp/cxr_help_err.$$ >&2 2>/dev/null || true
  FAIL=1
fi
rm -f /tmp/cxr_help_err.$$

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置没通过，未提交" >&2; exit 2; }

echo ""
echo "提交（--array=\"3%1\"，只跑 TASK_ID=3）…"
J=$(sbatch \
  --job-name="cxrP3" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=0:30:00 \
  --array="3%1" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh")
echo "  $J"
[ -n "${J:-}" ] || { echo "[FAIL] 未提交（sbatch 没返回 job id）" >&2; exit 2; }

cat <<EOF

======================================================================
 已提交：$J  （只跑任务 3，约 1 分钟）
======================================================================

起来后看：
  LOGDIR=$HERE/logs
  grep -h "复现验收点" -A 3 \$LOGDIR/cxrP3*_3.log
  grep -h "最终方案"   -A 20 \$LOGDIR/cxrP3*_3.log
  ls -lh results/$BATCH_ID/_final/

必须出现 results/$BATCH_ID/_final/submission_best.csv（约 512KB，14140 行）
和 pick_report.json。出不来就把日志整段贴回来。
EOF
