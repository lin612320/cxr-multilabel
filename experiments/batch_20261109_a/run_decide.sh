#!/usr/bin/env bash
# run_decide.sh — 体位条件化的逐类选成员 + 出 submission.csv
#
# 与上一批的区别：换用 scripts/pick_view_ensemble.py。
# 它在「每个类各自挑成员」之上再加一层「按体位组（无PA / 含PA）分别挑」，
# 因为两个子群的 AUC 差 0.11（0.77 vs 0.877），用一把尺子挑等于两边都不最优。
#
# 纯 numpy，不加载模型，几十秒。但它是整批的交付点：CSV 出不来等于没跑。
set -euo pipefail

trap 'rc=$?; echo "" >&2; echo "[FAIL] run_decide.sh 在第 $LINENO 行异常退出（RC=${rc}）—— 决策/出 CSV 没完成" >&2' ERR

: "${BATCH_DIR:?缺少 BATCH_DIR}"
: "${BATCH_ID:?缺少 BATCH_ID}"
: "${CXR_DATA:?缺少 CXR_DATA}"

REPO="$(cd "$BATCH_DIR/../.." && pwd)"
cd "$REPO"

PY="${CXR_PYTHON:-python3}"
INF="$REPO/results/$BATCH_ID/_infer"
OUT="$REPO/results/$BATCH_ID/_final"
mkdir -p "$OUT"

V="$INF/valid/valid_probs.npz"
T="$INF/test/test_probs.npz"

echo "=============================================================="
echo "[decide] batch = $BATCH_ID"
echo "[decide] host  = $(hostname)"
echo "[decide] start = $(date '+%F %T')"
echo "[decide] 方案  = 体位条件化的逐类选成员（pick_view_ensemble.py）"
echo "=============================================================="

# TTA 已实测 −0.00371，本批不用；所以只要求 plain 的两份
for f in "$V" "$T"; do
  [ -f "$f" ] || { echo "[FAIL] 缺 $f（收集任务没跑完？）" >&2; exit 2; }
done
echo "[decide] ✅ valid / test 概率都在"

"$PY" "$REPO/scripts/pick_view_ensemble.py" \
  --run-ids-file "$BATCH_DIR/ensemble_members.txt" \
  --valid-npz "$V" \
  --test-npz "$T" \
  --data-dir "$CXR_DATA" \
  --out-dir "$OUT" \
  --budget-mb 500
RC=$?
[ "$RC" -eq 0 ] || { echo "[FAIL] 决策脚本返回 $RC" >&2; exit "$RC"; }

CSV="$OUT/submission_best.csv"
[ -f "$CSV" ] || { echo "[FAIL] 没生成 $CSV" >&2; exit 2; }

ROWS=$(( $(wc -l < "$CSV") - 1 ))
HDR=$(head -1 "$CSV")
echo ""
echo "[decide] CSV 行数 = $ROWS（应为 1414 × 10 = 14140）"
echo "[decide] 表头 = $HDR"
[ "$HDR" = "Subject_id,Study_id,Predict_class,Probability" ] \
  || { echo "[FAIL] 表头不对" >&2; exit 2; }
[ "$ROWS" -eq 14140 ] || { echo "[FAIL] 行数不是 14140" >&2; exit 2; }

echo ""
echo "[decide] 结论摘要："
"$PY" - "$OUT/pick_report.json" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
b, v = r["baseline_noroute"], r["view_conditioned"]
print(f"  验收点 {r['gate'].get('got', {}).get('auc_all')} "
      f"(passed={r['gate'].get('passed')})")
print(f"  不做体位条件（上一版） {b['auc_all']:.5f} / 无PA {b['auc_nopa']:.5f} / "
      f"含PA {b['auc_hapa']:.5f}  {b['mb']:.1f} MB")
print(f"  体位条件化（本版）     {v['auc_all']:.5f} / 无PA {v['auc_nopa']:.5f} / "
      f"含PA {v['auc_hapa']:.5f}  {v['mb']:.1f} MB")
print(f"  Δ = {r['delta']:+.5f}  门槛 {r['threshold']}  采用 = {r['adopted']}")
print(f"  预估线上 {r['expect_online']}")
print("  部署并集：" + ", ".join(r["members_for_submission"]))
PYEOF

echo ""
echo "[decide] end = $(date '+%F %T')  exit=0"
echo "[decide] -> $CSV"
