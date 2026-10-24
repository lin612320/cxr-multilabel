#!/usr/bin/env bash
# run_decide.sh — 离线决策：复现验收点 → plain/TTA 对比 → 逐类选成员 → 出 submission.csv
#
# 这一步不训练、不加载模型，纯 numpy，几十秒。
# 但它是整批的交付点：CSV 出不来就等于没跑。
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
VT="$INF/valid/valid_probs_tta.npz"
T="$INF/test/test_probs.npz"
TT="$INF/test/test_probs_tta.npz"

echo "=============================================================="
echo "[decide] batch = $BATCH_ID"
echo "[decide] host  = $(hostname)"
echo "[decide] start = $(date '+%F %T')"
echo "=============================================================="

for f in "$V" "$VT" "$T" "$TT"; do
  [ -f "$f" ] || { echo "[FAIL] 缺 $f（上一个任务没跑完？）" >&2; exit 2; }
done
echo "[decide] ✅ 四个 npz 都在"

"$PY" "$REPO/scripts/pick_final_ensemble.py" \
  --run-ids-file "$BATCH_DIR/ensemble_members.txt" \
  --valid-npz "$V" \
  --valid-tta-npz "$VT" \
  --test-npz "$T" \
  --test-tta-npz "$TT" \
  --data-dir "$CXR_DATA" \
  --out-dir "$OUT" \
  --budget-mb 500
RC=$?
[ "$RC" -eq 0 ] || { echo "[FAIL] 决策脚本返回 $RC" >&2; exit "$RC"; }

CSV="$OUT/submission_best.csv"
[ -f "$CSV" ] || { echo "[FAIL] 没生成 $CSV" >&2; exit 2; }

# 硬校验：行数 = test study × 10，列名固定
ROWS=$(( $(wc -l < "$CSV") - 1 ))
HDR=$(head -1 "$CSV")
echo ""
echo "[decide] CSV 行数 = $ROWS（应为 1414 × 10 = 14140）"
echo "[decide] 表头 = $HDR"
[ "$HDR" = "Subject_id,Study_id,Predict_class,Probability" ] \
  || { echo "[FAIL] 表头不对" >&2; exit 2; }
[ "$ROWS" -eq 14140 ] || { echo "[FAIL] 行数不是 14140" >&2; exit 2; }

echo ""
echo "[decide] 结论摘要（report 里更全）："
"$PY" - "$OUT/pick_report.json" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
base, pc = r["baseline"], r["perclass"]
print(f"  变体 = {r['variant']}")
print(f"  基线（单一子集） {base['auc_all']:.5f} / 无PA {base['auc_nopa']:.5f} / "
      f"含PA {base['auc_hapa']:.5f}  {base['mb']:.1f} MB")
print(f"  逐类选成员       {pc['auc_all']:.5f} / 无PA {pc['auc_nopa']:.5f} / "
      f"含PA {pc['auc_hapa']:.5f}  {pc['union_mb']:.1f} MB")
print(f"  采用 = {r['adopted']}   预估线上 = {r['expect_online']}")
print("  部署并集：" + ", ".join(r["members_for_submission"]))
PYEOF

echo ""
echo "[decide] end = $(date '+%F %T')  exit=0"
echo "[decide] -> $CSV"
