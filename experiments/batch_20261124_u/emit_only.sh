#!/bin/bash
# emit_only.sh —— 只出件，不训练（约 3–5 分钟）
#
# 为什么单独做一个短脚本：主脚本 batch_u 里还有 3 个 e12 seed 的训练（约 70 分钟），
# 但今天只需要那一份 CSV。这里把出件路径单独拎出来，跑完立刻能交。
#
# 今天这一份的做法：
#   k01（单模 0.791569，全池最低）→ s04ens（5 个 e12 seed 平均，单模 0.7958~0.8031）
#   **成员级替换**，因为 500MB 只剩 21MB：
#     7 成员 fp16 = 479.11 MB，加任何 58MB 新成员都超（537.12 ❌）
#     换掉 k01 ⇒ 479.11 − 53.08 + 58.0 = 484.03 MB ✅
#
# 跑法：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=0:30:00 \
#     --wrap="bash experiments/batch_20261124_u/emit_only.sh"

set -uo pipefail
REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_u
LOGS=$OUT/logs
R=results/batch_20261124_r
S=results/batch_20261124_s
T=results/batch_20261124_t
mkdir -p "$LOGS" "$OUT/_probs" "$OUT/emit"

PERCLASS=ops/perclass_w02.json
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
BASE_CSV="11.03作业/提交_20261104/submission.csv"
BASE_SHA_LF=20fb29f4005eb385fbaa4c844fd1001f648966b1a42f85ff3006bcb4d48e023b
OLD=k01_convnext_t_320_e25_s7_full
NEW=s04ens_maxvit224_e12

ts () { date '+%H:%M:%S'; }
echo "===== b1124u-EMIT-ONLY  $(date '+%F %T') ====="

echo ""
echo "--- 任务 0：门卫 ---"
for f in scripts/avg_members_npz.py ops/member_replace_eval.py ops/force_swap.py \
         scripts/merge_probs_npz.py "$PERCLASS" "$VALID_LABELS" "$BASE_CSV"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
V_IN=""; T_IN=""
for s in 999 1234; do
  V_IN="$V_IN --in $S/_probs/valid_e12_s${s}_img.npz"
  T_IN="$T_IN --in $S/_probs/test_e12_s${s}_img.npz"
done
for s in 42 2026 314; do
  V_IN="$V_IN --in $T/_probs/valid_e12_s${s}_img.npz"
  T_IN="$T_IN --in $T/_probs/test_e12_s${s}_img.npz"
done
for p in "$R/_probs/valid_all12_img.npz" "$R/_probs/test_all12_img.npz"; do
  [ -s "$p" ] || { echo "[FAIL] 缺 $p"; exit 4; }
done
B_SHA=$("$CXR_PYTHON" - "$BASE_CSV" <<'PY'
import hashlib, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
print(hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest())
PY
)
[ "$B_SHA" = "$BASE_SHA_LF" ] || { echo "[FAIL] 底座 sha 不符：$B_SHA"; exit 4; }
echo "  [OK] 底座 77.90，依赖齐全"

echo ""
echo "--- 任务 1：5 个 e12 seed 平均成 $NEW ---  开始 $(ts)"
"$CXR_PYTHON" scripts/avg_members_npz.py $V_IN --new "$NEW" \
  --out "$OUT/_probs/valid_ens_img.npz" 2>&1 | tee "$LOGS/avg_v.log" || exit 4
"$CXR_PYTHON" scripts/avg_members_npz.py $T_IN --new "$NEW" \
  --out "$OUT/_probs/test_ens_img.npz" 2>&1 | tee "$LOGS/avg_t.log" || exit 4

echo ""
echo "--- 任务 2：k01 → $NEW 在每一类上的 Δ ---  开始 $(ts)"
"$CXR_PYTHON" ops/member_replace_eval.py \
  --npz "$R/_probs/valid_all12_img.npz" "$OUT/_probs/valid_ens_img.npz" \
  --per-class-json "$PERCLASS" --labels-csv "$VALID_LABELS" \
  --old "$OLD" --new "$NEW" --bootstrap 400 \
  --out-json "$OUT/replace_eval.json" 2>&1 | tee "$LOGS/replace_eval.log"
EVAL_RC=${PIPESTATUS[0]}
echo "  replace_eval rc=$EVAL_RC（0=总和非负，可以换）"

if [ "$EVAL_RC" -ne 0 ]; then
  echo ""
  echo "❌ 逐类 Δ 总和为负 ⇒ 全局换 k01 会掉分，**今天不出这份件**"
  echo "   把 logs/replace_eval.log 发我，我换方案"
  exit 3
fi

echo ""
echo "--- 任务 3：出件（成员级 replace，并集 484MB）---  开始 $(ts)"
"$CXR_PYTHON" scripts/merge_probs_npz.py \
  --in "$R/_probs/test_all12_img.npz" --in "$OUT/_probs/test_ens_img.npz" \
  --out "$OUT/_probs/test_swap_img.npz" 2>&1 | tee "$LOGS/merge_swap.log" || exit 4

"$CXR_PYTHON" ops/force_swap.py \
  --base-csv "$BASE_CSV" \
  --per-class-json "$PERCLASS" \
  --npz "$OUT/_probs/test_swap_img.npz" \
  --replace "$OLD=$NEW" \
  --budget-mb 500 \
  --out "$OUT/emit/swap_k01_to_s04ens.csv" 2>&1 | tee "$LOGS/emit.log"
RC=${PIPESTATUS[0]}

echo ""
if [ "$RC" -eq 0 ] && [ -s "$OUT/emit/swap_k01_to_s04ens.csv" ]; then
  echo "===== 今天这一份，可以交 ====="
  sha256sum "$OUT/emit/swap_k01_to_s04ens.csv" | tee "$LOGS/emit_sha.txt"
  stat -c'  %n  %s B' "$OUT/emit/swap_k01_to_s04ens.csv" | tee -a "$LOGS/emit_sha.txt"
else
  echo "❌ 出件失败，把 logs/emit.log 整段发我，别手搓"
  exit 4
fi
echo "===== 结束 $(date '+%F %T') ====="
