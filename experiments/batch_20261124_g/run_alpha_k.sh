#!/bin/bash
# batch_20261124_g —— 把「test 上该用多大 α」从猜变成量
#
# ============================ 为什么有这一批 ============================
#
# 2026-11-03 00:00 实测：subject 平滑 α=0.80 线上 **77.88**（上一档 77.72，+0.16）。
# 我给的预估是 77.80（Δmacro 0.000822 × 100 = +0.082）—— **低估了约 2 倍**。
#
# 原因基本确定：官方 valid 是 859 study / 228 患者 = 3.77 study/患者；
# 线上 test 是 1,414 study / 136 患者 = **10.40**（最大 62）。
# 组内均值在 test 上由 2.8 倍多的邻居估出来，更稳，所以同一个 α 在 test 上更有效。
# 兑现倍数 1.95× 与结构强度比 2.76× 同量级。
#
# 于是问题变成：**α* 在 k=10.40 处该是多少？** valid 的全局最优 0.80 是 3.77 处的
# 最优，不是 10.40 处的。邻居更多 ⇒ 更该信组均值 ⇒ α* 应该更低。
#
# 这一批用 ops/alpha_vs_k.py 把它**量出来**：
#   在 valid 上按患者 study 数分箱（1 / 2 / 3-4 / 5-8 / 9+），
#   每箱单独扫 α 网格取最优，看 α*(k) 是否单调下降，再用线性趋势外推到 k=10.40。
#
# 合成集上的自检（tests/test_alpha_vs_k.py，12 项全绿）给出的形态是
#   α*(k) = 0.85 / 0.75 / 0.70 / 0.70，斜率 −0.0077，外推 k=10.4 → 0.696
# —— 只证明工具能测出这个趋势，真实结论要看本批。
#
# 时间：只读已有 npz + 扫网格 ≈ 5 分钟。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=0:30:00 \
#     --wrap="bash experiments/batch_20261124_g/run_alpha_k.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_g
LOGS=$OUT/logs
mkdir -p "$LOGS"

PREV=results/batch_20261124_e
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
PERCLASS=ops/perclass_w02.json

ts () { date '+%H:%M:%S'; }

echo "===== b1124g ALPHA vs K ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置 ====="
for f in ops/alpha_vs_k.py "$PERCLASS" "$VALID_LABELS"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
need_flag () {
  grep -qF -- "$2" "$1" || { echo "[FAIL] $1 里找不到「$3」，是旧版，先 git pull"; exit 4; }
  echo "  [OK] $1 含「$3」"
}
need_flag ops/alpha_vs_k.py 'def smooth'      '按 subject 平滑'
need_flag ops/alpha_vs_k.py 'k_mean'          '按患者 study 数分箱'
need_flag ops/alpha_vs_k.py 'predicted_alpha' '外推到 test 的 k'
echo "[OK] 依赖全在（3 条）"

# 复用 1124_e 的 valid 图级概率（不重采）
VALID_NPZ=$PREV/_probs/valid7_img.npz
[ -s "$VALID_NPZ" ] || VALID_NPZ=$OUT/_probs/valid7_img.npz
if [ ! -s "$VALID_NPZ" ]; then
  echo "[INFO] 1124_e 的 valid 概率不在了，重采一段（约 6 分钟）"
  mkdir -p "$OUT/_probs"
  mapfile -t IDS7 < <("$CXR_PYTHON" -c "
import json
d=json.load(open('$PERCLASS',encoding='utf-8'))
pc=d.get('per_class_members') or d['perclass']['per_class_members']
seen=[]
for v in pc.values():
    for m in v:
        if m not in seen: seen.append(m)
print('\n'.join(seen))
")
  "$CXR_PYTHON" scripts/collect_member_probs.py \
    --run-ids "${IDS7[@]}" --split valid \
    --data-dir "$CXR_DATA" --cache-root "$HOME/projects/cxr-cache" \
    --batch-size 64 --workers 4 --save-image-level \
    --out "$OUT/_probs/valid7_img.npz" 2>&1 | tee "$LOGS/collect_valid.log"
  echo "  valid rc=${PIPESTATUS[0]} $(ts)"
  VALID_NPZ=$OUT/_probs/valid7_img.npz
fi
[ -s "$VALID_NPZ" ] || { echo "[FAIL] valid 概率还是缺，停"; exit 4; }
echo "  [OK] $VALID_NPZ ($(du -h "$VALID_NPZ" | cut -f1))"

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：α*(k) 分箱 + 外推到 k=10.40 ====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/alpha_vs_k.py \
  --valid-npz "$VALID_NPZ" \
  --per-class-json "$PERCLASS" \
  --labels-csv "$VALID_LABELS" \
  --test-k 10.40 \
  --out-json "$OUT/alpha_vs_k.json" \
  2>&1 | tee "$LOGS/alpha_vs_k.log"
RC=${PIPESTATUS[0]}
echo "  alpha_vs_k rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || { echo "[FAIL] alpha_vs_k 非零退出，把上面日志整段回传"; exit 4; }

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：按外推的 α 生成候选（只在 k 趋势为负时才出）====="
CANDS="$OUT/candidates.txt"
: > "$CANDS"
A_STAR=$("$CXR_PYTHON" -c "
import json
d = json.load(open('$OUT/alpha_vs_k.json', encoding='utf-8'))
t = d.get('trend') or {}
p = t.get('predicted_alpha')
s = t.get('slope')
g = d.get('global_best_alpha')
print('SKIP' if (p is None or s is None or s >= 0) else round(float(p), 2))
")
echo "  结论：全局最优 α = $("$CXR_PYTHON" -c "
import json;print(json.load(open('$OUT/alpha_vs_k.json',encoding='utf-8'))['global_best_alpha'])")
      外推 α*(k=10.40) = $A_STAR"

if [ "$A_STAR" = "SKIP" ]; then
  echo "  [SKIP] 斜率不为负或外推不可用 → 按现有全局最优交，不额外出件"
else
  BASE_CSV=""
  for c in "11.03作业/提交_20261103/submission_smooth_a080.csv" \
           "11.01作业/提交_20261101/submission.csv"; do
    [ -s "$c" ] && { BASE_CSV=$c; break; }
  done
  echo "  底座 = $BASE_CSV（线上 77.88 那份；若不在则退回 77.72）"
  # ⚠️ 平滑必须从**未平滑**的原始概率算起，不能拿已平滑的 77.88 再平滑一遍。
  # 所以这里用 77.72 那份原始底座，α 取外推值。
  RAW="11.01作业/提交_20261101/submission.csv"
  "$CXR_PYTHON" ops/subject_smooth.py --base-csv "$RAW" --alpha "$A_STAR" \
    --out "$OUT/submission_smooth_pred.csv" 2>&1 | tee "$LOGS/smooth_pred.log"
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then
    echo "smooth_pred	$OUT/submission_smooth_pred.csv	α=$A_STAR（外推）	从 77.72 原始底座平滑" >> "$CANDS"
    sha256sum "$OUT/submission_smooth_pred.csv" | tee -a "$CANDS"
  fi
fi

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：汇总 ====="
{
  echo "# batch_20261124_g — α* 随患者 study 数 k 的变化"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 背景"
  echo "  线上 77.88（α=0.80，预估 77.80）。valid 3.77 study/患者 vs test 10.40。"
  echo ""
  cat "$LOGS/alpha_vs_k.log" 2>/dev/null
  echo ""
  echo "## 候选"
  cat "$CANDS" 2>/dev/null || echo "(无)"
} > "$OUT/REPORT_batch20261124g.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/alpha_vs_k.log   ← 本批最重要（分箱 α* + 趋势 + 外推）"
echo "  $OUT/alpha_vs_k.json"
echo "  $OUT/candidates.txt + submission_smooth_pred.csv（若出了）"
echo "  失败才贴报错最后 30 行"
echo "===== b1124g DONE $(date '+%F %T') ====="
