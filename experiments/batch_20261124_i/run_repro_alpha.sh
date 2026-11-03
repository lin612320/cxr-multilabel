#!/bin/bash
# batch_20261124_i —— 复现校验复测 + α*(k) 实测
#
# ============================ 为什么有这一批 ============================
#
# b1124h 交回来两件事：
#
# 【1】体位轴判死，干净负结果（TTA / 非 TTA 两遍一致）：
#       all 0.821252（非 TTA，与已知锚点 0.821233 差 2e-5）
#       frontal_only −0.002879 / lateral_only −0.008421 / drop_other −0.001280
#       blend0.50 −0.000966（最好的一档，仍为负）/ blend1.00 −0.004136
#     → 侧位占比：valid 30.6% 图、test 26.5% 图，**test 并不比 valid 更侧位**，
#       我原先「test 侧位更多所以稀释更重」的前提就是错的。这条轴到此为止。
#
# 【2】顺带两个重要事实：
#     (a) **部署口径是非 TTA**：非 TTA valid 0.821252 ≈ 锚点 0.821233，
#         而 TTA 只有 0.816558（−0.0047）。以后不要再给推理加 TTA。
#     (b) 复现校验 max|Δ|=0.75~0.86、均值 0.79 vs 底座 0.42 —— 我查出是
#         **我自己新工具的 bug**：`columns()` 把「成员的和」直接除以图数，
#         忘了再除成员数，于是每类被放大 len(members) 倍（c8 四个成员 ⇒ 顶到 1.0）。
#         valid 上完全看不出来，因为每类乘常数是保序变换、AUC 一位不变
#         —— 0.821252 照样对，全靠落盘那句 CSV 才暴露。
#         现在改成显式的「先各成员 study 内均值、再成员等权平均」，并加了 8 项钉子。
#
#     本地已经逐字节证明：`subject_smooth --alpha 0.80` 作用在 77.72 原件上
#     得到 sha 380b0bd8… = 线上 77.88 那一件。**链路是干净的**，
#     只剩「从 npz 重造一遍」这一步要重新验。
#
# 所以这一批做两件事：
#   任务 1/2：用修好的工具重跑复现校验，期望 max|Δ| = 0
#   任务 3  ：α*(k) —— valid 全局最优 α=0.80 是在 k=3.77 处的最优，
#             不是 k=10.40 处的。按患者 study 数分箱（1/2/3-4/5-8/9+）
#             各箱扫 α 网格取最优，看 α*(k) 是否单调下降、再线性外推到 10.40。
#             只有斜率为负才出件（现有的 α=0.70 那份就能直接用）。
#
# 时间：只读已有 npz，两遍扫描 + 一次分箱 ≈ **10–15 分钟**。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=0:40:00 \
#     --wrap="bash experiments/batch_20261124_i/run_repro_alpha.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_i
LOGS=$OUT/logs
mkdir -p "$LOGS"

PREV=results/batch_20261124_h
PROBS=$PREV/_probs
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
PERCLASS=ops/perclass_w02.json
BASE_CSV="11.03作业/提交_20261103/submission.csv"     # 线上 77.88
BASE_SHA_LF=587e62b7917f892496494d9b9df6c1ed35f7b1bd01878f77dba08ba50b94476a

ts () { date '+%H:%M:%S'; }

echo "===== b1124i REPRO + ALPHA*(k) ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置门卫 ====="
need_flag () {
  grep -qF -- "$2" "$1" || { echo "[FAIL] $1 里找不到「$3」，是旧版，先 git pull"; exit 4; }
  echo "  [OK] $1 含「$3」"
}
for f in ops/view_agg.py ops/alpha_vs_k.py "$PERCLASS" "$VALID_LABELS" "$BASE_CSV"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
# 这条最关键：没有 _masked_mean 就还是那个把每类放大成员数倍的旧版
need_flag ops/view_agg.py '_masked_mean'      '成员等权平均（修好的那个）'
need_flag ops/view_agg.py 'reproduction_check' '复现校验'
need_flag ops/alpha_vs_k.py 'predicted_alpha'  '外推到 test 的 k'

B_SHA=$("$CXR_PYTHON" - "$BASE_CSV" <<'PY'
import hashlib, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
print(hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest())
PY
)
[ "$B_SHA" = "$BASE_SHA_LF" ] || {
  echo "[FAIL] 底座 sha 不符：$B_SHA != $BASE_SHA_LF"; exit 4; }
echo "  [OK] 底座 sha(LF)=${B_SHA:0:16}…（线上 77.88）"

for f in "$PROBS/valid7_img.npz" "$PROBS/test7_img.npz"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f —— 1124_h 的采集结果不在了，得先重采"; exit 4; }
  echo "  [OK] $f ($(du -h "$f" | cut -f1))"
done
echo "[OK] 依赖全在"

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：复现校验复测（非 TTA = 部署口径）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/view_agg.py \
  --valid-npz "$PROBS/valid7_img.npz" \
  --test-npz  "$PROBS/test7_img.npz" \
  --per-class-json "$PERCLASS" \
  --labels-csv "$VALID_LABELS" \
  --base-csv "$BASE_CSV" \
  --alpha 0.80 --emit none \
  --out-dir "$OUT/notta" 2>&1 | tee "$LOGS/repro_notta.log"
RC=${PIPESTATUS[0]}
echo "  rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || { echo "[FAIL] 非零退出，把上面日志整段回传"; exit 4; }

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：复现校验（TTA 那一份，只看差多少）====="
if [ -s "$PROBS/test7_img_tta.npz" ]; then
  "$CXR_PYTHON" ops/view_agg.py \
    --valid-npz "$PROBS/valid7_img_tta.npz" --valid-suffix __img_tta \
    --test-npz  "$PROBS/test7_img_tta.npz"  --test-suffix  __img_tta \
    --per-class-json "$PERCLASS" \
    --labels-csv "$VALID_LABELS" \
    --base-csv "$BASE_CSV" \
    --alpha 0.80 --emit none \
    --out-dir "$OUT/tta" 2>&1 | tee "$LOGS/repro_tta.log"
  echo "  rc=${PIPESTATUS[0]}"
else
  echo "  [SKIP] 没有 tta npz"
fi

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：α*(k) —— 按患者 study 数分箱扫 α，再外推到 k=10.40 ====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/alpha_vs_k.py \
  --valid-npz "$PROBS/valid7_img.npz" \
  --per-class-json "$PERCLASS" \
  --labels-csv "$VALID_LABELS" \
  --test-k 10.40 \
  --out-json "$OUT/alpha_vs_k.json" 2>&1 | tee "$LOGS/alpha_vs_k.log"
RC=${PIPESTATUS[0]}
echo "  alpha_vs_k rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || { echo "[FAIL] alpha_vs_k 非零退出，把上面日志整段回传"; exit 4; }

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：汇总 ====="
"$CXR_PYTHON" - "$OUT" <<'PY' | tee "$LOGS/summary.log"
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])

print("=" * 70)
print("[复现校验]")
for tag in ("notta", "tta"):
    p = out / tag / "view_agg_report.json"
    if not p.exists():
        print(f"  [{tag}] 没有报告"); continue
    d = json.loads(p.read_text(encoding="utf-8"))
    rp = d.get("reproduction_check") or {}
    print(f"  [{tag}] 基线 valid macro {d['baseline_valid']:.6f}")
    print(f"         max|Δ|={rp.get('max_abs')}  mean|Δ|={rp.get('mean_abs')}"
          f"  exact={rp.get('exact')}")
    print(f"         （exact=True 表示从 npz 重造一遍能逐位还原线上 77.88 那一件）")
    print(f"         最优规则仍是 {d['best']['rule']}  Δ={d['best']['delta']:+.6f}")

print("=" * 70)
print("[α*(k)]")
d = json.loads((out / "alpha_vs_k.json").read_text(encoding="utf-8"))
print(f"  全局最优 α = {d.get('global_best_alpha')}")
print(f"  {'k 箱':>10}{'患者':>6}{'study':>7}{'α*':>8}{'Δ':>12}{'k_mean':>9}")
for b in d.get("bins") or d.get("per_bin") or []:
    hi = b.get("k_hi")
    tag = f"{b.get('k_lo')}-{hi}" if hi is not None and hi < 10 ** 8 else f"{b.get('k_lo')}+"
    print(f"  {tag:>10}{b.get('patients', 0):>6}{b.get('studies', 0):>7}"
          f"{b.get('alpha_star', 0):>8.2f}{b.get('delta', 0):>+12.6f}"
          f"{b.get('k_mean', 0):>9.2f}")
t = d.get("trend") or {}
print(f"  斜率 = {t.get('slope')}  外推 α*(k=10.40) = {t.get('predicted_alpha')}")
print("  判据：斜率必须为负才认「α 该比 0.80 更低」；否则维持 0.80 不动")
PY

{ echo "# batch_20261124_i —— 复现校验复测 + α*(k)"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  b1124h：体位轴判死（全规则为负）；部署口径确认是非 TTA；"
  echo "  复现校验失败是我自己工具的成员数除法 bug，已修（_masked_mean）+ 8 项钉子。"
  echo ""
  cat "$LOGS/summary.log" 2>/dev/null
} > "$OUT/REPORT_batch20261124i.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/repro_notta.log   ← 最关键：复现校验的 max|Δ| 与 exact"
echo "  $LOGS/alpha_vs_k.log    ← 分箱 + 斜率 + 外推"
echo "  $LOGS/summary.log"
echo "  失败才贴报错最后 30 行"
echo "===== b1124i DONE $(date '+%F %T') ====="
