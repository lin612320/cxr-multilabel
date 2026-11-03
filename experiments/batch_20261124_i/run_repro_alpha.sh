#!/bin/bash
# batch_20261124_i —— ① 复现校验复测 ② α*(k) / α 的 bootstrap ③ 聚合口径 OOF 结算
#
# ⏱ 估计 60–75 分钟，sbatch 时限 1:20:00（**任务时长按 ≥1h 给**）
#
# ============================ 为什么有这一批 ============================
#
# b1124h 交回来三件事：
#
# 【A】体位轴判死，干净负结果（TTA / 非 TTA 两遍一致）：
#      all 0.821252 / frontal_only −0.002879 / lateral_only −0.008421
#      drop_other −0.001280 / blend0.50 −0.000966（最好档，仍负）/ blend1.00 −0.004136
#      并且**我原来的前提是错的**：test 侧位只占 26.5% 图，valid 反而 30.6%。
#      所以「test 侧位更多 ⇒ 稀释更重」不成立。这条轴到此为止。
#
# 【B】部署口径确认是**非 TTA**：非 TTA valid 0.821252 ≈ 锚点 0.821233（差 2e-5），
#      TTA 只有 0.816558（−0.0047）。以后不要给推理加 TTA。
#
# 【C】复现校验 max|Δ|=0.86、重造件 mean 0.79 vs 底座 0.42 —— 是**我自己工具的 bug**：
#      `columns()` 把「成员的和」直接除以图数、忘了再除成员数，每类被放大 len(members) 倍
#      （c8 四个成员直接顶到 1.0）。valid 上完全看不出来，因为每类乘常数是保序变换、
#      AUC 一位不变（0.821252 照样对），只有落成 CSV 才现形。
#      已修成 `_masked_mean`（先各成员 study 内均值、再成员等权平均 = 部署口径），
#      并加了 8 项钉子（3 成员同值不许放大 / 所有规则落在 [0,1]）。
#      本地也逐字节证明了链路干净：`subject_smooth --alpha 0.80` 作用在 77.72 原件上
#      得到 sha 380b0bd8… = 线上 77.88 那一件。
#
# ============================ 这一批干什么 ============================
#
# 任务 1/2  复现校验复测：修好之后从 npz 重造一遍，应当 max|Δ| = 0、exact = True。
#
# 任务 3    α*(k)：valid 全局最优 0.80 是 **k=3.77 处**的最优，线上是 k=10.40。
#           按患者 study 数分箱扫 α，看是否单调下降，再线性外推到 10.40。
#
# 任务 4/5  α 的两条更硬的证据（ops/alpha_boot.py，本批新增）：
#             A 普通 patient-cluster bootstrap → α* 的分布，判断 0.80 与 0.70
#               差的那 0.0003 是不是噪声；
#             B **按 test 的 k 分布重加权重采样**（136 患者/1414 study、最大 62），
#               直接把「长得像 test」的样本集造出来再扫 α —— 这比线性外推硬，
#               而且和 subject 平滑本身是同一个思想：只用 test 自身结构、零参数。
#             C test 侧改动量：每一档 α 相对线上那一件改了多少格子、逐类 Spearman 位移。
#           cap=10 与 cap=3 两遍（权重截顶的敏感性）。
#           0.80 只有在 B 也指向更低时才动；B 打平就维持 0.80。
#
# 任务 6    采 train 的图级概率（7 成员，不 TTA）。这是任务 7 的前置，
#           也是全批唯一的重活：7 × 30,344 张图。
#
# 任务 7    **聚合口径 OOF 结算**（ops/attn_agg.py）。
#           这是目前唯一还没被诚实检验过的、零成本的旋钮：
#           7 个部署成员里有 4 个（k01/g04/k04/m02）训练时是按 **agg=max** 选 best 的，
#           部署却一律用 mean —— 也就是说这几个权重一直被用在**不是它最优的口径**上。
#           1124_e 那次用 in-sample train 预测训聚合器，测量无效（已判）；这一批用
#           **valid 内部按患者分折的 OOF** 重测 mean / max / top2 / blend，不给它再蒙混过关。
#           `--emit none`：**故意不出 CSV**，先看数。
#
# 跑法（必须 sbatch；时限 ≥1h）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=1:20:00 \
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
TRAIN_LABELS=$CXR_DATA/cxr_first/train.csv
PERCLASS=ops/perclass_w02.json
BASE_CSV="11.03作业/提交_20261103/submission.csv"     # 线上 77.88
BASE_SHA_LF=587e62b7917f892496494d9b9df6c1ed35f7b1bd01878f77dba08ba50b94476a

ts () { date '+%H:%M:%S'; }

echo "===== b1124i REPRO + ALPHA + AGG ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置门卫 ====="
need_flag () {
  grep -qF -- "$2" "$1" || { echo "[FAIL] $1 里找不到「$3」，是旧版，先 git pull"; exit 4; }
  echo "  [OK] $1 含「$3」"
}
for f in ops/view_agg.py ops/alpha_vs_k.py ops/alpha_boot.py ops/attn_agg.py \
         "$PERCLASS" "$VALID_LABELS" "$TRAIN_LABELS" "$BASE_CSV"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
# 最关键：没有 _masked_mean 就还是那个把每类放大成员数倍的旧版
need_flag ops/view_agg.py   '_masked_mean'      '成员等权平均（修好的那个）'
need_flag ops/view_agg.py   'reproduction_check' '复现校验'
need_flag ops/alpha_vs_k.py 'predicted_alpha'   '外推到 test 的 k'
need_flag ops/alpha_boot.py 'reweight_probs'    '按 test 的 k 分布重加权'
need_flag ops/alpha_boot.py 'scheme_b'          '方案 B'
need_flag ops/attn_agg.py   'agg_forms_oof'     '零参数聚合形式 OOF'
need_flag ops/attn_agg.py   'patient_folds'     '按患者分折'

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
  [ -s "$f" ] || { echo "[FAIL] 缺 $f —— 1124_h 的采集不在了，先重采"; exit 4; }
  echo "  [OK] $f ($(du -h "$f" | cut -f1))"
done

mapfile -t IDS7 < <("$CXR_PYTHON" -c "
import json
d = json.load(open('$PERCLASS', encoding='utf-8'))
pc = d.get('per_class_members') or d['perclass']['per_class_members']
seen = []
for v in pc.values():
    for m in v:
        if m not in seen:
            seen.append(m)
print('\n'.join(seen))
")
echo "  部署成员 ${#IDS7[@]} 个: ${IDS7[*]}"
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
echo "===== 任务 3：α*(k) 分箱 + 线性外推到 k=10.40 ====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/alpha_vs_k.py \
  --valid-npz "$PROBS/valid7_img.npz" \
  --per-class-json "$PERCLASS" \
  --labels-csv "$VALID_LABELS" \
  --test-k 10.40 \
  --out-json "$OUT/alpha_vs_k.json" 2>&1 | tee "$LOGS/alpha_vs_k.log"
RC=${PIPESTATUS[0]}
echo "  alpha_vs_k rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || { echo "[FAIL] alpha_vs_k 非零退出"; exit 4; }

# ================================================================ 任务 4/5
for CAP in 10 3; do
  # cap=10 是本批的正式结论，bootstrap 给到 3000 次（CI 更紧、配对差的符号更可靠）；
  # cap=3 只是敏感性对照，1500 次够用。
  B=$([ "$CAP" = 10 ] && echo 3000 || echo 1500)
  echo ""
  echo "===== 任务 $([ "$CAP" = 10 ] && echo 4 || echo 5)：α bootstrap + 按 test k 重加权（cap=$CAP, boot=$B）====="
  echo "  开始 $(ts)"
  "$CXR_PYTHON" ops/alpha_boot.py \
    --valid-npz "$PROBS/valid7_img.npz" \
    --test-npz  "$PROBS/test7_img.npz" \
    --per-class-json "$PERCLASS" \
    --labels-csv "$VALID_LABELS" \
    --base-csv "$BASE_CSV" \
    --boot "$B" --cap "$CAP" \
    --out-json "$OUT/alpha_boot_cap$CAP.json" 2>&1 | tee "$LOGS/alpha_boot_cap$CAP.log"
  RC=${PIPESTATUS[0]}
  echo "  alpha_boot(cap=$CAP) rc=$RC 结束 $(ts)"
  [ "$RC" -eq 0 ] || { echo "[FAIL] alpha_boot(cap=$CAP) 非零退出，把日志整段回传"; exit 4; }
done

# ================================================================ 任务 6
echo ""
echo "===== 任务 6：采 train 图级概率（7 成员，不 TTA；任务 7 的前置）====="
echo "  ⏱ 这是本批最重的一步：7 × 30,344 张图。开始 $(ts)"
"$CXR_PYTHON" scripts/collect_member_probs.py \
  --run-ids "${IDS7[@]}" --split train \
  --data-dir "$CXR_DATA" --cache-root "$HOME/projects/cxr-cache" \
  --batch-size 64 --workers 4 --save-image-level \
  --out "$OUT/_probs/train7_img.npz" 2>&1 | tee "$LOGS/collect_train.log"
RC=${PIPESTATUS[0]}
echo "  train 采集 rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || { echo "[FAIL] train 采集失败，把上面日志整段回传"; exit 4; }
[ -s "$OUT/_probs/train7_img.npz" ] || { echo "[FAIL] 没产出 train npz"; exit 4; }
echo "  [OK] train npz $(du -h "$OUT/_probs/train7_img.npz" | cut -f1)"

# ================================================================ 任务 7
echo ""
echo "===== 任务 7：聚合口径 OOF 结算（mean / max / top2 / blend，按患者分折）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/attn_agg.py \
  --train-npz "$OUT/_probs/train7_img.npz" \
  --valid-npz "$PROBS/valid7_img.npz" \
  --train-labels "$TRAIN_LABELS" \
  --valid-labels "$VALID_LABELS" \
  --per-class-json "$PERCLASS" \
  --out-dir "$OUT/agg" \
  --prob-stats --agg-forms --oof-folds 5 \
  --emit none 2>&1 | tee "$LOGS/agg_oof.log"
RC=${PIPESTATUS[0]}
echo "  attn_agg rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || echo "  ⚠️ attn_agg 非零退出（rc=$RC）—— 前面任务的结论不受影响，把日志整段回传"

# ================================================================ 任务 8
echo ""
echo "===== 任务 8：汇总 ====="
"$CXR_PYTHON" - "$OUT" <<'PY' | tee "$LOGS/summary.log"
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])

print("=" * 72)
print("[1/2] 复现校验（exact=True 表示从 npz 重造一遍能逐位还原线上 77.88 那一件）")
for tag in ("notta", "tta"):
    p = out / tag / "view_agg_report.json"
    if not p.exists():
        print(f"  [{tag}] 没有报告"); continue
    d = json.loads(p.read_text(encoding="utf-8"))
    rp = d.get("reproduction_check") or {}
    print(f"  [{tag}] 基线 valid macro {d['baseline_valid']:.6f}   "
          f"max|Δ|={rp.get('max_abs')}  mean|Δ|={rp.get('mean_abs')}  exact={rp.get('exact')}")
    print(f"         最优规则 {d['best']['rule']}  Δ={d['best']['delta']:+.6f}")

print("=" * 72)
print("[3] α*(k) 分箱")
d = json.loads((out / "alpha_vs_k.json").read_text(encoding="utf-8"))
print(f"  全局最优 α = {d.get('global_best_alpha')}")
print(f"  {'k 箱':>10}{'患者':>6}{'study':>7}{'α*':>8}{'Δ':>12}{'k_mean':>9}")
for b in d.get("bins") or []:
    hi = b.get("k_hi")
    tag = f"{b.get('k_lo')}-{hi}" if hi is not None and hi < 10 ** 8 else f"{b.get('k_lo')}+"
    print(f"  {tag:>10}{b.get('patients', 0):>6}{b.get('studies', 0):>7}"
          f"{b.get('alpha_star', 0):>8.2f}{b.get('delta', 0):>+12.6f}{b.get('k_mean', 0):>9.2f}")
t = d.get("trend") or {}
print(f"  斜率 {t.get('slope')}  外推 α*(k=10.40) = {t.get('predicted_alpha')}")

print("=" * 72)
print("[4/5] α bootstrap + 按 test k 分布重加权")
for cap in ("10", "3"):
    p = out / f"alpha_boot_cap{cap}.json"
    if not p.exists():
        print(f"  cap={cap} 没有报告"); continue
    d = json.loads(p.read_text(encoding="utf-8"))
    print(f"  cap={cap}  valid {d['valid_patients']} 患者 k={d['valid_k_mean']:.2f}"
          f" / test {d['test_patients']} 患者 k={d['test_k_mean']:.2f}")
    for key, nm in (("scheme_a", "A 普通 bootstrap"), ("scheme_b", "B test-k 重加权")):
        s = d.get(key)
        if not s:
            print(f"    {nm}: 没跑"); continue
        print(f"    {nm}: 最优 α={s['best']}")
        for r in s["rows"]:
            if r["alpha"] in (1.0, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5):
                print(f"      α={r['alpha']:.3f}  mean {r['mean']:.6f}"
                      f"  [p05 {r['p05']:.6f}, p95 {r['p95']:.6f}]"
                      f"  Δ {r['delta_vs_ref']:+.6f}")
        if s.get("weight_info"):
            wi = s["weight_info"]
            print(f"      test/valid 箱比例 {wi['ratio']}  disjoint={wi['disjoint']}")

print("=" * 72)
print("[7] 聚合口径 OOF")
p = out / "agg" / "report.json"
if p.exists():
    d = json.loads(p.read_text(encoding="utf-8"))
    for k in ("agg_forms_oof", "oof", "agg_forms"):
        if k in d:
            print(f"  {k}: {json.dumps(d[k], ensure_ascii=False)[:1500]}")
            break
    else:
        print("  报告键：", list(d.keys()))
        print(json.dumps(d, ensure_ascii=False)[:1500])
else:
    print("  没有 agg/report.json（看 logs/agg_oof.log）")
PY

{ echo "# batch_20261124_i —— 复现校验复测 + α*(k)/bootstrap + 聚合口径 OOF"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  体位轴判死（全规则为负，且 test 侧位比例 26.5% 反而低于 valid 30.6%）；"
  echo "  部署口径确认非 TTA；复现校验失败是我工具的成员数除法 bug，已修。"
  echo ""
  cat "$LOGS/summary.log" 2>/dev/null
} > "$OUT/REPORT_batch20261124i.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/repro_notta.log        ← 复现校验：max|Δ| 与 exact"
echo "  $LOGS/alpha_vs_k.log         ← α*(k) 分箱、斜率、外推"
echo "  $LOGS/alpha_boot_cap10.log   ← **本批最关键**：方案 B 判 α 该不该低于 0.80"
echo "  $LOGS/agg_oof.log            ← 聚合口径 OOF 结算"
echo "  $LOGS/summary.log"
echo "  失败才贴报错最后 30 行"
echo "===== b1124i DONE $(date '+%F %T') ====="
