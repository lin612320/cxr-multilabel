#!/bin/bash
# batch_20261101_a —— ①把「同配置重训 + 单成员替换」复制到另外 4 个成员 ②给 study 聚合方式定价
#
# ============================ 这一批的出发点 ============================
#
# 九次线上实测里，唯一超过 77.71 的是 control_backup → **77.72**：
#     w02 同配置重训一次、替换掉原 w02，其余六成员不动。
#     本地 +0.0001023（等于没变）、改动幅度 0.0325（史上最小）、线上 +0.01。
#
# 而本地涨得最猛的两次线上最惨：
#     候选 17 本地 +0.0034 → 77.37（-0.34）
#     候选 18 本地 +0.0043 → 77.47（-0.24）
#
# 结论：**本地增益是负向指标**。能复制的只有一种模式 —— 同配置重训、单成员替换、
# 改动幅度落在 0.03 量级。这一批把它复制到剩下的 4 个 e10/e8 成员上：
#
#     g04  densenet201   e10 s42  （max 口径选优）
#     i05  effv2s        e6  s7   （mean 口径）
#     t02  effv2s        e8  s7   （mean 口径）
#     m02  convnext_t_ssl e10 s42 （max 口径）
#
# k01 / k04 是 e25，单份 50 分钟，留到下一批。
#
# ============================ 第二条线：study 聚合 ============================
#
# 提交件是 **study 级**概率。test 2,218 图 / 1,414 study ≈ 1.57 图/study，
# 一个 study 的多张图怎么聚成一个数，直接决定提交值 —— 但它被写死成 mean：
#
#     src/train.py:1743            选 best.pth 用 cfg.agg
#                                  → g04/k01/k04/m02 是 **max**，i05/t02/w02 是 mean
#     scripts/collect_member_probs.py:135   存 npz 用 mean
#     submit/code/utils.py:312              提交用 mean
#
# 即：7 个部署成员里有 4 个是「在 max 口径下被选为最优」的，提交时却按 mean 用。
# 而所有历史融合结论（0.8212526 / 0.8234155 …）也都在 mean 口径下求出来的。
#
# 这一批不改提交管线，只**定价**：用 ops/agg_diagnose.py 算
#     图级 AUC（不可提交的上界） vs study-mean vs study-max vs per-member
# 锚点写死 0.8212526（w02 表 study-mean 融合的分）。对不上就停，说明标签或实现有问题。
#
# 判据（写死，不许事后改）：
#   A. 聚合：per-member 或 study-max 相对 study-mean **≥ +0.002** → 下一批改提交管线；
#      < +0.002 → 聚合这条路关闭，不再投入。
#   B. 重训：4 份里任何一份的 study 级单模 AUC 与底座差 **> ±0.005** → 说明重训引入了
#      非平凡差异，不能算「等价重训」，那份替换不做（只出日志）。
#   C. 无论 A/B，本轮**一定**产出：至少 1 份基于 77.72 底座的替换候选 CSV。
#
# 时间：诊断 ~12min + 重训 4 份 ~95min + collect ~10min + CSV ~3min ≈ 2 小时。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=3:50:00 \
#     --wrap="bash experiments/batch_20261101_a/run_retrain_agg.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261101_a
LOGS=$OUT/logs
SCRATCH=$OUT/_scratch
mkdir -p "$LOGS" "$SCRATCH" "$OUT/_probs"

CACHE_ROOTS="$HOME/projects/cxr-cache $HOME/projects/cxr-cache/pad_aspect"
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
PERCLASS=ops/perclass_w02.json

# 线上 77.72 = control_backup（w02 重训替换）。这是现在的底座。
BASE_CSV_7772=""
for c in "11.01作业/提交_20261101/cand_control_backup.csv" \
         "10.27作业/提交_20261027/submission77.71.csv"; do
  [ -s "$c" ] && { BASE_CSV_7772=$c; break; }
done
# 四个待重训成员：短名 → 原 config（**逐字节复用，一个键都不改**）
declare -A CFG=(
  [g04]=experiments/batch_20261021_b/configs/g04_densenet201_320_e10_s42_full.yaml
  [i05]=experiments/batch_20261105_a/configs/i05_efficientnetv2s_full_e6_grouped_hflip_s7.yaml
  [t02]=experiments/batch_20261106_a/configs/t02_efficientnetv2s_full_e8_grouped_hflip_s7.yaml
  [m02]=experiments/batch_20261025_b/configs/m02_convnext_t_ssl_320_e10_s42_full.yaml
)
declare -A OLD=(
  [g04]=g04_densenet201_320_e10_s42_full
  [i05]=i05_efficientnetv2s_full_e6_grouped_hflip_s7
  [t02]=t02_efficientnetv2s_full_e8_grouped_hflip_s7
  [m02]=m02_convnext_t_ssl_320_e10_s42_full
)
BASE7="g04_densenet201_320_e10_s42_full
i05_efficientnetv2s_full_e6_grouped_hflip_s7
k01_convnext_t_320_e25_s7_full
k04_convnext_s_320_e25_s42_full
m02_convnext_t_ssl_320_e10_s42_full
t02_efficientnetv2s_full_e8_grouped_hflip_s7
w02_convnextbase_full_e10_grouped_hflip_s7"
EXPECT_AUC=0.8212526      # w02 表 study-mean 融合（锚点）
RT_TOL=0.005              # 重训与底座单模差异上限，超过就不算"等价重训"
AGG_PASS=0.002            # 聚合方式要成立，相对 study-mean 至少要这么多

echo "===== b1101a RETRAIN x4 + AGG DIAG $(date '+%F %T') ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>}"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：环境与前置 ====="
nvidia-smi -L 2>/dev/null | grep -q '^GPU' || { echo "[FAIL] 无 GPU，必须 sbatch"; exit 4; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

"$CXR_PYTHON" ops/check_cache.py "$CXR_CACHE_320" --expect-size 320 2>&1 | tee "$LOGS/check_cache.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[FAIL] 缓存校验没过"; exit 4; }

git fetch origin >/dev/null 2>&1 || true
echo "HEAD=$(git rev-parse HEAD)"

if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
MD5=$(md5sum "$SPLIT" | awk '{print $1}')
[ "$MD5" = "bb6f3d283154c2aee6cf898dd9db33cd" ] || { echo "[FAIL] split md5 不符: $MD5"; exit 4; }
echo "[OK] split $SPLIT md5 $MD5"

for f in ops/agg_diagnose.py ops/force_swap.py "$PERCLASS" "$VALID_LABELS"; do
  [ -s "$f" ] && echo "[OK] $f" || { echo "[FAIL] 缺 $f"; exit 4; }
done
[ -n "$BASE_CSV_7772" ] && echo "[OK] 底座 $BASE_CSV_7772 ($(sha256sum "$BASE_CSV_7772" | cut -c1-16))" \
  || { echo "[FAIL] 找不到底座 CSV"; exit 4; }

echo ""
echo "--- 四份 config：必须与原始逐字节相同（这就是「同配置」的全部凭据）---"
declare -A CFG_SHA
for r in g04 i05 t02 m02; do
  c=${CFG[$r]}
  [ -s "$c" ] || { echo "[FAIL] 缺 $r 的 config: $c"; exit 4; }
  CFG_SHA[$r]=$(sha256sum "$c" | awk '{print $1}')
  echo "  [OK] $r  $(basename "$c")  sha256=${CFG_SHA[$r]:0:16}"
  # 关键键必须齐（防止 config 被别处改坏）
  grep -qxF 'valid_official: true' "$c" || { echo "  [FAIL] $r 不是全量训练"; exit 4; }
  grep -qxF 'size: 320' "$c" || { echo "  [FAIL] $r 不是 320"; exit 4; }
done

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：给 study 聚合定价（用现有 7 成员，图级概率）====="
echo "  为什么先做这个：它决定「聚合」这条轴值不值得投入，而且只要 12 分钟。"
"$CXR_PYTHON" scripts/collect_member_probs.py \
  --run-ids $BASE7 --split valid \
  --data-dir "$CXR_DATA" --cache-root $CACHE_ROOTS \
  --batch-size 64 --workers 4 --save-image-level \
  --out "$OUT/_probs/valid_base7_img.npz" 2>&1 | tee "$LOGS/collect_base7_valid.log"
COL1=${PIPESTATUS[0]}
echo "collect(base7, valid, 图级) rc=$COL1"

AGG_VERDICT="NOT_RUN"
AGG_GAIN=""
if [ -s "$OUT/_probs/valid_base7_img.npz" ]; then
  "$CXR_PYTHON" ops/agg_diagnose.py \
    --npz "$OUT/_probs/valid_base7_img.npz" \
    --labels-csv "$VALID_LABELS" \
    --per-class-json "$PERCLASS" \
    --expect-auc "$EXPECT_AUC" \
    --out "$OUT/agg_report_base7.json" 2>&1 | tee "$LOGS/agg_diagnose_base7.log"
  AGG_RC=${PIPESTATUS[0]}
  echo "agg_diagnose rc=$AGG_RC"
  if [ "$AGG_RC" -eq 0 ]; then
    read -r AGG_VERDICT AGG_GAIN < <("$CXR_PYTHON" - "$OUT/agg_report_base7.json" "$AGG_PASS" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
thr = float(sys.argv[2])
f = r["fused"]
cur = f["current"]
best_tag, best_val = None, cur
for k, v in f.items():
    if k in ("current", "image_upper") or not isinstance(v, (int, float)):
        continue
    if v > best_val:
        best_tag, best_val = k, v
gain = best_val - cur
print(f"{'PASS' if gain >= thr else 'CLOSE'} {gain:+.6f}")
PY
)
    echo "  → 聚合轴判定 $AGG_VERDICT  最好的一种相对 study-mean $AGG_GAIN（门槛 +$AGG_PASS）"
    "$CXR_PYTHON" -c "
import json
r=json.load(open('$OUT/agg_report_base7.json',encoding='utf-8'))
for m in r['members']:
    print('    %-12s agg=%-5s 图级=%.6f mean=%.6f max=%.6f' % (
        m['rid'].split('_')[0], m['agg_trained'], m['auc_image'], m['auc_study_mean'], m['auc_study_max']))
print('    融合：', {k:(round(v,6) if isinstance(v,(int,float)) else v) for k,v in r['fused'].items()})
" || true
  else
    AGG_VERDICT="ANCHOR_FAIL"
    echo "  [FAIL] 锚点对不上 —— 标签口径或聚合实现有问题，聚合结论作废"
  fi
else
  echo "  [WARN] 图级概率没收集到，跳过聚合诊断"
fi

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：同配置重训 4 份（g04 / i05 / t02 / m02）====="
echo "  config 一个键都不改，只换 --out 和 --run-id。这就是 control_backup 那次的做法。"
declare -A RT_ID
declare -A RT_DIR
RT_OK=""
for r in g04 i05 t02 m02; do
  c=${CFG[$r]}
  TAG=$(basename "$c" .yaml)_rt
  RT_ID[$r]=$TAG
  RT_DIR[$r]=$OUT/$TAG
  # 再确认一次 config 没被本脚本以外的东西动过
  NOW=$(sha256sum "$c" | awk '{print $1}')
  [ "$NOW" = "${CFG_SHA[$r]}" ] || { echo "  [FAIL] $r 的 config 在任务 1 期间被改过，跳过"; continue; }
  echo "  --- $TAG 开始 $(date '+%T') ---"
  "$CXR_PYTHON" src/train.py \
    --config "$c" --out "${RT_DIR[$r]}" --run-id "$TAG" --data-split "$SPLIT" \
    > "$LOGS/train_$r.log" 2>&1
  RC=$?
  echo "  $TAG rc=$RC 结束 $(date '+%T')"
  if [ "$RC" -eq 0 ] && [ -s "${RT_DIR[$r]}/metrics.json" ] && [ -s "${RT_DIR[$r]}/best.pth" ]; then
    "$CXR_PYTHON" -c "
import json
m=json.load(open('${RT_DIR[$r]}/metrics.json',encoding='utf-8'))
print('    train_images=%s（30344=全量） macro_auc=%.6f e%s %s分钟'%(
    m.get('train_images'), m.get('macro_auc') or -1, m.get('epochs'), m.get('minutes')))
assert m.get('train_images')==30344, '不是全量口径'
" && RT_OK="$RT_OK $r" || echo "    [FAIL] 不是全量口径，丢弃"
  else
    echo "    [FAIL] 没落盘"; tail -20 "$LOGS/train_$r.log"
  fi
done
echo "重训成功：[${RT_OK} ]"

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：单模等价性核查（重训 vs 底座，判据 |Δ| ≤ $RT_TOL）====="
SWAP_OK=""
if [ -n "$RT_OK" ]; then
  IDS=""
  for r in $RT_OK; do IDS="$IDS ${RT_ID[$r]}"; done
  for split in valid test; do
    "$CXR_PYTHON" scripts/collect_member_probs.py \
      --run-ids $IDS --split $split \
      --data-dir "$CXR_DATA" --cache-root $CACHE_ROOTS \
      --batch-size 64 --workers 4 --save-image-level \
      --out "$OUT/_probs/${split}_rt.npz" 2>&1 | tee "$LOGS/collect_rt_$split.log"
    echo "collect(rt, $split) rc=${PIPESTATUS[0]}"
  done
  if [ -s "$OUT/_probs/valid_rt.npz" ]; then
    "$CXR_PYTHON" - "$OUT/_probs/valid_rt.npz" "$VALID_LABELS" "$RT_TOL" <<'PY' 2>&1 | tee "$LOGS/rt_equivalence.log"
import csv, json, sys
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score

# 基线：原始 4 成员在 base7 图级 npz 里的 study-mean 分
BASE = {"g04": 0.798120, "i05": 0.803890, "t02": 0.803949, "m02": 0.802006}

d = np.load(sys.argv[1], allow_pickle=True)
tol = float(sys.argv[3])
sids = [str(s) for s in d["study_ids"]]
lab = {}
with Path(sys.argv[2]).open(encoding="utf-8-sig", newline="") as f:
    rd = csv.reader(f); head = [h.strip().lower() for h in next(rd)]
    i_s, i_c = head.index("study_id"), head.index("predict_class")
    for r in rd:
        if len(r) <= max(i_s, i_c): continue
        s = r[i_s].strip()
        if not s: continue
        v = lab.setdefault(s, np.zeros(10))
        raw = r[i_c].strip()
        if raw and raw.lower() not in ("nan", "none", "null"):
            for p in raw.split(";"):
                p = p.strip()
                if p.isdigit() and 1 <= int(p) <= 10: v[int(p)-1] = 1.0
keep = [i for i, s in enumerate(sids) if s in lab]
Y = np.asarray([lab[sids[i]] for i in keep])
ok = []
for k in d.files:
    if not k.endswith("__probs"): continue
    rid = k[:-7]; short = rid.split("_")[0]
    P = np.asarray(d[k], dtype=np.float64)[keep]
    per = [roc_auc_score(Y[:, c], P[:, c]) for c in range(10) if Y[:, c].min() != Y[:, c].max()]
    a = float(np.mean(per))
    base = BASE.get(short)
    if base is None:
        print(f"  {short:<6} {a:.6f}  （无基线，跳过）"); continue
    delta = a - base
    verdict = "OK" if abs(delta) <= tol else "DIFF"
    print(f"  {short:<6} {a:.6f}  底座 {base:.6f}  Δ={delta:+.6f}  {verdict}")
    if verdict == "OK": ok.append(short)
print()
print("等价重训：", ok)
Path(sys.argv[1] + ".equivalent.txt").write_text("\n".join(ok) + "\n", encoding="utf-8")
PY
    # 读回通过的短名，用于替换
    [ -s "$OUT/_probs/valid_rt.npz.equivalent.txt" ] && SWAP_OK=$(tr '\n' ' ' < "$OUT/_probs/valid_rt.npz.equivalent.txt")
  fi
fi
echo "可替换的（等价重训）：[ $SWAP_OK ]"

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：出替换候选 CSV（每次只换一个成员，改动幅度落在安全区）====="
CANDS="$OUT/candidates.txt"
: > "$CANDS"
NPZ_T=""
for c in "$OUT/_probs/test_rt.npz" "results/batch_20261122_a/_probs_all/test_all.npz"; do
  [ -s "$c" ] && { NPZ_T=$c; break; }
done
echo "test 概率源：${NPZ_T:-<无>}"
NCSV=0
for r in $SWAP_OK; do
  [ -n "$NPZ_T" ] || break
  echo "  --- ${OLD[$r]}  →  ${RT_ID[$r]} ---"
  "$CXR_PYTHON" ops/force_swap.py \
    --base-csv "$BASE_CSV_7772" --per-class-json "$PERCLASS" --npz "$NPZ_T" \
    --replace "${OLD[$r]}=${RT_ID[$r]}" \
    --out "$OUT/cand_rt_${r}.csv" --budget-mb 500 2>&1 | tee "$LOGS/swap_$r.log"
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then
    echo "rt_$r	$OUT/cand_rt_${r}.csv	expect=微正或不变（等价重训替换）	换掉 ${OLD[$r]}" >> "$CANDS"
    NCSV=$((NCSV+1))
  fi
done
[ "$NCSV" -gt 0 ] || echo "  [WARN] 一份替换 CSV 都没出（可能重训全部超差或 collect 失败）"

# ================================================================ 任务 5
echo ""
echo "===== 任务 5：汇总 ====="
{
  echo "# batch_20261101_a —— 同配置重训 x4 + study 聚合定价"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 底座"
  echo "  $BASE_CSV_7772  sha256=$(sha256sum "$BASE_CSV_7772" | awk '{print $1}')"
  echo "  线上 77.72（control_backup，w02 等价重训替换）；在此之前 77.71"
  echo ""
  echo "## 任务 1：study 聚合定价"
  echo "  判定 $AGG_VERDICT   相对 study-mean $AGG_GAIN   门槛 +$AGG_PASS"
  cat "$LOGS/agg_diagnose_base7.log" 2>/dev/null || echo "(无)"
  echo ""
  echo "## 任务 2：重训"
  for r in g04 i05 t02 m02; do
    echo "  $r → ${RT_ID[$r]}"
  done
  echo ""
  echo "## 任务 3：等价性"
  cat "$LOGS/rt_equivalence.log" 2>/dev/null || echo "(无)"
  echo ""
  echo "## 任务 4：候选"
  cat "$CANDS" 2>/dev/null || echo "(无)"
} > "$OUT/REPORT_batch20261101a.md"

echo ""
echo "--- 候选清单 ---"
cat "$CANDS" 2>/dev/null || true

echo ""
echo "--- CSV 校验 ---"
for f in "$OUT"/cand_rt_*.csv; do
  [ -s "$f" ] || continue
  "$CXR_PYTHON" - "$f" <<'PY'
import csv, hashlib, sys
from pathlib import Path
p = Path(sys.argv[1]); raw = p.read_bytes()
rows = list(csv.reader(p.open(encoding="utf-8")))
per, study = {}, []
for r in rows[1:]:
    sid = r[1]
    if sid not in per: study.append(sid); per[sid] = 0
    per[sid] += 1
assert rows[0] == ["Subject_id","Study_id","Predict_class","Probability"], rows[0]
assert len(rows) == 14141, len(rows)
assert len(study) == 1414, len(study)
assert all(v == 10 for v in per.values())
vals = [float(r[3]) for r in rows[1:]]
assert all(0.0 <= x <= 1.0 for x in vals)
print(f"  {p.name:<24} {len(raw)} B  sha={hashlib.sha256(raw).hexdigest()[:16]}  OK")
PY
done

echo ""
echo "===== 回传清单（只要这些）====="
echo "  $LOGS/agg_diagnose_base7.log   ← 聚合定价（这条最重要）"
echo "  $OUT/agg_report_base7.json"
echo "  $LOGS/rt_equivalence.log       ← 重训等价性"
echo "  $LOGS/train_g04.log train_i05.log train_t02.log train_m02.log（有失败才贴尾部）"
echo "  $OUT/candidates.txt"
echo "  $OUT/cand_rt_*.csv"
echo "  $OUT/REPORT_batch20261101a.md"
echo "  ⚠️ 不用打包成 zip、不用写分析报告。失败才贴报错最后 30 行。"
sha256sum "$OUT"/*.csv 2>/dev/null | tee "$OUT/SHA256SUMS.txt" || true
echo "===== b1101a DONE $(date '+%F %T') ====="
