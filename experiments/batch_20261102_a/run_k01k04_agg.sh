#!/bin/bash
# batch_20261102_a —— ①补完剩下 2 个成员的重训替换 ②把被门槛挡住的 2 份也出成 CSV ③逐类聚合诊断 ④探 T4 节点
#
# ============================ 这一批要解决什么 ============================
#
# 上一批（20261101_a）的结论：
#   聚合：per-member +0.0004（< 门槛 0.002），study-max 反而 -0.0022 → 全局换聚合方式不成立。
#         但**图级上界比 study 高 +0.0049**，说明聚合这一步确实丢了排序能力，只是 mean/max 拿不回。
#   重训：g04 -0.0026 OK / m02 -0.0003 OK / i05 -0.0061 DIFF / t02 -0.0085 DIFF。
#         我设的 ±0.005 门槛把 i05/t02 挡掉了 —— **那道门槛没有依据**：
#         八次线上实测已经证明本地增益与线上无关，而平台保留最高分，所以押注成本是 0。
#         i05/t02 的替换 CSV 应该直接试，不该被门槛挡。
#
# 这一批四件事：
#   A. 重训剩下 2 个 e25 成员：k01（convnext_t）/ k04（convnext_s），config 逐字节复用
#   B. **把 i05 / t02 的替换也出成 CSV**（用上一批已经 collect 好的 test 概率），不设门槛
#   C. 逐类聚合诊断：评测是「10 个独立逐类 AUC 再等权平均」，所以聚合方式也该逐类选。
#      用 ops/agg_diagnose.py --per-class-agg，带**按患者分组的 5 折折外验证**
#      防止 2^10 种组合的过拟合。判据：OOF 增益 ≥ +0.002 才值得改提交管线。
#   D. 探集群有没有 T4 节点（第 7 条的评测硬件），只查询、不跑。
#
# ============================ 关于规则的两条硬约束 ============================
#   1. 第 8 条 500MB：计入「推理实际加载的权重 + config + 归一化统计量 + 引擎」。
#      我们 submit/model/ 里 7 个 fp32 .pth 是 1008MB，**超标 2 倍，那个包不能交**。
#      唯一合规的是 Round Q 的 DEPLOY 包（int8 存 w02 矩阵 + FP16，解压 421MB）。
#      本批只出 CSV，不碰部署包。
#   2. 第 7 条延迟分档：≤100ms 认定；100–150ms 可优化复测一次；>150ms 直接不认定。
#      我们只有 RTX5090 的 106–136ms，T4 从未测过。本批只做节点探测，不测速。
#
# 时间：k01 ~60min + k04 ~60min + collect ~12min + 诊断/CSV ~8min ≈ 2 小时 20 分。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=3:50:00 \
#     --wrap="bash experiments/batch_20261102_a/run_k01k04_agg.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261102_a
PREV=results/batch_20261101_a
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/_probs"

CACHE_ROOTS="$HOME/projects/cxr-cache $HOME/projects/cxr-cache/pad_aspect"
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
PERCLASS=ops/perclass_w02.json

# 底座 = 线上 77.72。真实来源是 Round Q 的部署目录，上一批已经复制到 11.01作业 下。
BASE_CSV=""
for c in "11.01作业/提交_20261101/cand_control_backup.csv" \
         "results/gpt_20261101_q/deploy_v1/q_control_backup/submission.csv" \
         "10.27作业/提交_20261027/submission77.71.csv"; do
  [ -s "$c" ] && { BASE_CSV=$c; break; }
done

declare -A CFG=(
  [k01]=experiments/batch_20261024_b/configs/k01_convnext_t_320_e25_s7_full.yaml
  [k04]=experiments/batch_20261024_b/configs/k04_convnext_s_320_e25_s42_full.yaml
  # i05/t02 本批**不重训**，只在 CFG 里登记，用来推导上一批已经训好的 _rt 名字，
  # 避免手写 run_id 拼错（上一批的命名规则就是 basename(config) + "_rt"）。
  [i05]=experiments/batch_20261105_a/configs/i05_efficientnetv2s_full_e6_grouped_hflip_s7.yaml
  [t02]=experiments/batch_20261106_a/configs/t02_efficientnetv2s_full_e8_grouped_hflip_s7.yaml
)
declare -A OLD=(
  [k01]=k01_convnext_t_320_e25_s7_full
  [k04]=k04_convnext_s_320_e25_s42_full
  [i05]=i05_efficientnetv2s_full_e6_grouped_hflip_s7
  [t02]=t02_efficientnetv2s_full_e8_grouped_hflip_s7
)
BASE7="g04_densenet201_320_e10_s42_full
i05_efficientnetv2s_full_e6_grouped_hflip_s7
k01_convnext_t_320_e25_s7_full
k04_convnext_s_320_e25_s42_full
m02_convnext_t_ssl_320_e10_s42_full
t02_efficientnetv2s_full_e8_grouped_hflip_s7
w02_convnextbase_full_e10_grouped_hflip_s7"
EXPECT_AUC=0.8212526
AGG_PASS=0.002

echo "===== b1102a k01+k04 RETRAIN / i05+t02 CSV / PER-CLASS AGG / T4 PROBE ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：环境、前置、T4 节点探测 ====="
nvidia-smi -L 2>/dev/null | grep -q '^GPU' || { echo "[FAIL] 无 GPU，必须 sbatch"; exit 4; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

"$CXR_PYTHON" ops/check_cache.py "$CXR_CACHE_320" --expect-size 320 2>&1 | tee "$LOGS/check_cache.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[FAIL] 缓存校验没过"; exit 4; }

if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
MD5=$(md5sum "$SPLIT" | awk '{print $1}')
[ "$MD5" = "bb6f3d283154c2aee6cf898dd9db33cd" ] || { echo "[FAIL] split md5 不符"; exit 4; }
echo "[OK] split md5 $MD5"

for f in ops/agg_diagnose.py ops/force_swap.py "$PERCLASS" "$VALID_LABELS"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
[ -n "$BASE_CSV" ] || { echo "[FAIL] 找不到底座 CSV（77.72 那份）"; exit 4; }
echo "[OK] 底座 $BASE_CSV"
echo "     sha256 $(sha256sum "$BASE_CSV" | awk '{print $1}')"

echo ""
echo "--- T4 节点探测（规则第 7 条：评测硬件是 T4；只查询，不跑）---"
{
  echo "时间 $(date '+%F %T')  节点 $(hostname)"
  echo ""
  echo "[1] sinfo 分区与 GRES"
  sinfo -o "%20P|%12G|%25N|%8c|%12m|%35f" 2>&1 || echo "(sinfo 不可用)"
  echo ""
  echo "[2] 全节点 Gres 列表（找 T4 / 1080 / 其他小卡）"
  scontrol show node 2>/dev/null | grep -E "^NodeName|Gres=" | paste - - 2>/dev/null | sort -u \
    || echo "(scontrol 不可用)"
  echo ""
  echo "[3] 关键字匹配 T4"
  if scontrol show node 2>/dev/null | grep -qi "t4"; then
    echo "命中："
    scontrol show node 2>/dev/null | grep -i "t4"
  else
    echo "未发现含 't4' 的节点或 Gres 描述 —— 集群可能没有 T4"
  fi
  echo ""
  echo "[4] 历史作业见过的 GPU 型号（从账本推断）"
  sacct -X -o JobID,JobName,NodeList,AllocTRES%60 -S 2026-10-01 2>/dev/null \
    | grep -E "gres/gpu" | tail -30 || echo "(sacct 不可用或无记录)"
  echo ""
  echo "[5] 本节点 GPU 型号（当前作业）"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
} 2>&1 | tee "$LOGS/t4_probe.log"
echo "  → T4 探测结果见 $LOGS/t4_probe.log（回传这个文件）"

echo ""
echo "--- 两份 config：必须与原始逐字节相同 ---"
declare -A CFG_SHA
for r in k01 k04; do
  c=${CFG[$r]}
  [ -s "$c" ] || { echo "[FAIL] 缺 $r config: $c"; exit 4; }
  CFG_SHA[$r]=$(sha256sum "$c" | awk '{print $1}')
  echo "  [OK] $r $(basename "$c") sha256=${CFG_SHA[$r]:0:16}"
  grep -qxF 'valid_official: true' "$c" || { echo "  [FAIL] $r 不是全量"; exit 4; }
done

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：重训 k01 / k04（e25，串行，约 2 小时）====="
echo "  config 一个键都不改，只换 --out / --run-id。"
declare -A RT_ID RT_DIR
RT_OK=""
for r in k01 k04; do
  c=${CFG[$r]}; TAG=$(basename "$c" .yaml)_rt
  RT_ID[$r]=$TAG; RT_DIR[$r]=$OUT/$TAG
  NOW=$(sha256sum "$c" | awk '{print $1}')
  [ "$NOW" = "${CFG_SHA[$r]}" ] || { echo "  [FAIL] $r config 被改过，跳过"; continue; }
  echo "  --- $TAG 开始 $(date '+%T') ---"
  "$CXR_PYTHON" src/train.py --config "$c" --out "${RT_DIR[$r]}" \
    --run-id "$TAG" --data-split "$SPLIT" > "$LOGS/train_$r.log" 2>&1
  RC=$?
  echo "  $TAG rc=$RC 结束 $(date '+%T')"
  if [ "$RC" -eq 0 ] && [ -s "${RT_DIR[$r]}/metrics.json" ] && [ -s "${RT_DIR[$r]}/best.pth" ]; then
    "$CXR_PYTHON" -c "
import json
m=json.load(open('${RT_DIR[$r]}/metrics.json',encoding='utf-8'))
print('    train_images=%s macro_auc=%.6f e%s %s分钟'%(m.get('train_images'),
      m.get('macro_auc') or -1, m.get('epochs'), m.get('minutes')))
assert m.get('train_images')==30344, '不是全量'
" && RT_OK="$RT_OK $r" || echo "    [FAIL] 不是全量口径"
  else
    echo "    [FAIL] 没落盘"; tail -15 "$LOGS/train_$r.log"
  fi
done
echo "重训成功：[${RT_OK} ]"

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：collect 新成员（图级 + study 级）====="
if [ -n "$RT_OK" ]; then
  IDS=""
  for r in $RT_OK; do IDS="$IDS ${RT_ID[$r]}"; done
  for split in valid test; do
    "$CXR_PYTHON" scripts/collect_member_probs.py --run-ids $IDS --split $split \
      --data-dir "$CXR_DATA" --cache-root $CACHE_ROOTS \
      --batch-size 64 --workers 4 --save-image-level \
      --out "$OUT/_probs/${split}_new.npz" 2>&1 | tee "$LOGS/collect_new_$split.log"
    echo "collect($split) rc=${PIPESTATUS[0]}"
  done
fi

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：等价性核查（**只记录，不过滤** —— 押注成本为 0）====="
if [ -s "$OUT/_probs/valid_new.npz" ]; then
  "$CXR_PYTHON" - "$OUT/_probs/valid_new.npz" "$VALID_LABELS" <<'PY' 2>&1 | tee "$LOGS/rt_equivalence.log"
import csv, sys
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
BASE = {"k01": 0.794986, "k04": 0.801637}
d = np.load(sys.argv[1], allow_pickle=True)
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
for k in d.files:
    if not k.endswith("__probs"): continue
    rid = k[:-7]; short = rid.split("_")[0]
    P = np.asarray(d[k], dtype=np.float64)[keep]
    per = [roc_auc_score(Y[:, c], P[:, c]) for c in range(10) if Y[:, c].min() != Y[:, c].max()]
    a = float(np.mean(per)); base = BASE.get(short)
    if base is None: print(f"  {short:<6} {a:.6f}"); continue
    print(f"  {short:<6} {a:.6f}  底座 {base:.6f}  Δ={a-base:+.6f}")
print()
print("注：上一批把 |Δ|>0.005 判为 DIFF 并挡掉 i05/t02，那道门槛没有依据 ——")
print("    本地增益与线上无关（八次实测），而平台保留最高分，所以本批全部出 CSV。")
PY
fi

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：出替换候选 CSV（4 份：k01/k04 新训 + i05/t02 补出）====="
CANDS="$OUT/candidates.txt"
: > "$CANDS"

# force_swap 需要「被替换的旧成员 + 新成员」的 test 概率**都在** npz 里，
# 上一批就是因为只传了新成员那份 npz 而失败。这里把旧成员池一起传。
NPZ_LIST=""
for c in "$OUT/_probs/test_new.npz" \
         "$PREV/_probs/test_rt.npz" \
         "results/batch_20261122_a/_probs_all/test_all.npz"; do
  [ -s "$c" ] && NPZ_LIST="$NPZ_LIST $c"
done
echo "test 概率源：$NPZ_LIST"
if [ -z "$NPZ_LIST" ]; then
  echo "  [FAIL] 一份 test npz 都没有"; exit 4
fi

NCSV=0
add_csv () {   # $1=短名  $2=新 run_id
  local r=$1 nid=$2
  echo "  --- ${OLD[$r]}  →  $nid"
  "$CXR_PYTHON" ops/force_swap.py \
    --base-csv "$BASE_CSV" --per-class-json "$PERCLASS" --npz $NPZ_LIST \
    --replace "${OLD[$r]}=$nid" \
    --out "$OUT/cand_rt_${r}.csv" --budget-mb 500 2>&1 | tee "$LOGS/swap_$r.log"
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then
    echo "rt_$r	$OUT/cand_rt_${r}.csv	expect=微正或不变	换掉 ${OLD[$r]} → $nid" >> "$CANDS"
    NCSV=$((NCSV+1))
  else
    echo "  [WARN] $r 没出 CSV（多半是成员不在 npz 里）"
  fi
}

for r in $RT_OK; do add_csv "$r" "${RT_ID[$r]}"; done

# i05 / t02：上一批已经训好并 collect 过（在 $PREV/_probs/test_rt.npz 里）
for r in i05 t02; do
  c=${CFG[$r]}
  if [ ! -s "$c" ]; then
    echo "  [WARN] 缺 $r 的 config，无法推导 _rt 名，跳过"; continue
  fi
  nid=$(basename "$c" .yaml)_rt          # 与上一批的命名规则一致
  # 上一批的 collect 产物必须含这个 run_id，否则 force_swap 找不到新成员
  if ! "$CXR_PYTHON" -c "
import sys, numpy as np
d = np.load('$PREV/_probs/test_rt.npz', allow_pickle=True)
sys.exit(0 if '$nid' + '__probs' in d.files else 1)
" 2>/dev/null; then
    echo "  [WARN] $PREV/_probs/test_rt.npz 里没有 $nid，跳过 $r"
    echo "         （上一批若没 collect 成，就先不交这份，不硬造）"
    continue
  fi
  add_csv "$r" "$nid"
done

echo "候选数 $NCSV"

# ================================================================ 任务 5
echo ""
echo "===== 任务 5：逐类聚合诊断（评测是 10 个独立逐类 AUC 再平均）====="
AGG_VERDICT="NOT_RUN"; AGG_GAIN=""
"$CXR_PYTHON" scripts/collect_member_probs.py --run-ids $BASE7 --split valid \
  --data-dir "$CXR_DATA" --cache-root $CACHE_ROOTS \
  --batch-size 64 --workers 4 --save-image-level \
  --out "$OUT/_probs/valid_base7_img.npz" 2>&1 | tee "$LOGS/collect_base7.log"

if [ -s "$OUT/_probs/valid_base7_img.npz" ]; then
  "$CXR_PYTHON" ops/agg_diagnose.py \
    --npz "$OUT/_probs/valid_base7_img.npz" --labels-csv "$VALID_LABELS" \
    --per-class-json "$PERCLASS" --per-class-agg --cv-folds 5 --min-pos 30 \
    --out "$OUT/agg_report_perclass.json" 2>&1 | tee "$LOGS/agg_perclass.log"
  echo "agg(per-class) rc=${PIPESTATUS[0]}"
  if [ -s "$OUT/agg_report_perclass.json" ]; then
    read -r AGG_VERDICT AGG_GAIN < <("$CXR_PYTHON" - "$OUT/agg_report_perclass.json" "$AGG_PASS" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
pc = r.get("per_class_agg")
if not pc or pc.get("oof_gain") is None or pc["oof_gain"] != pc["oof_gain"]:
    print("NO_OOF nan"); raise SystemExit
g = pc["oof_gain"]
print(f"{'PASS' if g >= float(sys.argv[2]) else 'CLOSE'} {g:+.6f}")
PY
)
    echo "  → 逐类聚合判定 $AGG_VERDICT  OOF 增益 $AGG_GAIN（门槛 +$AGG_PASS）"
  fi
fi

# ================================================================ 任务 6
echo ""
echo "===== 任务 6：汇总 ====="
{
  echo "# batch_20261102_a — k01/k04 重训 + i05/t02 补 CSV + 逐类聚合 + T4 探测"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 底座（线上 77.72）"
  echo "  $BASE_CSV"
  echo "  sha256 $(sha256sum "$BASE_CSV" | awk '{print $1}')"
  echo ""
  echo "## T4 探测"
  head -40 "$LOGS/t4_probe.log" 2>/dev/null
  echo ""
  echo "## 重训等价性（只记录）"
  cat "$LOGS/rt_equivalence.log" 2>/dev/null || echo "(无)"
  echo ""
  echo "## 逐类聚合"
  echo "  判定 $AGG_VERDICT  OOF 增益 $AGG_GAIN"
  echo ""
  echo "## 候选"
  cat "$CANDS" 2>/dev/null || echo "(无)"
} > "$OUT/REPORT_batch20261102a.md"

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
assert len(rows) == 14141 and len(study) == 1414
assert all(v == 10 for v in per.values())
vals = [float(r[3]) for r in rows[1:]]
assert all(0.0 <= x <= 1.0 for x in vals)
print(f"  {p.name:<22} {len(raw)} B  CR={raw.count(bytes([13]))}  "
      f"sha={hashlib.sha256(raw).hexdigest()[:16]}  OK")
PY
done

echo ""
echo "===== 回传清单（就这些，不要打包、不要写报告）====="
echo "  $LOGS/t4_probe.log            ← 有没有 T4 节点、能不能用"
echo "  $LOGS/agg_perclass.log        ← 逐类聚合（含 OOF）"
echo "  $OUT/agg_report_perclass.json"
echo "  $LOGS/rt_equivalence.log"
echo "  $OUT/candidates.txt + cand_rt_*.csv"
echo "  失败才贴报错最后 30 行"
sha256sum "$OUT"/*.csv 2>/dev/null | tee "$OUT/SHA256SUMS.txt" || true
echo "===== b1102a DONE $(date '+%F %T') ====="
