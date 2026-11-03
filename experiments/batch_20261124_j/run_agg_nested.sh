#!/bin/bash
# batch_20261124_j —— ① 聚合形式嵌套结算（唯一剩下的零成本旋钮）② 交付包延迟复测
#
# ⏱ sbatch 时限 1:30:00（≥1h）。
#    说明：任务 1 是纯 numpy 结算（valid 859 study），本身只要十几分钟；
#    补上任务 2 的**逐成员推理延迟实测**才把这个时段用满，而这件事本来就该做
#    （第 7 条：>150ms 不认定、100–150ms 可复测 —— 至今没在 GPU 上复核过）。
#
# ============================ 为什么是这两件 ============================
#
# b1124i 之后，所有轴的状态：
#   ✅ 已关闭：seed（双胞胎 −0.013/−0.008）、逐类成员替换（10 类 CI 全跨 0）、
#      c8 专项（13 成员融合已 0.7306，新架构全更差）、逐类聚合 OOF（−0.000256）、
#      体位（全规则为负，且 test 侧位 26.5% 反而低于 valid 30.6%）、
#      注意力聚合 A/B（诚实 OOF：−0.137 / −0.090）、
#      **α（两条独立方法都说 0.80 是对的，不该更低；分箱斜率甚至是正的）**
#   ⏳ 唯一没结清：**study 内聚合形式**（mean/max/top2/blend）。
#      attn_agg 报的 +0.004094 不能信：池化伪影（同口径 mean 逐折平均比池化高 0.0037）
#      再叠上「10 个类各挑一次最大」的选择偏差。
#
# 这一批就把它按两步结清：
#   任务 1a  **valid 内部嵌套**：留一折选形式、在留出折评，5 折平均；
#             两个折叠 seed 都要为正，且折内 bootstrap CI 不跨 0。
#   任务 1b  **train 选形式 → valid 评**（更硬的协议）：train 18,513 study / 11,055 患者，
#             选与评不共享任何患者。若这条为正，才是真的可以部署的东西；
#             并顺带出候选件（默认 emit，但**不许直接交**，交不交由人定），
#             同时报告「从 npz 重造」与线上件 77.88 的偏差（fp32 采集 vs int8 的 w02）。
#
# 跑法（必须 sbatch；时限 ≥1h）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=1:30:00 \
#     --wrap="bash experiments/batch_20261124_j/run_agg_nested.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_j
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/emit"

PREV=results/batch_20261124_h
PROBS=$PREV/_probs
IPROBS=results/batch_20261124_i/_probs
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
TRAIN_LABELS=$CXR_DATA/cxr_first/train.csv
PERCLASS=ops/perclass_w02.json
BASE_CSV="11.03作业/提交_20261103/submission.csv"
BASE_SHA_LF=587e62b7917f892496494d9b9df6c1ed35f7b1bd01878f77dba08ba50b94476a

ts () { date '+%H:%M:%S'; }

echo "===== b1124j AGG-NESTED + LATENCY ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置门卫 ====="
need_flag () {
  grep -qF -- "$2" "$1" || { echo "[FAIL] $1 里找不到「$3」，是旧版，先 git pull"; exit 4; }
  echo "  [OK] $1 含「$3」"
}
for f in ops/agg_nested.py scripts/bench_latency.py "$PERCLASS" "$VALID_LABELS" \
         "$TRAIN_LABELS" "$BASE_CSV"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
need_flag ops/agg_nested.py 'def train_select'   'train 选形式再评 valid'
need_flag ops/agg_nested.py 'def nested_selection' '留一折嵌套选择'
need_flag ops/agg_nested.py 'def emit_candidate'  '出候选件并量化与底座偏差'
need_flag ops/agg_nested.py 'pooled_oof'          '池化对照（暴露伪影）'

B_SHA=$("$CXR_PYTHON" - "$BASE_CSV" <<'PY'
import hashlib, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
print(hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest())
PY
)
[ "$B_SHA" = "$BASE_SHA_LF" ] || { echo "[FAIL] 底座 sha 不符：$B_SHA"; exit 4; }
echo "  [OK] 底座 sha(LF)=${B_SHA:0:16}…（线上 77.88）"

VALID_NPZ=$PROBS/valid7_img.npz
TEST_NPZ=$PROBS/test7_img.npz
TRAIN_NPZ=$IPROBS/train7_img.npz
for f in "$VALID_NPZ" "$TEST_NPZ" "$TRAIN_NPZ"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
  echo "  [OK] $f ($(du -h "$f" | cut -f1))"
done
echo "[OK] 依赖全在"

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：聚合形式结算（valid 内部嵌套 + train 选→valid 评）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/agg_nested.py \
  --valid-npz "$VALID_NPZ" \
  --labels-csv "$VALID_LABELS" \
  --per-class-json "$PERCLASS" \
  --folds 5 --seeds 0,1,2 --boot 2000 \
  --train-npz "$TRAIN_NPZ" --train-labels "$TRAIN_LABELS" --train-folds 5 --train-seed 0 \
  --test-npz "$TEST_NPZ" --base-csv "$BASE_CSV" --alpha 0.80 --min-gain 0.0005 \
  --emit train-select --out-dir "$OUT/emit" \
  --out-json "$OUT/agg_nested.json" 2>&1 | tee "$LOGS/agg_nested.log"
RC=${PIPESTATUS[0]}
echo "  agg_nested rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || { echo "[FAIL] agg_nested 非零退出，把上面日志整段回传"; exit 4; }

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：交付包延迟复测（第 7 条规则的风险验证）====="
echo "  为什么必须做：>150ms 直接**不认定**，100–150ms 才可复测。"
echo "  现有方案是 7 个模型的 study 级集成，从来没在 GPU 上把 7 个都量过。"
echo "  开始 $(ts)"
mapfile -t CKPTS < <("$CXR_PYTHON" - <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from scripts.collect_member_probs import find_ckpt
d = json.load(open("ops/perclass_w02.json", encoding="utf-8"))
pc = d.get("per_class_members") or d["perclass"]["per_class_members"]
seen = []
for v in pc.values():
    for m in v:
        if m not in seen:
            seen.append(m)
roots = [Path("results")]
# ⚠️ 2026-11-03 b1124j 事故：这里原来写的是 `out.append(...)`，但 `out = []` 那行
# 在上一次编辑里被我删掉了 → NameError → 0 个 ckpt → 延迟任务整段跳过。
# 改用生成器写法，结构上不可能再漏变量；另外 find_ckpt 返回的是 Path，join 必须 str()。
print("\n".join(str(p) for rid in seen for p in [find_ckpt(rid, roots)] if p is not None))
PY
)
# find_ckpt 可能往 stdout 打日志，只留真正以 best.pth 结尾的行
mapfile -t CKPTS < <(printf '%s\n' "${CKPTS[@]}" | grep -E 'best\.pth$' || true)
echo "  找到 ${#CKPTS[@]} 个 ckpt：${CKPTS[*]:-<无>}"
if [ "${#CKPTS[@]}" -ge 1 ]; then
  "$CXR_PYTHON" scripts/bench_latency.py \
    --ckpt "${CKPTS[@]}" --data-dir "$CXR_DATA" \
    --n 40 --warmup 6 --budget-ms 100 2>&1 | tee "$LOGS/latency.log"
  echo "  延迟复测 rc=${PIPESTATUS[0]} 结束 $(ts)"
else
  echo "  [SKIP] 没有解析到 ckpt"
fi

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：汇总 ====="
"$CXR_PYTHON" - "$OUT" <<'PY' | tee "$LOGS/summary.log"
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
p = out / "agg_nested.json"
if not p.exists():
    print("没有 agg_nested.json"); sys.exit(0)
d = json.loads(p.read_text(encoding="utf-8"))
print("=" * 72)
print(f"valid {d['valid_studies']} study")
print(f"  全量口径 all-mean      {d['full_all_mean']:.6f}")
print(f"  全量口径 逐类取最好(上界) {d['full_best_oracle']:.6f}")
for seed, s in d["seeds"].items():
    print("=" * 72)
    print(f"[折叠 seed={seed}]")
    print(f"  {'形式':<12}{'逐折平均':>11}{'±se':>9}{'池化 OOF':>11}")
    for r in s["forms"]:
        print(f"  {r['form']:<12}{r['fold_mean']:>11.6f}{r['se']:>9.6f}{r['pooled_oof']:>11.6f}")
    print(f"  零决策最优 {s['best_global_form']}  Δ {s['global_gain']:+.6f}")
    n = s["nested"]
    print(f"  嵌套 Δ {n['gain']['mean']:+.6f} ± {n['gain']['se']:.6f}"
          f"  正 {n['gain']['positive']}/{n['gain']['n']} 折")
    b = s["bootstrap"]
    print(f"  bootstrap {b.get('n')} 次  Δ {b.get('mean', 0):+.6f}"
          f"  [p05 {b.get('p05', 0):+.6f}, p95 {b.get('p95', 0):+.6f}]"
          f"  正比例 {b.get('positive_ratio', 0):.3f}")
    print(f"  多数票形式 {[n['picks_by_majority'][str(c)] for c in range(1, 11)]}")
t = d.get("train_select")
if t:
    print("=" * 72)
    print("[train 选形式 → valid 评]")
    print(f"  train {t['train_studies']} study")
    for f, v in t["train_form_mean"].items():
        print(f"  {f:<12}{v:>11.6f}")
    print(f"  选出的逐类形式 {[t['picks'][str(c)] for c in range(1, 11)]}")
    print(f"  valid all-mean {t['valid_all_mean']:.6f}  "
          f"选出来 {t['valid_selected']:.6f}  Δ {t['valid_gain']:+.6f}")
    print(f"  零决策 {t['best_global_form']} {t['valid_global']:.6f}"
          f"  Δ {t['valid_global_gain']:+.6f}")
for c in d.get("candidates") or []:
    print("=" * 72)
    print(f"[候选件] {c['csv']}  {c['bytes']:,} B  α={c['alpha']}")
    print(f"  与底座 max|Δ|={c['max_abs_vs_base']:.3e} mean|Δ|={c['mean_abs_vs_base']:.3e}")
PY

{ echo "# batch_20261124_j —— 聚合形式嵌套结算 + 延迟复测"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  体位 / α / 注意力 / seed / 逐类成员 / c8 六条轴已全部关闭。"
  echo "  attn_agg 的聚合形式 +0.004094 是池化伪影 + 选择偏差，本批按嵌套协议重算。"
  echo ""
  cat "$LOGS/summary.log" 2>/dev/null
  echo ""
  echo "## 延迟"
  tail -40 "$LOGS/latency.log" 2>/dev/null || echo "(未跑)"
} > "$OUT/REPORT_batch20261124j.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/agg_nested.log   ← 最重要：嵌套 Δ / bootstrap / train选→valid评"
echo "  $LOGS/summary.log"
echo "  $LOGS/latency.log      ← 延迟实测（第 7 条规则）"
echo "  $OUT/emit/（若出了候选件，附 sha256sum）"
echo "  失败才贴报错最后 30 行"
echo "===== b1124j DONE $(date '+%F %T') ====="
