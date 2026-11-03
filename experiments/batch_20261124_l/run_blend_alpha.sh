#!/bin/bash
# batch_20261124_l —— 补跑 b1124k 崩掉的那一段 + 延迟复测
#
# ⏱ sbatch 时限 1:30:00（≥1h）。实测估计 30–45 分钟：
#    任务 1 里逐折扫描是老活（b1124k 里约 7 分钟），全局 bootstrap 与 w×α 是新加的，
#    任务 2 延迟复测要吃 GPU 前向。
#
# ============================ 为什么有这一批 ============================
#
# b1124k 在**最关键的一步崩了，是我的 bug**：全局 bootstrap 里写了 `args.seed`，
# 但我只定义了 `--seeds`（折叠种子），没定义 `--seed`：
#     AttributeError: 'Namespace' object has no attribute 'seed'
# 崩点在打印完 w 网格之后、bootstrap / 出件 / 延迟之前 —— 所以那批只拿到半张表。
# 已修，并且加了两条测试专门打这条路径（CLI 真跑 --global-w-grid + --global-boot）
# 和选 w 的规则。b1124k 的 w 表是有效的，先把它读清楚：
#
#   w      seed0      seed1      seed2      均值      最小
#   0.50 +0.001000 +0.001343 -0.000234 +0.000703 -0.000234   ← 唯一有负 seed 的
#   0.55 +0.001141 +0.001519 +0.000197 +0.000952 +0.000197
#   0.60 +0.001350 +0.001602 +0.000208 +0.001053 +0.000208
#   0.65 +0.001124 +0.001635 +0.000371 +0.001043 +0.000371   ← 最差 seed 最高
#   0.70 +0.001027 +0.001461 +0.000229 +0.000906 +0.000229
#   0.75 +0.001157 +0.001251 +0.000324 +0.000911 +0.000324
#   0.80 +0.001079 +0.001252 +0.000226 +0.000852 +0.000226
#   0.85 +0.000910 +0.000836 +0.000229 +0.000658 +0.000229
#   0.90 +0.000741 +0.000673 +0.000138 +0.000517 +0.000138
#   0.95 +0.000196 +0.000239 +0.000166 +0.000200 +0.000166
#
# 这是目前唯一一个**跨 10 档 w、跨 3 个折叠划分方向一致**的正信号：
# 9 档 w（0.55–0.95）在三个 seed 上全为正，高台 +0.0009 ~ +0.00105。
# 量级和 subject 平滑（+0.00082 → 线上 +0.16）几乎一样，而它是**零决策**（一个 w）。
# 相对地，逐类选形式在同一批数据上三个 seed 是 +0.002526 / +0.000213 / −0.001628
# —— 那是噪声，这个不是。
#
# 这一批要补三件事：
#   1) 选 w 的规则：b1124k 按「平均最高」选了 0.60，但这是平顶，平均最高≈挑噪声。
#      改成**先要求三个 seed 全正，再按最差 seed 选**（本表会选 0.65）。
#      两个 w 都打出来，差多少一眼可见。
#   2) 全局 bootstrap 3000 次，给「blend_w − mean」的 CI（上次崩在这）。
#   3) **w×α 二维检查**：blend 把分数往 max 拉，分布右偏、方差变小，而 subject 平滑
#      是往组均值拉 —— 两者作用在同一列上，α 的最优点完全可能不是 0.80。
#      扫 1.0/0.95/0.9/0.85/0.8/0.75/0.7，出件用的 α **跟着扫描结果走**。
#
#   4) 延迟复测（第 7 条：>150ms 不认定 / 100–150ms 可复测）。b1124j 因 ckpt 脚本
#      漏 `out = []` 跳过、b1124k 因上面那个 AttributeError 没走到 —— 连着两次没跑成。
#
# 跑法（必须 sbatch；时限 ≥1h）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=1:30:00 \
#     --wrap="bash experiments/batch_20261124_l/run_blend_alpha.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_l
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/emit"

PROBS=results/batch_20261124_h/_probs
IPROBS=results/batch_20261124_i/_probs
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
TRAIN_LABELS=$CXR_DATA/cxr_first/train.csv
PERCLASS=ops/perclass_w02.json
BASE_CSV="11.03作业/提交_20261103/submission.csv"
BASE_SHA_LF=587e62b7917f892496494d9b9df6c1ed35f7b1bd01878f77dba08ba50b94476a

ts () { date '+%H:%M:%S'; }

echo "===== b1124l BLEND w x ALPHA + LATENCY ====="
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
# b1124k 就是死在缺 --seed 上，这条门卫直接钉住它
need_flag ops/agg_nested.py 'add_argument("--seed"'    '--seed（b1124k 的崩点）'
need_flag ops/agg_nested.py 'global_alpha_grid'        'w×α 二维检查'
need_flag ops/agg_nested.py 'w_best_by_mean'           '选 w 两种口径对照'
need_flag ops/agg_nested.py '_emit_alpha'              '出件的 α 跟随扫描'
need_flag ops/agg_nested.py 'def blend_columns'        '任意 w 的 blend'

B_SHA=$("$CXR_PYTHON" - "$BASE_CSV" <<'PY'
import hashlib, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
print(hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest())
PY
)
[ "$B_SHA" = "$BASE_SHA_LF" ] || { echo "[FAIL] 底座 sha 不符：$B_SHA"; exit 4; }
echo "  [OK] 底座 sha(LF)=${B_SHA:0:16}…（线上 77.88）"

for f in "$PROBS/valid7_img.npz" "$PROBS/test7_img.npz" "$IPROBS/train7_img.npz"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
  echo "  [OK] $f ($(du -h "$f" | cut -f1))"
done
echo "[OK] 依赖全在"

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：w 网格（按最差 seed 选）+ 全局 bootstrap + w×α + 出候选件 ====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/agg_nested.py \
  --valid-npz "$PROBS/valid7_img.npz" \
  --labels-csv "$VALID_LABELS" \
  --per-class-json "$PERCLASS" \
  --folds 5 --seeds 0,1,2 --seed 20261103 --boot 300 \
  --global-w-grid "0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95" \
  --global-boot 3000 \
  --global-alpha-grid "1.0,0.95,0.90,0.85,0.80,0.75,0.70" \
  --train-npz "$IPROBS/train7_img.npz" --train-labels "$TRAIN_LABELS" \
  --train-folds 5 --train-seed 0 \
  --test-npz "$PROBS/test7_img.npz" --base-csv "$BASE_CSV" \
  --alpha 0.80 --min-gain 0.0005 \
  --emit global-form --out-dir "$OUT/emit" \
  --out-json "$OUT/blend_alpha.json" 2>&1 | tee "$LOGS/blend_alpha.log"
RC=${PIPESTATUS[0]}
echo "  blend_alpha rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || { echo "[FAIL] blend_alpha 非零退出，把上面日志整段回传"; exit 4; }

if ls "$OUT"/emit/*.csv >/dev/null 2>&1; then
  sha256sum "$OUT"/emit/*.csv | tee "$LOGS/emit_sha.txt"
else
  echo "  [INFO] 没出候选件（看日志里 w 的判据）"
fi

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：延迟复测（第 7 条；这是第三次尝试）====="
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
print("\n".join(str(p) for rid in seen for p in [find_ckpt(rid, roots)] if p is not None))
PY
)
mapfile -t CKPTS < <(printf '%s\n' "${CKPTS[@]}" | grep -E 'best\.pth$' || true)
echo "  找到 ${#CKPTS[@]} 个 ckpt"
if [ "${#CKPTS[@]}" -ge 1 ]; then
  printf '    %s\n' "${CKPTS[@]}"
  "$CXR_PYTHON" scripts/bench_latency.py \
    --ckpt "${CKPTS[@]}" --data-dir "$CXR_DATA" \
    --n 40 --warmup 6 --budget-ms 100 2>&1 | tee "$LOGS/latency.log"
  echo "  延迟复测 rc=${PIPESTATUS[0]} 结束 $(ts)"
else
  echo "  [FAIL] 解析不到 ckpt —— 把上面整段发我"
fi

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：汇总 ====="
"$CXR_PYTHON" - "$OUT" <<'PY' | tee "$LOGS/summary.log"
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
d = json.loads((out / "blend_alpha.json").read_text(encoding="utf-8"))
print("=" * 72)
print(f"valid {d['valid_studies']} study   全量 all-mean {d['full_all_mean']:.6f}")
g = d.get("global_form") or {}
seeds = sorted(g.get("per_seed", {}), key=int)
print("")
print("[全局 blend_w] 相对 all-mean 的逐折平均 Δ")
print(f"  {'w':>6}" + "".join(f"{'seed' + s:>12}" for s in seeds) + f"{'均值':>12}{'最小':>12}")
for w in g.get("w_grid", []):
    ds = [g["per_seed"][s]["w"][f"{w:.2f}"]["delta"] for s in seeds]
    print(f"  {w:>6.2f}" + "".join(f"{x:>+12.6f}" for x in ds)
          + f"{sum(ds)/len(ds):>+12.6f}{min(ds):>+12.6f}")
print(f"  三个 seed 全为正的 w：{g.get('all_positive_w')}")
print(f"  → 采用 w={g.get('w_best')}（按最差 seed）"
      f"   对照 按平均选 {g.get('w_best_by_mean')}")
b = g.get("bootstrap")
if b:
    print(f"  全局 bootstrap {b['n']} 次：Δ {b['mean']:+.6f}"
          f"  [p05 {b['p05']:+.6f}, p95 {b['p95']:+.6f}]  正比例 {b['positive_ratio']:.3f}")
a = g.get("alpha_after_blend")
if a:
    print("")
    print(f"[w={g.get('w_best')} 之后再扫 α] Δ 相对 α={a['ref_alpha']}")
    print(f"  {'α':>6}" + "".join(f"{'seed' + s:>12}" for s in seeds) + f"{'均值':>12}{'最小':>12}")
    ref = a["rows"][f"{a['ref_alpha']:.2f}"]
    for al in a["grid"]:
        r = a["rows"][f"{al:.2f}"]
        dd = [r["per_seed"][i] - ref["per_seed"][i] for i in range(len(seeds))]
        print(f"  {al:>6.2f}" + "".join(f"{x:>+12.6f}" for x in dd)
              + f"{r['mean'] - ref['mean']:>+12.6f}{r['min'] - ref['min']:>+12.6f}")
    print(f"  → 按最差 seed 选 α={a['alpha_best']}")
t = d.get("train_select")
if t:
    print("")
    print(f"[train 选形式 → valid 评] all-mean {t['valid_all_mean']:.6f}"
          f"  逐类选 {t['valid_selected']:.6f} Δ {t['valid_gain']:+.6f}"
          f"   零决策 {t['best_global_form']} Δ {t['valid_global_gain']:+.6f}")
for c in d.get("candidates") or []:
    print("")
    print(f"[候选件] {c['csv']}  {c['bytes']:,} B  α={c['alpha']}")
    print(f"  与底座 max|Δ|={c['max_abs_vs_base']:.3e} mean|Δ|={c['mean_abs_vs_base']:.3e}"
          f"（重造自带偏差：采集 fp32 / 线上 int8 的 w02）")
PY

{ echo "# batch_20261124_l —— blend w×α + 延迟复测"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  b1124k：逐类选形式判死；w 网格 9 档在 3 个 seed 上全为正（+0.0002~+0.0011）；"
  echo "  但补跑时我漏了 --seed 参数，全局 bootstrap/出件/延迟整段没跑到。本批补齐。"
  echo ""
  cat "$LOGS/summary.log" 2>/dev/null
  echo ""
  echo "## 延迟"
  tail -40 "$LOGS/latency.log" 2>/dev/null || echo "(未跑)"
} > "$OUT/REPORT_batch20261124l.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/blend_alpha.log  ← 最重要：w 表 + bootstrap CI + w×α + 采用了哪个 (w, α)"
echo "  $LOGS/summary.log"
echo "  $LOGS/latency.log      ← 延迟实测（第 7 条）"
echo "  $LOGS/emit_sha.txt     ← 有件才贴"
echo "  失败才贴报错最后 30 行"
echo "===== b1124l DONE $(date '+%F %T') ====="
