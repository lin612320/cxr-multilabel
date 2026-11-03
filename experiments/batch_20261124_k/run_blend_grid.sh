#!/bin/bash
# batch_20261124_k —— ① 全局 blend_w 的 w 网格（零决策）+ 出候选件 ② 延迟复测（修好后重跑）
#
# ⏱ sbatch 时限 1:30:00（≥1h）。实测估计 35–50 分钟：
#    - 任务 1 的 w 网格 + 折内 bootstrap 是纯 numpy（valid 859 study），十几分钟
#    - 任务 2 延迟复测要真跑前向，是这一批唯一吃 GPU 的部分
#    **不为了凑时长加无用的活**；如果它 40 分钟就跑完，那是因为算得本来就这么快。
#
# ============================ 为什么有这一批 ============================
#
# b1124j 的结果（三个折叠 seed）：
#
#   【逐类选形式】seed0 Δ+0.002526 / seed1 +0.000213 / seed2 **−0.001628**
#                按预先写好的判据（三个 seed 都要为正）→ **判死**。
#                attn_agg 那个 +0.004094 确认是「池化伪影 + 10 次选择偏差」。
#
#   【零决策全局 blend0.75】**三个 seed 方向一致为正**：
#                +0.001157 / +0.001251 / +0.000324，平均 ≈ +0.0009
#                量级和 subject 平滑（+0.00082 → 线上 +0.16）几乎一样大。
#                train 侧也把 blend0.75 排第一（0.919300 vs mean 0.919170）。
#                这是**一个决策**，不是十个，过拟合空间小得多。
#
#   所以这一批把 blend 这一条按「能部署」的标准做干净：
#     - w 不再只试 0.25/0.50/0.75 三档，扫 0.50→0.95 共 10 档，看**哪个 w 在三个
#       seed 上都为正**（不是取平均最高的那个，先看一致性再看大小）；
#     - 对选出的 w 做折内 patient bootstrap，给「blend_w − mean」的 CI；
#     - 出候选件（α=0.80 叠在上面），并报告它与线上 77.88 的逐格偏差
#       —— 从 npz 重造天然带偏差（采集 fp32 / 线上 int8 的 w02）。
#
#   风险要说清：这是**改聚合**，不是转导轴。历史上「改聚合」线上基本是抽签
#   （+0.12 / −0.03 / −0.05）。所以这份件的期望值我给得很保守：**0 ~ +0.1**。
#   它占的是今天第二个提交位，不是保底位。
#
#   b1124j 还留了一个事故：任务 2 的 ckpt 解析脚本漏了 `out = []` → NameError →
#   延迟任务整段跳过。已改成生成器写法（并加了单元测试真跑那段脚本），这批重跑。
#
# 跑法（必须 sbatch；时限 ≥1h）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=1:30:00 \
#     --wrap="bash experiments/batch_20261124_k/run_blend_grid.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_k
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

echo "===== b1124k BLEND GRID + LATENCY ====="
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
need_flag ops/agg_nested.py 'def blend_columns'    '全局 blend 任意 w'
need_flag ops/agg_nested.py 'global_w_grid'        'w 网格参数'
need_flag ops/agg_nested.py 'all_positive_w'       '三个 seed 全为正的 w 才采用'
need_flag ops/agg_nested.py 'def emit_from_columns' '按列出件'
# ckpt 解析那段必须已经是生成器写法（b1124j 的 NameError 就是这里）
need_flag experiments/batch_20261124_j/run_agg_nested.sh 'str(p) for rid in seen' \
          'ckpt 解析（Path→str）'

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
echo "===== 任务 1：全局 blend_w 网格（10 档 w × 3 个折叠 seed）+ 出候选件 ====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/agg_nested.py \
  --valid-npz "$PROBS/valid7_img.npz" \
  --labels-csv "$VALID_LABELS" \
  --per-class-json "$PERCLASS" \
  --folds 5 --seeds 0,1,2 --boot 800 \
  --global-w-grid "0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95" \
  --global-boot 2000 \
  --train-npz "$IPROBS/train7_img.npz" --train-labels "$TRAIN_LABELS" \
  --train-folds 5 --train-seed 0 \
  --test-npz "$PROBS/test7_img.npz" --base-csv "$BASE_CSV" \
  --alpha 0.80 --min-gain 0.0005 \
  --emit global-form --out-dir "$OUT/emit" \
  --out-json "$OUT/blend_grid.json" 2>&1 | tee "$LOGS/blend_grid.log"
RC=${PIPESTATUS[0]}
echo "  blend_grid rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || { echo "[FAIL] blend_grid 非零退出，把上面日志整段回传"; exit 4; }

if ls "$OUT"/emit/*.csv >/dev/null 2>&1; then
  sha256sum "$OUT"/emit/*.csv | tee "$LOGS/emit_sha.txt"
else
  echo "  [INFO] 没出候选件（w 没有在三个 seed 上都为正，或增益低于门槛）"
fi

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：延迟复测（第 7 条：>150ms 不认定 / 100–150ms 可复测）====="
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
# find_ckpt 返回 Path，join 必须 str()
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
  echo "  [FAIL] 还是解析不到 ckpt —— 把上面整段发我，不要自己找路径顶"
fi

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：汇总 ====="
"$CXR_PYTHON" - "$OUT" <<'PY' | tee "$LOGS/summary.log"
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
d = json.loads((out / "blend_grid.json").read_text(encoding="utf-8"))
print("=" * 72)
print(f"valid {d['valid_studies']} study")
g = d.get("global_form")
if g:
    print(f"w 网格 {g['w_grid']}")
    seeds = sorted(g["per_seed"], key=int)
    print(f"  {'w':>6}" + "".join(f"{'seed' + s:>12}" for s in seeds)
          + f"{'均值':>12}{'最小':>12}")
    for w in g["w_grid"]:
        ds = [g["per_seed"][s]["w"][f"{w:.2f}"]["delta"] for s in seeds]
        print(f"  {w:>6.2f}" + "".join(f"{x:>+12.6f}" for x in ds)
              + f"{sum(ds)/len(ds):>+12.6f}{min(ds):>+12.6f}")
    print(f"  三个 seed 全为正的 w：{g['all_positive_w'] or '无'}")
    print(f"  → 采用 w={g['w_best']:.2f}")
    b = g.get("bootstrap")
    if b:
        print(f"  折内 bootstrap {b['n']} 次：Δ {b['mean']:+.6f}"
              f"  [p05 {b['p05']:+.6f}, p95 {b['p95']:+.6f}]"
              f"  正比例 {b['positive_ratio']:.3f}")
t = d.get("train_select")
if t:
    print("=" * 72)
    print(f"[train 选形式 → valid 评] valid all-mean {t['valid_all_mean']:.6f}"
          f"  选出来 {t['valid_selected']:.6f}  Δ {t['valid_gain']:+.6f}")
    print(f"  零决策 {t['best_global_form']} {t['valid_global']:.6f}"
          f"  Δ {t['valid_global_gain']:+.6f}")
for c in d.get("candidates") or []:
    print("=" * 72)
    print(f"[候选件] {c['csv']}  {c['bytes']:,} B  α={c['alpha']}")
    print(f"  与底座 max|Δ|={c['max_abs_vs_base']:.3e} mean|Δ|={c['mean_abs_vs_base']:.3e}")
PY

{ echo "# batch_20261124_k —— 全局 blend_w 网格 + 延迟复测"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  逐类选聚合形式判死（seed2 −0.0016）；零决策全局 blend0.75 三个 seed 一致为正。"
  echo "  b1124j 的延迟任务因 ckpt 脚本 NameError 跳过，本批重跑。"
  echo ""
  cat "$LOGS/summary.log" 2>/dev/null
  echo ""
  echo "## 延迟"
  tail -40 "$LOGS/latency.log" 2>/dev/null || echo "(未跑)"
} > "$OUT/REPORT_batch20261124k.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/blend_grid.log   ← 最重要：w 网格三个 seed 的 Δ + bootstrap + 采用了哪个 w"
echo "  $LOGS/summary.log"
echo "  $LOGS/latency.log      ← 延迟实测（第 7 条）"
echo "  $LOGS/emit_sha.txt     ← 若出了候选件"
echo "  失败才贴报错最后 30 行"
echo "===== b1124k DONE $(date '+%F %T') ====="
