#!/bin/bash
# batch_20261124_m —— 转导轴新变体：符号自适应 α + 概率空间 kNN 平滑
#
# ⏱ sbatch 时限 1:30:00（≥1h）。实测估计 5–15 分钟：
#    三种方法都是 859 个 study 上的 numpy/AUC 计算，不训练、不采图。
#    **不为了凑时长加无用的活**；算得快是因为它本来就便宜。
#
# ============================ 为什么只做这一条 ============================
#
# 2026-11-04 拿到第二个线上数据点，把「哪类改动能兑现」钉死了：
#
#     subject 平滑 α=0.80    本地 +0.000822  →  线上 +0.16  = **1.95×**
#     blend0.65 + α=0.85     本地 +0.00114   →  线上 +0.02  = **0.18×**
#                                            （77.88 → 77.90，记录号 31323）
#
# 聚合/模型轴的兑现只有转导轴的 **1/11**。所以以后只在转导轴上找东西。
# 这一批是两个**新**的转导变体，都零训练、只看 test 自己的分数分布：
#
#   (1) **符号自适应 α**（零参数）
#       同患者同类一组里，看组内 p>0.5 的比例 f：
#           split = 2·min(f, 1−f)          （全在同一边 0，一半一半 1）
#           a = 1 − (1−α0)·(1−split)       → split=0 满 α0；split=1 完全不动
#       道理：全在同一边 ⇒ 组内差异更像噪声 ⇒ 该平滑；
#             跨 0.5 分裂 ⇒ 更像真实的异质性 ⇒ 不该把差异抹平。
#       固定 α 是它的特例（split 恒 0）。
#
#   (2) **概率空间 kNN 平滑**（k、α 两个参数）
#       把每个 study 的 10 维概率当特征，在 test 内部找 k 个最近邻（**排除同患者**），
#       p' = α·p + (1−α)·近邻均值。
#       「同患者组均值」= 硬分组 + k=组大小 + 只取同患者，是它一个特例；
#       kNN 能把相似的其他患者也拉进来，等于给 test 造更大的邻居池。
#       这是转导平滑的标准做法，我们一直没试。
#
# 出件方式（关键，绕开已知偏差）
# ==============================
# test 侧**完全不碰 npz**：直接在底座 CSV（线上 77.90 那一件）的概率列上做变换。
# 这样出件是可控的 —— 不会再引入「从 npz 重造 vs 线上件」的偏差
# （采集 fp32 / 线上 int8 的 w02，mean|Δ|≈1.5e-3、max≈0.027）。
# valid 侧才用 npz 造 study 级列，只为选 (方法, 参数) 并确认增益为正。
#
# 判据：两种新方法都必须「按最差 seed 的增益 > 0」且**超过现基线（group α=0.80）**，
#       否则不出件。基线 77.90 已经包含 α=0.80，不超它就是白改。
#
# 跑法（必须 sbatch；时限 ≥1h）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=1:30:00 \
#     --wrap="bash experiments/batch_20261124_m/run_trans_smooth.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_m
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/emit"

PROBS=results/batch_20261124_h/_probs
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
PERCLASS=ops/perclass_w02.json
# 底座换成线上 77.90 那一件（= blend0.65 + α0.85，2026-11-04 10:31 记录号 31323）
BASE_CSV="11.03作业/提交_20261104/submission.csv"
BASE_SHA_LF=20fb29f4005eb385fbaa4c844fd1001f648966b1a42f85ff3006bcb4d48e023b
BASE_ROWS=14141

ts () { date '+%H:%M:%S'; }

echo "===== b1124m TRANS-SMOOTH (sign-adaptive / kNN) ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置门卫 ====="
need_flag () {
  grep -qF -- "$2" "$1" || { echo "[FAIL] $1 里找不到「$3」，是旧版，先 git pull"; exit 4; }
  echo "  [OK] $1 含「$3」"
}
for f in ops/trans_smooth.py "$PERCLASS" "$VALID_LABELS" "$BASE_CSV"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
need_flag ops/trans_smooth.py 'def sign_adaptive'  '符号自适应 α'
need_flag ops/trans_smooth.py 'def knn_smooth'     '概率空间 kNN'
need_flag ops/trans_smooth.py 'D[same] = np.inf'    'kNN 排除同患者'
need_flag ops/trans_smooth.py 'def write_like_base' '在底座列上出件（不碰 npz）'

echo "  底座 = $BASE_CSV（线上 77.90）"
B_SHA=$("$CXR_PYTHON" - "$BASE_CSV" <<'PY'
import hashlib, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
print(hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest())
PY
)
[ "$B_SHA" = "$BASE_SHA_LF" ] || {
  echo "[FAIL] 底座 sha 不符：$B_SHA != $BASE_SHA_LF（这份必须是拿到 77.90 的那一件）"; exit 4; }
B_ROWS=$(wc -l < "$BASE_CSV")
echo "  [OK] 底座 sha(LF)=${B_SHA:0:16}…  行数 $B_ROWS"
[ "$B_ROWS" -eq "$BASE_ROWS" ] || { echo "[FAIL] 底座行数 $B_ROWS != $BASE_ROWS"; exit 4; }

[ -s "$PROBS/valid7_img.npz" ] || { echo "[FAIL] 缺 $PROBS/valid7_img.npz"; exit 4; }
echo "  [OK] $PROBS/valid7_img.npz ($(du -h "$PROBS/valid7_img.npz" | cut -f1))"
echo "[OK] 依赖全在"

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：三种转导变体（group 固定 α / sign 自适应 / kNN）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/trans_smooth.py \
  --valid-npz "$PROBS/valid7_img.npz" \
  --per-class-json "$PERCLASS" \
  --labels-csv "$VALID_LABELS" \
  --base-csv "$BASE_CSV" \
  --out-dir "$OUT/emit" \
  --alpha-grid "1.0,0.95,0.90,0.85,0.80,0.75,0.70,0.60" \
  --k-grid "2,3,5,8,12,20,32,64" \
  --folds 5 --seeds 0,1,2 \
  --min-gain 0.0003 \
  --emit best \
  --out-json "$OUT/trans_smooth.json" 2>&1 | tee "$LOGS/trans_smooth.log"
RC=${PIPESTATUS[0]}
echo "  trans_smooth rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || { echo "[FAIL] 非零退出，把上面日志整段回传"; exit 4; }

if ls "$OUT"/emit/*.csv >/dev/null 2>&1; then
  sha256sum "$OUT"/emit/*.csv | tee "$LOGS/emit_sha.txt"
else
  echo "  [INFO] 没出候选件（没有方法超过 group α=0.80）"
fi

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：汇总 ====="
"$CXR_PYTHON" - "$OUT" <<'PY' | tee "$LOGS/summary.log"
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
d = json.loads((out / "trans_smooth.json").read_text(encoding="utf-8"))
print("=" * 72)
print(f"valid {d['valid_studies']} study，多 study 患者组 {d['n_groups']} 个")
print(f"不平滑基线 {d['baseline_no_smooth']:.6f}")
ref = d["results"]["group"]["ref_no_smooth"]
for name, title in (("group", "固定 α（现基线）"), ("sign", "符号自适应 α"), ("knn", "概率空间 kNN")):
    r = d["results"][name]
    print("=" * 72)
    print(f"[{title}]")
    keys = list(r["rows"].keys())
    print(f"  {'配置':>12}{'seed0':>10}{'seed1':>10}{'seed2':>10}{'均值':>10}{'最差':>10}")
    for k in keys:
        v = r["rows"][k]
        print(f"  {k:>12}" + "".join(f"{x:>10.6f}" for x in v["per_seed"])
              + f"{v['mean']:>10.6f}{v['min']:>10.6f}")
    sel = r.get("best_alpha") if name != "knn" else (r.get("best_k"), r.get("best_alpha"))
    print(f"  → 选中 {sel}  增益 mean {r['gain_mean']:+.6f}  最差 {r['gain_min']:+.6f}"
          f"（相对不平滑 {ref:.6f}）")
print("=" * 72)
print(f"最终采用：{d['picked']}")
for c in d.get("candidates") or []:
    print(f"[候选件] {c['csv']}")
    print(f"  {c['bytes']:,} B  sha={c['sha256'][:16]}")
    print(f"  与底座 max|Δ|={c['max_abs_vs_base']:.3e} mean|Δ|={c['mean_abs_vs_base']:.3e}"
          f"  平均 Spearman={c['mean_spearman']}")
    print(f"  增益 mean {c['gain_mean']:+.6f} 最差 {c['gain_min']:+.6f}")
PY

{ echo "# batch_20261124_m —— 转导轴新变体（sign 自适应 / kNN）"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  77.88 → 77.90（blend0.65+α0.85，本地 +0.00114 → 线上 +0.02 = 0.18×）。"
  echo "  转导轴兑现 1.95×、聚合轴 0.18×，差 11 倍 ⇒ 只在转导轴上找新东西。"
  echo ""
  cat "$LOGS/summary.log" 2>/dev/null
} > "$OUT/REPORT_batch20261124m.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/trans_smooth.log  ← 最重要：三张表 + 选中什么"
echo "  $LOGS/summary.log"
echo "  $LOGS/emit_sha.txt      ← 有件才贴"
echo "  失败才贴报错最后 30 行"
echo "===== b1124m DONE $(date '+%F %T') ====="
