#!/bin/bash
# batch_20261124_m —— ① 标签耦合后处理（新轴，来自顶会论文）② 384 多尺度 ③ 转导细扫
#
# ⏱ **这一批的实际计算量按 ≥1 小时排**（不是只把 sbatch 时限写大）：
#    任务 1 若 v1_384 缓存不存在要先建全量缓存（33,984 张图解码+缩放+落盘）20–40 分
#    任务 2 采 384 的 valid+test 图级概率（7 成员 × 3,640 图，384 比 320 慢）15–25 分
#    任务 3/4 转导细扫 + 标签耦合  15–20 分
#    合计估计 **50–85 分钟**，sbatch 时限 1:40:00。
#
# ============================ 三个来源 ============================
#
# 【1】标签耦合（**新轴，本批最重要**）
#     arXiv 2511.07801《Learning Sparse Label Couplings for Multilabel Chest X-Ray
#     Diagnosis》：z' = z + α·σ(z)·A，A∈R^{L×L}、diag(A)=0、α=0.3、L1。
#     某些征象天然共现（心影增大↔肺水肿、实变↔肺炎），标准多标签把它们当条件独立。
#     论文报它稳定提 macro AUC、代价近零。
#
#     我们做**零泄漏版**：A 只用 **train 的 18,513 个 study 标签**估（共现提升度
#     log(P(i,j)/(P(i)P(j)))），评估在 valid 上 —— 彻底避免 1124_e 那种 in-sample 污染。
#     出件仍然只在**底座 CSV（线上 77.90）**的概率列上做，不碰 npz，无重造偏差。
#
# 【2】384 多尺度：@320 训的权重喂 384 缓存再推一遍，与 320 概率平均。
#     基础设施早就有（--input-size），但从没在 GPU 上把 7 个成员都跑过。
#     注意：这是**模型侧**轴，按实测兑现 0.18×，本地得做出 +0.005 才值线上 +0.09。
#
# 【3】转导细扫：符号自适应 α / 概率空间 kNN（硬性排除同患者）。
#     转导轴兑现 1.95×，是本项目唯一被证明能兑现的方向。
#
# 线上两个数据点（定死兑现倍数）：
#     subject 平滑 α=0.80   本地 +0.000822 → 线上 +0.16 = 1.95×
#     blend0.65 + α=0.85    本地 +0.00114  → 线上 +0.02 = 0.18×（77.88→77.90）
#
# 跑法（必须 sbatch；时限 ≥1h）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=1:40:00 \
#     --wrap="bash experiments/batch_20261124_m/run_trans_smooth.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export CXR_CACHE=$HOME/projects/cxr-cache
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_m
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/emit" "$OUT/_probs"

PROBS=results/batch_20261124_h/_probs
TRAIN_LABELS=$CXR_DATA/cxr_first/train.csv
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
PERCLASS=ops/perclass_w02.json
BASE_CSV="11.03作业/提交_20261104/submission.csv"       # 线上 77.90
BASE_SHA_LF=20fb29f4005eb385fbaa4c844fd1001f648966b1a42f85ff3006bcb4d48e023b

ts () { date '+%H:%M:%S'; }

echo "===== b1124m LABEL-COUPLING + 384 + TRANS ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置门卫 ====="
need_flag () {
  grep -qF -- "$2" "$1" || { echo "[FAIL] $1 里找不到「$3」，是旧版，先 git pull"; exit 4; }
  echo "  [OK] $1 含「$3」"
}
for f in ops/label_graph.py ops/trans_smooth.py "$PERCLASS" "$VALID_LABELS" \
         "$TRAIN_LABELS" "$BASE_CSV"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
need_flag ops/label_graph.py 'def coupling_from_labels' '共现提升度估 A'
need_flag ops/label_graph.py 'np.fill_diagonal(A, 0.0)'  '对角为 0'
need_flag ops/label_graph.py 'def refine'                'refine(A)'
need_flag ops/trans_smooth.py 'def sign_adaptive'        '符号自适应 α'
need_flag ops/trans_smooth.py 'def knn_smooth'           'kNN（排除同患者）'

B_SHA=$("$CXR_PYTHON" - "$BASE_CSV" <<'PY'
import hashlib, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
print(hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest())
PY
)
[ "$B_SHA" = "$BASE_SHA_LF" ] || { echo "[FAIL] 底座 sha 不符：$B_SHA"; exit 4; }
echo "  [OK] 底座 sha(LF)=${B_SHA:0:16}…（线上 77.90）"
[ -s "$PROBS/valid7_img.npz" ] || { echo "[FAIL] 缺 320 的 valid npz"; exit 4; }
echo "  [OK] $PROBS/valid7_img.npz"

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
echo "===== 任务 1：384 缓存（不存在则建全量；这是本批的时长主体之一）====="
echo "  开始 $(ts)"
if [ -d "$CXR_CACHE/v1_384" ] && [ -n "$(ls -A "$CXR_CACHE/v1_384" 2>/dev/null)" ]; then
  echo "  [OK] 已有 $CXR_CACHE/v1_384（$(du -sh "$CXR_CACHE/v1_384" | cut -f1)）"
  HAVE384=1
else
  echo "  没有 v1_384，开始建（33,984 张图，20–40 分钟）"
  "$CXR_PYTHON" scripts/make_cache.py \
    --data "$CXR_DATA" --out "$CXR_CACHE/v1_384" --size 384 2>&1 | tee "$LOGS/make_cache_384.log"
  RC=${PIPESTATUS[0]}
  echo "  make_cache rc=$RC 结束 $(ts)"
  if [ "$RC" -eq 0 ] && [ -d "$CXR_CACHE/v1_384" ]; then HAVE384=1; else HAVE384=0; fi
fi
echo "  HAVE384=$HAVE384"

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：采 384 的 valid / test 图级概率（7 成员）====="
if [ "$HAVE384" = "1" ]; then
  echo "  开始 $(ts)"
  for SPLIT in valid test; do
    "$CXR_PYTHON" scripts/collect_member_probs.py \
      --run-ids "${IDS7[@]}" --split "$SPLIT" \
      --data-dir "$CXR_DATA" --cache-root "$CXR_CACHE" \
      --batch-size 64 --workers 4 --save-image-level --input-size 384 \
      --out "$OUT/_probs/${SPLIT}7_img384.npz" 2>&1 | tee "$LOGS/collect384_$SPLIT.log"
    echo "  $SPLIT@384 rc=${PIPESTATUS[0]} $(ts)"
  done
else
  echo "  [SKIP] 没有 384 缓存，跳过（多尺度这条本批不做）"
fi

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：标签耦合（A 只用 train 标签估，评估在 valid）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/label_graph.py \
  --train-labels "$TRAIN_LABELS" \
  --valid-labels "$VALID_LABELS" \
  --valid-npz "$PROBS/valid7_img.npz" \
  --per-class-json "$PERCLASS" \
  --base-csv "$BASE_CSV" \
  --out-dir "$OUT/emit" \
  --alpha-grid "0.0,0.1,0.2,0.3,0.4,0.6,0.8,1.0" \
  --folds 5 --seeds 0,1,2 --fit-steps 0 \
  --min-gain 0.0003 --emit best \
  --out-json "$OUT/label_graph.json" 2>&1 | tee "$LOGS/label_graph.log"
RC=${PIPESTATUS[0]}
echo "  label_graph rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || echo "  ⚠️ label_graph 非零退出（rc=$RC），下面的转导细扫不受影响"

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：转导细扫（符号自适应 α / kNN，320 与 384 各一遍）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/trans_smooth.py \
  --valid-npz "$PROBS/valid7_img.npz" \
  --per-class-json "$PERCLASS" --labels-csv "$VALID_LABELS" \
  --base-csv "$BASE_CSV" --out-dir "$OUT/emit" \
  --alpha-grid "1.0,0.95,0.90,0.85,0.80,0.75,0.70,0.60" \
  --k-grid "2,3,5,8,12,20,32,64" \
  --folds 5 --seeds 0,1,2 --min-gain 0.0003 --emit none \
  --out-json "$OUT/trans_320.json" 2>&1 | tee "$LOGS/trans_320.log"
echo "  trans(320) rc=${PIPESTATUS[0]} 结束 $(ts)"

if [ -s "$OUT/_probs/valid7_img384.npz" ]; then
  "$CXR_PYTHON" ops/trans_smooth.py \
    --valid-npz "$OUT/_probs/valid7_img384.npz" \
    --per-class-json "$PERCLASS" --labels-csv "$VALID_LABELS" \
    --base-csv "$BASE_CSV" --out-dir "$OUT/emit" \
    --alpha-grid "1.0,0.95,0.90,0.85,0.80,0.75,0.70,0.60" \
    --k-grid "2,3,5,8,12,20,32,64" \
    --folds 5 --seeds 0,1,2 --min-gain 0.0003 --emit none \
    --out-json "$OUT/trans_384.json" 2>&1 | tee "$LOGS/trans_384.log"
  echo "  trans(384) rc=${PIPESTATUS[0]} 结束 $(ts)"
else
  echo "  [SKIP] 没有 384 npz"
fi

if ls "$OUT"/emit/*.csv >/dev/null 2>&1; then
  sha256sum "$OUT"/emit/*.csv | tee "$LOGS/emit_sha.txt"
else
  echo "  [INFO] 没出候选件"
fi

# ================================================================ 任务 5
echo ""
echo "===== 任务 5：汇总 ====="
"$CXR_PYTHON" - "$OUT" <<'PY' | tee "$LOGS/summary.log"
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])

def show(fn, title, keys=("picked",)):
    p = out / fn
    if not p.exists():
        print(f"[{title}] 没有报告"); return
    d = json.loads(p.read_text(encoding="utf-8"))
    print("=" * 72)
    print(f"[{title}]")
    return d

lg = show("label_graph.json", "标签耦合")
if lg:
    print(f"  train {lg['train_studies']} study 估 A；valid {lg['valid_studies']} study 评估")
    print(f"  强耦合（|A|>0.15 的前 10 条）：")
    for ci, cj, v in lg.get("strong_couplings", [])[:10]:
        print(f"    c{ci} ← c{cj}  {v:+.3f}")
    print(f"  {'配置':>12}{'seed0':>10}{'seed1':>10}{'seed2':>10}{'均值':>10}{'最差':>10}")
    for k, v in lg["results"].items():
        print(f"  {k:>12}" + "".join(f"{x:>10.6f}" for x in v["per_seed"])
              + f"{v['mean']:>10.6f}{v['min']:>10.6f}")
    print(f"  基线（α=0）均值 {lg['baseline_mean']:.6f}")
    print(f"  → 采用 {lg['picked']}")
    for c in lg.get("candidates") or []:
        print(f"  [候选件] {c['csv']}")
        print(f"    {c['bytes']:,} B sha={c['sha256'][:16]} "
              f"max|Δ|={c['max_abs_vs_base']:.3e} mean|Δ|={c['mean_abs_vs_base']:.3e} "
              f"平均 Spearman={c['mean_spearman']}")
        print(f"    增益 均值 {c['gain_mean']:+.6f} 最差 {c['gain_min']:+.6f}")

for fn, title in (("trans_320.json", "转导细扫 @320"), ("trans_384.json", "转导细扫 @384")):
    d = show(fn, title)
    if not d:
        continue
    print(f"  不平滑基线 {d['baseline_no_smooth']:.6f}；多 study 患者组 {d['n_groups']}")
    for name in ("group", "sign", "knn"):
        r = d["results"][name]
        sel = r.get("best_alpha") if name != "knn" else (r.get("best_k"), r.get("best_alpha"))
        print(f"  {name:<6} 选中 {sel}  增益均值 {r['gain_mean']:+.6f} 最差 {r['gain_min']:+.6f}")
    print(f"  → 采用 {d['picked']}")
PY

{ echo "# batch_20261124_m —— 标签耦合 + 384 多尺度 + 转导细扫"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  77.88 → 77.90（blend0.65+α0.85，本地 +0.00114 → 线上 +0.02 = 0.18×）。"
  echo "  转导 1.95× vs 聚合 0.18×。本批引入论文里的标签耦合后处理（零泄漏版）。"
  echo ""
  cat "$LOGS/summary.log" 2>/dev/null
} > "$OUT/REPORT_batch20261124m.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/label_graph.log   ← 最重要：A 的强耦合 + α 表 + 出件"
echo "  $LOGS/trans_320.log"
echo "  $LOGS/trans_384.log     ← 若跑了 384"
echo "  $LOGS/summary.log"
echo "  $LOGS/emit_sha.txt      ← 有件才贴"
echo "  失败才贴报错最后 30 行"
echo "===== b1124m DONE $(date '+%F %T') ====="
