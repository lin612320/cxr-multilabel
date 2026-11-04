#!/bin/bash
# batch_20261124_n —— ① 修好的后处理（截断 A / c10 互斥 / 转导细扫）② MaxViT-T 全量训练
#
# ⏱ **单次任务实际 ≥1 小时**（这是硬要求，我已经违反过三次，这次按训练排）：
#    任务 3 的 MaxViT-T @320 e6 全量训练（30,344 图 × 6 轮）是主要时长，预计 60–100 分钟。
#    任务 1/2 是后处理，各十几分钟，**它们是顺带做的，不是用来凑时长的**。
#    sbatch 时限给 2:30:00（训练 + 后处理 + 采概率可能叠在一起）。
#
# ============================ 为什么是这两件 ============================
#
# 【批 m 的两个结论】
#   1. **c10 与其余 9 类从不共现**（A 矩阵里 18 个格子的 J 全为 0）⇒ c10 是「无异常」。
#      原来用 log(J/PiPj) 在 J=0 处爆到 −18.3，α 一上去就把 valid 从 0.815 砸到 0.773。
#      修法：(a) A 按 --clip 2.0 截断；(b) 新增互斥专项
#      z_c10' = z_c10 − β·logsumexp(z_others) —— 「无异常」和其他类是**竞争**不是共现。
#   2. 转导细扫全 nan 是我把 CSV 列位置写死了（r[1] 其实是 Subject_id）⇒ 患者组=0。
#      已改成按表头取列名，并加了用真实列序的测试。
#   3. 384 多尺度判死：@384 valid 0.814602 vs @320 0.821252（−0.0067）。本批不再碰。
#
# 【为什么加训练，而且选 MaxViT】
#   现有 7 个成员**全是 CNN**（convnext_t×2 / convnext_s / convnext_base /
#   efficientnetv2s×2 / densenet201）。想和它们拉开多样性，换 inductive bias 比再塞
#   一个 CNN 有效。MaxViT = MBConv 局部 + 自注意力全局网格的混合，和它们都不同源。
#   合规（第 1 条）：torchvision maxvit_t 是 **ImageNet-1k、BSD**，非医学、非 NC、非 gated。
#   配方**逐字节复用 s01**（grouped_batch + hflip 0.5 + e6 + bce/pos_weight），
#   唯一变量只剩 model —— 归因干净。
#
#   顺带把**单 epoch 墙钟时间**量出来（以前从来没实测过，排任务全靠猜）。
#
# 期望值说明：这是**模型侧**轴，实测兑现 0.18×。单独一个成员不会直接涨分，
#   它的价值是「换族多样性」—— 要用上它得再采概率 + 走逐类 sweep（那是下一批）。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=2:30:00 \
#     --wrap="bash experiments/batch_20261124_n/run_exclusive.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=$HOME/projects/cxr-cache
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_n
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/emit" "$OUT/train"

PROBS=results/batch_20261124_h/_probs
TRAIN_LABELS=$CXR_DATA/cxr_first/train.csv
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
PERCLASS=ops/perclass_w02.json
BASE_CSV="11.03作业/提交_20261104/submission.csv"       # 线上 77.90
BASE_SHA_LF=20fb29f4005eb385fbaa4c844fd1001f648966b1a42f85ff3006bcb4d48e023b
CFG=experiments/batch_20261124_n/configs/s02_maxvit_full_e6_grouped_hflip_s7.yaml
SPLIT=$CXR_DATA/cxr_first/train.csv

ts () { date '+%H:%M:%S'; }

echo "===== b1124n POSTPROC + MaxViT-T TRAIN ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置门卫 ====="
need_flag () {
  grep -qF -- "$2" "$1" || { echo "[FAIL] $1 里找不到「$3」，是旧版，先 git pull"; exit 4; }
  echo "  [OK] $1 含「$3」"
}
for f in ops/label_graph.py ops/trans_smooth.py src/train.py "$CFG" \
         "$PERCLASS" "$VALID_LABELS" "$TRAIN_LABELS" "$BASE_CSV"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
need_flag ops/label_graph.py 'def exclusive_refine'   'c10 互斥专项'
need_flag ops/label_graph.py 'exclusive_beta_grid'    'β 网格'
need_flag ops/label_graph.py 'clip: float = 0.0'      'A 截断'
need_flag ops/trans_smooth.py 'i_st2, i_su2 = head.index' 'study→subject 按表头取（b1124m 的 bug）'
need_flag "$CFG" 'model: maxvit_t'                    'MaxViT 配置'
need_flag "$CFG" 'valid_official: true'               '全量训练'
# maxvit 没训过（config 里零命中），这里显式确认权重来源是 torchvision ImageNet-1k
need_flag src/train.py 'name.startswith("maxvit")'    'maxvit 适配'

B_SHA=$("$CXR_PYTHON" - "$BASE_CSV" <<'PY'
import hashlib, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
print(hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest())
PY
)
[ "$B_SHA" = "$BASE_SHA_LF" ] || { echo "[FAIL] 底座 sha 不符：$B_SHA"; exit 4; }
echo "  [OK] 底座 sha(LF)=${B_SHA:0:16}…（线上 77.90）"
[ -s "$PROBS/valid7_img.npz" ] || { echo "[FAIL] 缺 320 的 valid npz"; exit 4; }
echo "[OK] 依赖全在"

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：标签耦合（A 截断 2.0）+ c10 互斥专项 ====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/label_graph.py \
  --train-labels "$TRAIN_LABELS" \
  --valid-labels "$VALID_LABELS" \
  --valid-npz "$PROBS/valid7_img.npz" \
  --per-class-json "$PERCLASS" \
  --base-csv "$BASE_CSV" \
  --out-dir "$OUT/emit" \
  --clip 2.0 \
  --exclusive-class 10 \
  --exclusive-beta-grid "0.0,0.05,0.1,0.15,0.2,0.3,0.5,0.7" \
  --alpha-grid "0.0,0.05,0.1,0.15,0.2,0.3,0.4,0.6" \
  --folds 5 --seeds 0,1,2 --fit-steps 0 \
  --min-gain 0.0003 --emit best \
  --out-json "$OUT/label_graph.json" 2>&1 | tee "$LOGS/label_graph.log"
echo "  label_graph rc=${PIPESTATUS[0]} 结束 $(ts)"

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：转导细扫（修好 study→subject 之后）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/trans_smooth.py \
  --valid-npz "$PROBS/valid7_img.npz" \
  --per-class-json "$PERCLASS" --labels-csv "$VALID_LABELS" \
  --base-csv "$BASE_CSV" --out-dir "$OUT/emit" \
  --alpha-grid "1.0,0.95,0.90,0.85,0.80,0.75,0.70,0.60" \
  --k-grid "2,3,5,8,12,20,32,64" \
  --folds 5 --seeds 0,1,2 --min-gain 0.0003 --emit none \
  --out-json "$OUT/trans_320.json" 2>&1 | tee "$LOGS/trans_320.log"
echo "  trans rc=${PIPESTATUS[0]} 结束 $(ts)"

if ls "$OUT"/emit/*.csv >/dev/null 2>&1; then
  sha256sum "$OUT"/emit/*.csv | tee "$LOGS/emit_sha.txt"
fi

# ================================================================ 任务 3
echo ""
echo "  ##########  任务 3 是本批的时长主体：MaxViT-T 全量训练  ##########"
echo "===== 任务 3：MaxViT-T @320 e6 全量训练（30,344 图 / 18,513 study）====="
echo "  ⏱ 预计 60–100 分钟。开始 $(ts)"
"$CXR_PYTHON" src/train.py --config "$CFG" --out "$OUT/train/s02_maxvit" \
  --run-id s02_maxvit_full_e6_grouped_hflip_s7 \
  --data-split "$SPLIT" > "$LOGS/train_s02_maxvit.log" 2>&1
RC=$?
echo "  train rc=$RC 结束 $(ts)"
if [ "$RC" -eq 0 ] && [ -s "$OUT/train/s02_maxvit/best.pth" ]; then
  echo "  [OK] best.pth $(du -h "$OUT/train/s02_maxvit/best.pth" | cut -f1)"
  # 单 epoch 墙钟：以后排训练任务用这个数，不靠猜
  grep -iE '"epoch_seconds"|epoch time|epoch Time|本地.*s$' "$LOGS/train_s02_maxvit.log" \
    | tail -8 | tee "$LOGS/epoch_time.log"
  "$CXR_PYTHON" - "$OUT/train/s02_maxvit/metrics.json" <<'PY' 2>/dev/null | tee -a "$LOGS/epoch_time.log"
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print("metrics.json 键：", list(d.keys())[:20])
print("macro_auc:", d.get("macro_auc"))
PY
else
  echo "  ⚠️ 训练失败或没出 best.pth —— 把 $LOGS/train_s02_maxvit.log 最后 40 行发我"
  tail -40 "$LOGS/train_s02_maxvit.log"
fi

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：汇总 ====="
"$CXR_PYTHON" - "$OUT" <<'PY' | tee "$LOGS/summary.log"
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])

p = out / "label_graph.json"
if p.exists():
    d = json.loads(p.read_text(encoding="utf-8"))
    print("=" * 72)
    print(f"[标签耦合] train {d['train_studies']} study 估 A；valid {d['valid_studies']} 评估")
    print("  强耦合（|A|>0.15）：")
    for ci, cj, v in d.get("strong_couplings", [])[:8]:
        print(f"    c{ci} ← c{cj}  {v:+.3f}")
    print(f"  {'配置':>12}{'seed0':>10}{'seed1':>10}{'seed2':>10}{'均值':>10}{'最差':>10}")
    for k, v in d["results"].items():
        print(f"  {k:>12}" + "".join(f"{x:>10.6f}" for x in v["per_seed"])
              + f"{v['mean']:>10.6f}{v['min']:>10.6f}")
    print(f"  基线 α=0 均值 {d['baseline_mean']:.6f}")
    print(f"  → 耦合采用 {d['picked']}")
    ex = d.get("exclusive")
    if ex:
        print("")
        print(f"[c{ex['class']} 互斥专项] β 表 Δ 相对基线")
        for b, v in ex["rows"].items():
            print(f"  β={b:<6}" + "".join(f"{x - d['baseline_mean']:>+12.6f}"
                                         for x in v["per_seed"])
                  + f"{v['mean'] - d['baseline_mean']:>+12.6f}"
                  f"{v['min'] - d['baseline_mean']:>+12.6f}"
                  f"{v['auc_exclusive_class']:>12.6f}")
        print(f"  → 三个 seed 全正的 β：{ex['positive'] or '无'}；采用 {ex['best']}")
    for c in d.get("candidates") or []:
        print(f"  [候选件] {c['csv']}  {c['bytes']:,} B  sha={c['sha256'][:16]}")
        print(f"    max|Δ|={c['max_abs_vs_base']:.3e} mean|Δ|={c['mean_abs_vs_base']:.3e}"
              f"  增益 {c['gain_mean']:+.6f}/{c['gain_min']:+.6f}")
else:
    print("[标签耦合] 没有报告")

p = out / "trans_320.json"
if p.exists():
    d = json.loads(p.read_text(encoding="utf-8"))
    print("=" * 72)
    print(f"[转导细扫] 不平滑基线 {d['baseline_no_smooth']:.6f}"
          f"  多 study 患者组 {d['n_groups']}")
    if d["n_groups"] == 0:
        print("  ⚠️ 患者组还是 0 —— bug 没修好，把日志发我")
    for name in ("group", "sign", "knn"):
        r = d["results"][name]
        sel = r.get("best_alpha") if name != "knn" else (r.get("best_k"), r.get("best_alpha"))
        print(f"  {name:<6} 选中 {sel}  增益均值 {r['gain_mean']:+.6f} 最差 {r['gain_min']:+.6f}")
    print(f"  → 采用 {d['picked']}")

m = out / "train/s02_maxvit/metrics.json"
if m.exists():
    d = json.loads(m.read_text(encoding="utf-8"))
    print("=" * 72)
    print(f"[MaxViT-T 训练] macro_auc {d.get('macro_auc')}")
PY

{ echo "# batch_20261124_n —— 后处理修正 + MaxViT-T 全量训练"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  c10 与其余 9 类从不共现 ⇒ c10 是「无异常」；A 需截断、并改用竞争项。"
  echo "  转导细扫的 study→subject 映射写死了列位置（已改按表头）。"
  echo "  384 多尺度判死。本批顺带训一个换族的成员（MaxViT-T，ImageNet-1k/BSD，合规）。"
  echo ""
  cat "$LOGS/summary.log" 2>/dev/null
  echo ""
  echo "## 单 epoch 时间"
  cat "$LOGS/epoch_time.log" 2>/dev/null || echo "(未采到)"
} > "$OUT/REPORT_batch20261124n.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/label_graph.log        ← 截断后的 α 表 + c10 互斥的 β 表 + 出件"
echo "  $LOGS/trans_320.log          ← 修好后的转导细扫（患者组应 >0）"
echo "  $LOGS/train_s02_maxvit.log   ← 训练日志（含每 epoch 耗时）；失败贴最后 40 行"
echo "  $LOGS/summary.log"
echo "  $LOGS/emit_sha.txt           ← 有件才贴"
echo "===== b1124n DONE $(date '+%F %T') ====="
