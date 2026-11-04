#!/bin/bash
# batch_20261124_o —— MaxViT-T 全量训练（修好缓存路径后重跑）+ 训完采概率 + 逐类评估
#
# ⏱ **实际 ≥1 小时**：任务 3 的训练是主体（A100-80GB、320px、30,344 图 × 6 轮，
#    预计 45–70 分钟），之后的采概率 + 逐类评估是顺带把新成员结算掉。
#    sbatch 时限 2:30:00。
#
# ============================ 上一批为什么崩 ============================
#
# b1124n 训练 **1 分钟就挂**，是我的配置错误：
#     FileNotFoundError: 缓存不完整，缺少 .../cxr-cache/meta.json
# 我把 `CXR_CACHE_320` 指到了缓存的**父目录** `cxr-cache`，
# 而正确值是 `cxr-cache/v1_320`（batch_b 里一直是这么写的，我照抄漏了后半截）。
# 这一批：
#   1) 修好路径；
#   2) 加 `ops/check_cache.py --expect-size 320` 前置门卫 —— 缓存不完整就**在开跑前**退，
#      不要浪费一个时间片（上一批就是白跑 4 分钟）；
#   3) SPLIT 用 splits/cv5.json（与 batch_b 一致），不是 train.csv。
#
# ============================ 上一批的三条负结果 ============================
#
# 【1】标签耦合（A 截断 2.0）**判死**：α 从 0→0.6 单调下降
#     0.815173 → 0.805966。截断只是把 −18 变成 −2，方向仍然是错的。
#     根因：A 里的负项**几乎全是 c10**（它与其余 9 类从不共现），
#     用「负耦合」去扣 logit 等于把 c10 压得更低，而 c10 是「无异常」——
#     它需要的不是被压，而是与其余类的**竞争归一**。
#
# 【2】c10 互斥专项（z_c10 − β·logsumexp(z_others)）**无效**：
#     β=0.05~0.20 的 macro Δ ≈ **−0.000006**，β=0.7 才 −0.000131。
#     合成集上能 0.514→1.000，是因为那里我把 c10 的预测打成了常数、而 c1..c9 很准；
#     真实数据里 c10 自己就不差（≈0.88），logsumexp 项本身带噪声，扣它等于加噪。
#     ⇒ 「互斥能用」这个假说在真实数据上**不成立**，这条也关掉。
#     （顺带修一个报告 bug：我打印的「c10 自身」一列其实是整体 macro，不是 c10 的 AUC。）
#
# 【3】转导细扫**修好了**（多 study 患者组 109 ✓，不再是 0）：
#     group α=0.85 均值 +0.001269；sign α=0.70 均值 +0.001321；knn (32,0.9) **−0.000529**。
#     但 group/sign 的**最差 seed 都是负的**（−0.001461 / −0.001561）⇒ 按判据不通过。
#     kNN 直接是负的 ⇒ 概率空间 kNN 这条关掉（10 维概率向量做邻居太粗）。
#     ⇒ 转导轴目前只有「固定 α + 同患者组均值」这一条线是真的（已在 77.90 里）。
#
# 所以 77.90 保持，这一批不再出后处理候选件，专心把训练跑起来并把新成员结算。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=2:30:00 \
#     --wrap="bash experiments/batch_20261124_o/run_maxvit.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
# ⚠️ 必须是 v1_320 这一层（上一批我漏了，训练直接 FileNotFoundError）
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_CACHE=$HOME/projects/cxr-cache
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_o
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/train" "$OUT/_probs" "$OUT/emit"

PERCLASS=ops/perclass_w02.json
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
BASE_CSV="11.03作业/提交_20261104/submission.csv"       # 线上 77.90
BASE_SHA_LF=20fb29f4005eb385fbaa4c844fd1001f648966b1a42f85ff3006bcb4d48e023b
CFG=experiments/batch_20261124_n/configs/s02_maxvit_full_e6_grouped_hflip_s7.yaml
RUN=s02_maxvit_full_e6_grouped_hflip_s7

ts () { date '+%H:%M:%S'; }

echo "===== b1124o MaxViT-T TRAIN (fixed cache path) ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置门卫（含缓存完整性，上一批就死在这）====="
for f in src/train.py "$CFG" "$PERCLASS" "$VALID_LABELS" "$BASE_CSV"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
echo "  CXR_CACHE_320=$CXR_CACHE_320"
[ -f "$CXR_CACHE_320/meta.json" ] || {
  echo "[FAIL] $CXR_CACHE_320/meta.json 不存在 —— 缓存路径不对，别开跑"; 
  ls -d "$CXR_CACHE"/* 2>/dev/null | head; exit 4; }
echo "  [OK] meta.json 在"
"$CXR_PYTHON" ops/check_cache.py "$CXR_CACHE_320" --expect-size 320 2>&1 | tee "$LOGS/check_cache.log"
RC=${PIPESTATUS[0]}
[ "$RC" -eq 0 ] || { echo "[FAIL] 缓存校验没过（rc=$RC），把上面日志发我"; exit 4; }
echo "  [OK] 缓存校验通过"

if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
[ -s "$SPLIT" ] || { echo "[FAIL] 找不到 split 文件"; exit 4; }
echo "  [OK] split = $SPLIT"

B_SHA=$("$CXR_PYTHON" - "$BASE_CSV" <<'PY'
import hashlib, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
print(hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest())
PY
)
[ "$B_SHA" = "$BASE_SHA_LF" ] || { echo "[FAIL] 底座 sha 不符：$B_SHA"; exit 4; }
echo "  [OK] 底座 sha(LF)=${B_SHA:0:16}…（线上 77.90）"

# ================================================================ 任务 1
echo ""
echo "  ##########  任务 1 是本批时长主体：MaxViT-T 全量训练  ##########"
echo "===== 任务 1：MaxViT-T @320 e6 全量训练 ====="
echo "  ⏱ 预计 45–70 分钟。开始 $(ts)"
"$CXR_PYTHON" src/train.py --config "$CFG" --out "$OUT/train/$RUN" \
  --run-id "$RUN" --data-split "$SPLIT" > "$LOGS/train_$RUN.log" 2>&1
RC=$?
echo "  train rc=$RC 结束 $(ts)"
if [ "$RC" -ne 0 ] || [ ! -s "$OUT/train/$RUN/best.pth" ]; then
  echo "  [FAIL] 训练没成功。下面 40 行日志（回传这段就够）："
  tail -40 "$LOGS/train_$RUN.log"
  echo "===== b1124o ABORTED $(date '+%F %T') ====="
  exit 4
fi
echo "  [OK] best.pth $(du -h "$OUT/train/$RUN/best.pth" | cut -f1)"

# 单 epoch 墙钟：以后排训练任务直接用这个数
"$CXR_PYTHON" - "$OUT/train/$RUN/metrics.json" "$LOGS/epoch_time.log" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as exc:
    print("读 metrics.json 失败:", exc); raise SystemExit(0)
keys = list(d.keys())
print("metrics.json 键:", keys[:25])
print("macro_auc:", d.get("macro_auc"))
out = []
for k in ("epoch_seconds", "epoch_times", "seconds_per_epoch"):
    if k in d:
        out.append((k, d[k]))
print("每 epoch 秒数:", out)
with open(sys.argv[2], "w", encoding="utf-8") as f:
    f.write(f"macro_auc={d.get('macro_auc')}\n")
    for k, v in out:
        f.write(f"{k}={v}\n")
PY
cat "$LOGS/epoch_time.log" 2>/dev/null

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：采 valid / test 图级概率（新成员，用于逐类评估）====="
echo "  开始 $(ts)"
for S in valid test; do
  "$CXR_PYTHON" scripts/collect_member_probs.py \
    --run-ids "$RUN" --split "$S" \
    --data-dir "$CXR_DATA" --cache-root "$CXR_CACHE" \
    --results-root "$OUT/train" \
    --batch-size 64 --workers 4 --save-image-level \
    --out "$OUT/_probs/${S}_maxvit_img.npz" 2>&1 | tee "$LOGS/collect_$S.log"
  echo "  $S rc=${PIPESTATUS[0]} $(ts)"
done

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：新成员能不能进集成（逐类换/加实测）====="
echo "  开始 $(ts)"
if [ -s "$OUT/_probs/valid_maxvit_img.npz" ] && [ -s "$OUT/_probs/test_maxvit_img.npz" ]; then
  "$CXR_PYTHON" ops/agg_diagnose.py \
    --npz "$OUT/_probs/valid_maxvit_img.npz" \
    --labels-csv "$VALID_LABELS" \
    --per-class-json "$PERCLASS" \
    --member-class-table --per-class-sweep --sweep-bootstrap 400 \
    --sweep-min-gain 0.0 \
    --out "$OUT/new_member_report.json" 2>&1 | tee "$LOGS/new_member.log"
  echo "  agg_diagnose rc=${PIPESTATUS[0]} 结束 $(ts)"
else
  echo "  [SKIP] 没采到新成员的概率"
fi

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：汇总 ====="
{
  echo "# batch_20261124_o —— MaxViT-T 训练（修缓存路径）+ 新成员结算"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  b1124n：标签耦合判死（α 单调降）；c10 互斥专项无效（Δ≈−6e-6）；"
  echo "  kNN 判死（−0.0005）；转导 group/sign 均值正但最差 seed 为负；"
  echo "  训练因我把 CXR_CACHE_320 指到父目录而 1 分钟崩（我的错）。"
  echo ""
  echo "## 训练"
  tail -25 "$LOGS/train_$RUN.log"
  echo ""
  echo "## 单 epoch 时间"
  cat "$LOGS/epoch_time.log" 2>/dev/null || echo "(未采到)"
  echo ""
  echo "## 新成员评估"
  tail -60 "$LOGS/new_member.log" 2>/dev/null || echo "(未跑)"
} > "$OUT/REPORT_batch20261124o.md"

if ls "$OUT"/emit/*.csv >/dev/null 2>&1; then
  sha256sum "$OUT"/emit/*.csv | tee "$LOGS/emit_sha.txt"
fi

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/check_cache.log       ← 若这里就挂了，只贴这个"
echo "  $LOGS/train_$RUN.log        ← 训练日志；挂了贴最后 40 行"
echo "  $LOGS/epoch_time.log        ← 单 epoch 实测耗时"
echo "  $LOGS/collect_valid.log + collect_test.log"
echo "  $LOGS/new_member.log        ← 新成员逐类换/加的结论"
echo "  $LOGS/emit_sha.txt          ← 有件才贴"
echo "===== b1124o DONE $(date '+%F %T') ====="
