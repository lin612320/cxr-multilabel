#!/bin/bash
# batch_20261124_r —— 换族成员放量：MaxViT@224 再训 4 个 seed → 合并概率池 → 逐类换/加结算
#
# ⏱ **实际 ≥1 小时**：4 个 seed × 12.5 分钟训练 = 50 分钟是主体，
#    采集 + 合并 + 逐类 sweep 再 10–15 分钟。合计 60–70 分钟。时限 2:30:00。
#
# ============================ 上一批的两个结果 ============================
#
# 【好消息：换族成员训出来了】b1124q 全部通过门卫并训完：
#     MaxViT-T @224 / e6 / seed 7  →  valid macro-AUC **0.793976**（官方 859 study 口径）
#     单模 study-mean 0.793960、图级 0.806270、study-max 0.790705
#     对照现有 7 个成员的单模：k01 0.791569 / g04 0.793508 / m02 0.800264 /
#       k04 0.801094 / t02 0.803949 / i05 0.803890 / w02 0.803461
#     ⇒ 单模偏弱（倒数第二），但它是**唯一非 CNN 的成员**，价值在多样性，要用 sweep 判
#   归一化统计量也对得上：224 缓存 mean 0.493022 / std 0.293117，
#     320 缓存 mean 0.492905 / std 0.293502（同一批数据，差 <2e-4）✅
#
# 【我的两个错】
#   1) **时长估错 4 倍**：我说训练 45–70 分钟，实际 **12 分 34 秒**（6 epoch ≈ 2.1 分钟/epoch，
#      A100-80GB + 224px + batch 32）。整批只跑了 14 分 36 秒 ⇒ 又没到 1 小时。
#      这一批按实测重排：4 个 seed 才够 50 分钟。
#   2) **agg_diagnose 调用错**：它拿 **npz 里出现的所有成员**当候选池，
#      而我只放了新成员一个、却喂 7 成员的逐类表 ⇒ `c1 的成员一个都不在 npz 里` rc=4。
#      修法：先把老 7 个成员和新成员的 npz **合并**成一个池子（新增 scripts/merge_probs_npz.py，
#      强制校验 study_ids 逐位一致，顺序错位会静默配错概率，比崩溃危险）。
#
# ============================ 这一批做什么 ============================
#   任务 1  再训 4 个 seed（s42/s2026/s1234/s999），配方完全不变、只改 seed
#           —— 换族成员的多样性 + seed 平均，是唯一还能期待小增益的方向。
#   任务 2  采这 4 个的 valid/test 图级概率。
#   任务 3  合并概率池：老 7 成员 + s03(seed7，b1124q 已采) + 4 个新 seed = **12 成员**。
#   任务 4  **逐类换/加 sweep**（带 400 次配对 bootstrap）：新成员在每个类上换掉谁、
#           或者直接加进去，能不能涨；CI 是否跨 0。
#   任务 5  汇总（附各 seed 的单模 AUC，看 seed 方差）。
#
# 体积提醒（第 8 条）：现部署 7 成员 420,520,058 B。maxvit_t int8 ≈ 30MB/个，
#   即使 5 个 seed 也只能挑 1–2 个进集成（450–480MB）。所以任务 4 的重点是
#   「哪一个 seed、进哪一类」，不是全塞。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=2:30:00 \
#     --wrap="bash experiments/batch_20261124_r/run_maxvit_seeds.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE=$HOME/projects/cxr-cache
export CXR_CACHE_224=$HOME/projects/cxr-cache/v1_224
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_r
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/train" "$OUT/_probs"

PERCLASS=ops/perclass_w02.json
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
SEEDS="42 2026 1234 999"
OLD_PROBS=results/batch_20261124_h/_probs/valid7_img.npz
S7_PROBS=results/batch_20261124_q/_probs/valid_maxvit224_img.npz
OLD_TEST_PROBS=results/batch_20261124_h/_probs/test7_img.npz
S7_TEST_PROBS=results/batch_20261124_q/_probs/test_maxvit224_img.npz
BASE_CSV="11.03作业/提交_20261104/submission.csv"      # 线上 77.90
BASE_SHA_LF=20fb29f4005eb385fbaa4c844fd1001f648966b1a42f85ff3006bcb4d48e023b

ts () { date '+%H:%M:%S'; }

echo "===== b1124r MaxViT@224 x4 seeds + merge + sweep ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置门卫 ====="
for f in src/train.py scripts/make_stats.py scripts/merge_probs_npz.py \
         scripts/emit_from_sweep.py ops/force_swap.py \
         "$PERCLASS" "$VALID_LABELS" "$OLD_PROBS" "$S7_PROBS" \
         "$OLD_TEST_PROBS" "$S7_TEST_PROBS" "$BASE_CSV"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
for s in $SEEDS; do
  CFG=experiments/batch_20261124_r/configs/s03_maxvit224_full_e6_grouped_hflip_s$s.yaml
  [ -s "$CFG" ] || { echo "[FAIL] 缺 $CFG"; exit 4; }
  grep -qF "seed: $s" "$CFG" || { echo "[FAIL] $CFG 的 seed 不是 $s"; exit 4; }
done
echo "  [OK] 4 个 seed 配置齐全"
[ -f "$CXR_CACHE_224/meta.json" ] && [ -f "$CXR_CACHE_224/stats_train.json" ] || {
  echo "[FAIL] v1_224 缓存或 stats 缺失（b1124q 建过，若被清了要先重建）"; exit 4; }
echo "  [OK] v1_224 缓存 + stats 都在: $(cat "$CXR_CACHE_224/stats_train.json")"
if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
echo "  [OK] split = $SPLIT"
B_SHA=$("$CXR_PYTHON" - "$BASE_CSV" <<'PY'
import hashlib, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
print(hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest())
PY
)
[ "$B_SHA" = "$BASE_SHA_LF" ] || { echo "[FAIL] 底座 sha 不符：$B_SHA"; exit 4; }
echo "  [OK] 底座 sha(LF)=${B_SHA:0:16}…（线上 77.90）"
echo "[OK] 依赖全在"

# ================================================================ 任务 1
echo ""
echo "  ##########  任务 1 是时长主体：4 个 seed × 约 12.5 分钟  ##########"
echo "===== 任务 1：MaxViT@224 再训 4 个 seed ====="
echo "  开始 $(ts)"
for s in $SEEDS; do
  CFG=experiments/batch_20261124_r/configs/s03_maxvit224_full_e6_grouped_hflip_s$s.yaml
  RUN=s03_maxvit224_full_e6_grouped_hflip_s$s
  echo "  --- seed=$s 开始 $(ts)"
  "$CXR_PYTHON" src/train.py --config "$CFG" --out "$OUT/train/$RUN" \
    --run-id "$RUN" --data-split "$SPLIT" > "$LOGS/train_$RUN.log" 2>&1
  RC=$?
  echo "  seed=$s rc=$RC 结束 $(ts)"
  if [ "$RC" -ne 0 ] || [ ! -s "$OUT/train/$RUN/best.pth" ]; then
    echo "  [FAIL] seed=$s 训练失败，最后 25 行："
    tail -25 "$LOGS/train_$RUN.log"
    echo "===== b1124r ABORTED $(date '+%F %T') ====="
    exit 4
  fi
done

echo "  --- 各 seed 单模 valid macro（官方口径）---"
for s in $SEEDS; do
  RUN=s03_maxvit224_full_e6_grouped_hflip_s$s
  "$CXR_PYTHON" - "$OUT/train/$RUN/metrics.json" "$s" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    print(f"  seed={sys.argv[2]}: metrics 读不到"); raise SystemExit(0)
print(f"  seed={sys.argv[2]:>5}  macro_auc={d.get('macro_auc')}"
      f"  epochs={d.get('epochs')}  minutes={d.get('minutes')}"
      f"  fp32_mb={d.get('fp32_mb')}")
PY
done | tee "$LOGS/seed_macro.log"

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：采 4 个 seed 的 valid / test 图级概率 ====="
echo "  开始 $(ts)"
for s in $SEEDS; do
  RUN=s03_maxvit224_full_e6_grouped_hflip_s$s
  for SP in valid test; do
    "$CXR_PYTHON" scripts/collect_member_probs.py \
      --run-ids "$RUN" --split "$SP" \
      --data-dir "$CXR_DATA" --cache-root "$CXR_CACHE" \
      --results-root "$OUT/train" \
      --batch-size 64 --workers 4 --save-image-level \
      --out "$OUT/_probs/${SP}_maxvit224_s${s}_img.npz" 2>&1 | tee "$LOGS/collect_${SP}_s$s.log"
  done
  echo "  seed=$s 采完 $(ts)"
done

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：合并概率池（老 7 成员 + s03 seed7 + 4 个新 seed = 12 成员）====="
echo "  开始 $(ts)"
MAP_ARGS="--in $OLD_PROBS --in $S7_PROBS"
for s in $SEEDS; do
  MAP_ARGS="$MAP_ARGS --in $OUT/_probs/valid_maxvit224_s${s}_img.npz"
done
"$CXR_PYTHON" scripts/merge_probs_npz.py $MAP_ARGS \
  --out "$OUT/_probs/valid_all12_img.npz" 2>&1 | tee "$LOGS/merge.log"
RC=${PIPESTATUS[0]}
[ "$RC" -eq 0 ] || { echo "[FAIL] 合并失败（多半是 study_ids 顺序不一致），把日志回传"; exit 4; }

# test 侧也要合并，否则 force_swap 拿不到新成员的 test 概率、出不了件
MAP_ARGS_T="--in $OLD_TEST_PROBS --in $S7_TEST_PROBS"
for s in $SEEDS; do
  MAP_ARGS_T="$MAP_ARGS_T --in $OUT/_probs/test_maxvit224_s${s}_img.npz"
done
"$CXR_PYTHON" scripts/merge_probs_npz.py $MAP_ARGS_T \
  --out "$OUT/_probs/test_all12_img.npz" 2>&1 | tee -a "$LOGS/merge.log"
RC=${PIPESTATUS[0]}
[ "$RC" -eq 0 ] || { echo "[FAIL] test 池合并失败，把 merge.log 回传"; exit 4; }

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：逐类换/加 sweep（12 成员池，400 次配对 bootstrap）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/agg_diagnose.py \
  --npz "$OUT/_probs/valid_all12_img.npz" \
  --labels-csv "$VALID_LABELS" \
  --per-class-json "$PERCLASS" \
  --member-class-table --per-class-sweep --sweep-bootstrap 400 \
  --sweep-min-gain 0.0 \
  --out "$OUT/sweep12.json" 2>&1 | tee "$LOGS/sweep12.log"
echo "  sweep rc=${PIPESTATUS[0]} 结束 $(ts)"

# ================================================================ 任务 5
echo ""
echo "===== 任务 5：把可采纳的改动直接落成提交件（CSV）====="
echo "  每类单独一件 + 一份合并件；全部走 ops/force_swap.py（500MB 门卫 + 并集算术）"
echo "  开始 $(ts)"
"$CXR_PYTHON" scripts/emit_from_sweep.py \
  --sweep "$OUT/sweep12.json" \
  --base-csv "$BASE_CSV" \
  --per-class-json "$PERCLASS" \
  --npz "$OUT/_probs/test_all12_img.npz" \
  --out-dir "$OUT/emit" \
  --budget-mb 500 \
  --max-classes 4 \
  --tag newmember 2>&1 | tee "$LOGS/emit.log"
echo "  emit rc=${PIPESTATUS[0]} 结束 $(ts)"
if ls "$OUT"/emit/*.csv >/dev/null 2>&1; then
  sha256sum "$OUT"/emit/*.csv | tee "$LOGS/emit_sha.txt"
else
  echo "  [INFO] 没有可采纳的改动 —— 今天不出件（这是正常结果，不是失败）"
fi

# ================================================================ 任务 6
{ echo "# batch_20261124_r —— MaxViT@224 × 4 seeds + 12 成员池逐类 sweep"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  b1124q：换族成员训成（s03/seed7，单模 0.793976）。我时长估错 4 倍（实际 12.5 分钟），"
  echo "  agg_diagnose 因只放了新成员一个而 rc=4。本批 4 个 seed 补足时长并合并概率池。"
  echo ""
  echo "## 各 seed 单模"
  cat "$LOGS/seed_macro.log" 2>/dev/null
  echo ""
  echo "## 合并"
  tail -6 "$LOGS/merge.log" 2>/dev/null
  echo ""
  echo "## 逐类 sweep"
  tail -80 "$LOGS/sweep12.log" 2>/dev/null || echo "(未跑)"
  echo ""
  echo "## 出件"
  tail -40 "$LOGS/emit.log" 2>/dev/null || echo "(未跑)"
} > "$OUT/REPORT_batch20261124r.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/seed_macro.log    ← 4 个 seed 的单模 macro + minutes"
echo "  $LOGS/merge.log         ← 合并结果（成员清单）"
echo "  $LOGS/sweep12.log       ← 逐类换/加 + CI"
echo "  $LOGS/emit.log          ← 出了哪几份 CSV（含 sha256 与改了哪一类）"
echo "  $LOGS/emit_sha.txt"
echo "  $LOGS/train_*.log 任何一个挂了才贴"
echo "===== b1124r DONE $(date '+%F %T') ====="
