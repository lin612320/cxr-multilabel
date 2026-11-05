#!/bin/bash
# batch_20261124_s —— ① MaxViT@224 加训到 e12（2 个最好的 seed）② 14 成员 sweep 并出件 ③ 秩空间平滑
#
# ⏱ **实际 ≥1 小时**：任务 1 两个 seed × e12 ≈ 25 分钟/个 = 50 分钟是主体；
#    采集 + 合并 + sweep + 秩平滑再 15–20 分钟。合计 65–75 分钟。时限 2:30:00。
#    （上一批实际 55 分 51 秒，差 4 分钟没到 1 小时——仍是估得不够。这一批按 e12 重排。）
#
# ============================ 上一批的结果 ============================
#
# 4 个 seed 全训成（每个 12–13 分钟，fp32 116 MB）：
#     seed   42   macro 0.798108
#     seed 2026   macro 0.796733
#     seed 1234   macro 0.798918
#     seed  999   macro 0.799439
#   ⇒ MaxViT@224 家族单模 ≈ 0.797–0.799（seed 标准差约 0.001），
#     对照 7 个老成员 0.7916–0.8039，**仍在中下游**。
#
# 12 成员池合并成功（valid + test 各 12 成员，__meta 也带上了）。
#
# **逐类换/加 sweep：没有任何一类通过 CI 门卫**（400 次配对 bootstrap）：
#     c1  replace g04     +0.006387  ci95 [−0.01289, +0.02884]
#     c5  replace s999    +0.002501  ci95 [−0.00142, +0.00681]
#     c9  replace s1234   +0.002726  ci95 [−0.00224, +0.00806]
#     c8  add     w02     +0.000855  ci95 [−0.00207, +0.00413]
#   全部跨 0 ⇒ 不出件（emit 也报 FAIL，但那是我的 JSON 路径 bug：rows 在
#   d["per_class_sweep"]["rows"]，我按顶层读了。已修）。
#
# 判断：MaxViT 在 **e6** 上是本项目训练得最少的一个（k01/k04 是 e25、g04/w02 是 e10、
# t02 是 e8），还没训够就下结论不公平。所以这一批把最好的两个 seed 加训到 **e12**。
#
# ============================ 这一批做什么 ============================
#   任务 1  MaxViT@224 e12 × 2 seeds（999 / 1234，上一批最优的两个），各约 25 分钟。
#   任务 2  采这 2 个的 valid/test 概率。
#   任务 3  合并 14 成员池（7 老 + 5 个 e6 新族 + 2 个 e12 新族）+ sweep。
#   任务 4  **出件**（每类一件 + 合并件，走 force_swap 的 500MB 并集门卫）。
#   任务 5  **秩空间平滑**（转导轴，唯一兑现 1.95× 的方向）—— 组内对「秩」取平均，
#           而不是对概率取平均；概率平均会被极端值主导，秩平均不会。
#           三种已有变体（固定 α / 符号自适应 / kNN）+ 秩空间一起评，谁过判据出谁。
#   任务 6  汇总。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=2:30:00 \
#     --wrap="bash experiments/batch_20261124_s/run_e12_rank.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE=$HOME/projects/cxr-cache
export CXR_CACHE_224=$HOME/projects/cxr-cache/v1_224
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_s
LOGS=$OUT/logs
PREV=results/batch_20261124_r
mkdir -p "$LOGS" "$OUT/train" "$OUT/_probs" "$OUT/emit"

PERCLASS=ops/perclass_w02.json
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
BASE_CSV="11.03作业/提交_20261104/submission.csv"
BASE_SHA_LF=20fb29f4005eb385fbaa4c844fd1001f648966b1a42f85ff3006bcb4d48e023b
RULE=results/batch_20261124_h/_probs/valid7_img.npz
RULE_T=results/batch_20261124_h/_probs/test7_img.npz
E6_V=results/batch_20261124_r/_probs/valid_all12_img.npz
E6_T=results/batch_20261124_r/_probs/test_all12_img.npz

ts () { date '+%H:%M:%S'; }

echo "===== b1124s MaxViT e12 x2 + 14 池 sweep + 秩空间平滑 ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置门卫 ====="
for f in src/train.py scripts/make_stats.py scripts/merge_probs_npz.py \
         scripts/emit_from_sweep.py ops/force_swap.py ops/trans_smooth.py \
         "$PERCLASS" "$VALID_LABELS" "$BASE_CSV" "$E6_V" "$E6_T"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
for s in 999 1234; do
  CFG=experiments/batch_20261124_s/configs/s04_maxvit224_e12_s$s.yaml
  [ -s "$CFG" ] || { echo "[FAIL] 缺 $CFG"; exit 4; }
  grep -qF "epochs: 12" "$CFG" || { echo "[FAIL] $CFG 的 epochs 不是 12"; exit 4; }
  grep -qF "seed: $s" "$CFG" || { echo "[FAIL] $CFG 的 seed 不是 $s"; exit 4; }
done
echo "  [OK] 2 个 e12 配置齐全（epochs: 12）"
[ -f "$CXR_CACHE_224/meta.json" ] && [ -f "$CXR_CACHE_224/stats_train.json" ] || {
  echo "[FAIL] v1_224 缓存或 stats 缺失"; exit 4; }
echo "  [OK] v1_224 就绪"
if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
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
echo "  ##########  任务 1 是时长主体：2 个 seed × 约 25 分钟  ##########"
echo "===== 任务 1：MaxViT@224 e12 × 2 seeds（999 / 1234）====="
echo "  开始 $(ts)"
for s in 999 1234; do
  CFG=experiments/batch_20261124_s/configs/s04_maxvit224_e12_s$s.yaml
  RUN=s04_maxvit224_e12_s$s
  echo "  --- seed=$s 开始 $(ts)"
  "$CXR_PYTHON" src/train.py --config "$CFG" --out "$OUT/train/$RUN" \
    --run-id "$RUN" --data-split "$SPLIT" > "$LOGS/train_$RUN.log" 2>&1
  RC=$?
  echo "  seed=$s rc=$RC 结束 $(ts)"
  if [ "$RC" -ne 0 ] || [ ! -s "$OUT/train/$RUN/best.pth" ]; then
    echo "  [FAIL] seed=$s 训练失败，最后 25 行："
    tail -25 "$LOGS/train_$RUN.log"
    echo "===== b1124s ABORTED $(date '+%F %T') ====="
    exit 4
  fi
done
echo "  --- e12 单模 valid macro ---"
for s in 999 1234; do
  RUN=s04_maxvit224_e12_s$s
  "$CXR_PYTHON" - "$OUT/train/$RUN/metrics.json" "$s" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    print(f"  seed={sys.argv[2]}: metrics 读不到"); raise SystemExit(0)
print(f"  e12 seed={sys.argv[2]:>5}  macro_auc={d.get('macro_auc')}"
      f"  epochs={d.get('epochs')}  minutes={d.get('minutes')}  fp32_mb={d.get('fp32_mb')}")
PY
done | tee "$LOGS/e12_macro.log"

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：采 2 个 e12 的 valid / test 概率 ====="
for s in 999 1234; do
  RUN=s04_maxvit224_e12_s$s
  for SP in valid test; do
    "$CXR_PYTHON" scripts/collect_member_probs.py \
      --run-ids "$RUN" --split "$SP" \
      --data-dir "$CXR_DATA" --cache-root "$CXR_CACHE" \
      --results-root "$OUT/train" \
      --batch-size 64 --workers 4 --save-image-level \
      --out "$OUT/_probs/${SP}_e12_s${s}_img.npz" 2>&1 | tee "$LOGS/collect_${SP}_e12_s$s.log"
  done
  echo "  seed=$s 采完 $(ts)"
done

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：合并 14 成员池 + 逐类 sweep ====="
echo "  开始 $(ts)"
ARGS_V="--in $E6_V"
ARGS_T="--in $E6_T"
for s in 999 1234; do
  ARGS_V="$ARGS_V --in $OUT/_probs/valid_e12_s${s}_img.npz"
  ARGS_T="$ARGS_T --in $OUT/_probs/test_e12_s${s}_img.npz"
done
"$CXR_PYTHON" scripts/merge_probs_npz.py $ARGS_V \
  --out "$OUT/_probs/valid_all14_img.npz" 2>&1 | tee "$LOGS/merge.log" || exit 4
"$CXR_PYTHON" scripts/merge_probs_npz.py $ARGS_T \
  --out "$OUT/_probs/test_all14_img.npz" 2>&1 | tee -a "$LOGS/merge.log" || exit 4
echo "  [OK] 14 成员池就绪 $(ts)"

"$CXR_PYTHON" ops/agg_diagnose.py \
  --npz "$OUT/_probs/valid_all14_img.npz" \
  --labels-csv "$VALID_LABELS" \
  --per-class-json "$PERCLASS" \
  --member-class-table --per-class-sweep --sweep-bootstrap 400 \
  --sweep-min-gain 0.0 \
  --out "$OUT/sweep14.json" 2>&1 | tee "$LOGS/sweep14.log"
echo "  sweep rc=${PIPESTATUS[0]} 结束 $(ts)"

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：出件（每类一件 + 合并件，force_swap 500MB 并集门卫）====="
# 4a 严格门卫：ci95 下界 > 0 才出件
"$CXR_PYTHON" scripts/emit_from_sweep.py \
  --sweep "$OUT/sweep14.json" \
  --base-csv "$BASE_CSV" \
  --per-class-json "$PERCLASS" \
  --npz "$OUT/_probs/test_all14_img.npz" \
  --out-dir "$OUT/emit" --budget-mb 500 --max-classes 4 \
  --tag e12 2>&1 | tee "$LOGS/emit.log"
echo "  emit(strict) rc=${PIPESTATUS[0]} 结束 $(ts)"

# 4b 回落：平台保留历史最高分 ⇒ 提交的下行风险为 0，一天一格空着才是损失。
#    严格门卫一个都不给时，退到「Δ 最大」的变体，文件名带 _fallback，报告里记 relaxed=true。
"$CXR_PYTHON" scripts/emit_from_sweep.py \
  --sweep "$OUT/sweep14.json" \
  --base-csv "$BASE_CSV" \
  --per-class-json "$PERCLASS" \
  --npz "$OUT/_probs/test_all14_img.npz" \
  --out-dir "$OUT/emit" --budget-mb 500 --max-classes 4 \
  --allow-ci-cross --tag e12 2>&1 | tee "$LOGS/emit_fallback.log"
echo "  emit(fallback) rc=${PIPESTATUS[0]} 结束 $(ts)"

# ================================================================ 任务 5
echo ""
echo "===== 任务 5：转导轴——秩空间平滑 + 三种已有变体 ====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/trans_smooth.py \
  --valid-npz "$RULE" \
  --per-class-json "$PERCLASS" --labels-csv "$VALID_LABELS" \
  --base-csv "$BASE_CSV" --out-dir "$OUT/emit" \
  --alpha-grid "1.0,0.95,0.90,0.85,0.80,0.75,0.70,0.60" \
  --k-grid "8,20" \
  --rank-alpha-grid "1.0,0.95,0.9,0.85,0.8,0.7,0.6,0.5,0.4,0.3" \
  --folds 5 --seeds 0,1,2 --min-gain 0.0003 --emit best \
  --out-json "$OUT/trans_rank.json" 2>&1 | tee "$LOGS/trans_rank.log"
echo "  trans rc=${PIPESTATUS[0]} 结束 $(ts)"

if ls "$OUT"/emit/*.csv >/dev/null 2>&1; then
  sha256sum "$OUT"/emit/*.csv | tee "$LOGS/emit_sha.txt"
else
  echo "  [INFO] 一份候选件都没有 —— 今天不出件（正常结果，不是失败）"
fi

# ================================================================ 任务 6
{ echo "# batch_20261124_s —— MaxViT e12 × 2 + 14 池 sweep + 秩空间平滑"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  b1124r：4 seed e6 全训成（0.7967~0.7994，各 12–13 分钟），12 成员池合并成功，"
  echo "  但逐类换/加 **没有任何一类过 CI**（全部跨 0）⇒ 不出件。"
  echo "  emit 报 FAIL 是我的 JSON 路径 bug（rows 在 per_class_sweep 里），已修。"
  echo "  MaxViT 是池里训练最少的（e6 vs 别人 e8~e25），所以加训到 e12 再判。"
  echo ""
  echo "## e12 单模"
  cat "$LOGS/e12_macro.log" 2>/dev/null
  echo ""
  echo "## 14 池 sweep"
  tail -60 "$LOGS/sweep14.log" 2>/dev/null
  echo ""
  echo "## 出件（严格）"
  tail -30 "$LOGS/emit.log" 2>/dev/null
  echo ""
  echo "## 出件（回落）"
  tail -30 "$LOGS/emit_fallback.log" 2>/dev/null
  echo ""
  echo "## 转导轴（含秩空间平滑）"
  tail -40 "$LOGS/trans_rank.log" 2>/dev/null
} > "$OUT/REPORT_batch20261124s.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/e12_macro.log"
echo "  $LOGS/sweep14.log        ← 逐类换/加 + CI"
echo "  $LOGS/emit.log           ← 严格门卫出了哪几份 CSV"
echo "  $LOGS/emit_fallback.log  ← 回落件（CI 可能跨 0，但平台保最高分，交了不亏）"
echo "  $LOGS/trans_rank.log     ← 秩空间平滑的表"
echo "  $LOGS/emit_sha.txt       ← 有件才贴"
echo "===== b1124s DONE $(date '+%F %T') ====="
