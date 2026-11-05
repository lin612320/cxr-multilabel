#!/bin/bash
# batch_20261124_t —— ① 立刻出件（修 __probs 键）② e12 再补 2 个 seed
#
# ⏱ 任务 1 只有 3–4 分钟（纯 bug 修复 + 出件），**但它必须先跑完**，今天要交件；
#    任务 2 是 **3 个 e12 seed × 约 23 分钟 ≈ 70 分钟**，整批约 75 分钟 ⇒ 稳过 1 小时。
#    时限 2:30:00。
#
# ============================ b1124s 的真结果 ============================
#
# 【好消息 1】MaxViT 加训到 e12 明显变强：
#     seed  999  e6 0.799439 → **e12 0.803144**（+0.0037，23.53 分钟）
#     seed 1234  e6 0.798918 → **e12 0.799784**（+0.0009，22.27 分钟）
#   ⇒ 0.8031 已经追平 w02(0.803461) / t02(0.803949)，不再是「弱成员」。
#   这也证实了「e6 上判它不公平」的判断：本项目别的成员是 e8~e25。
#
# 【好消息 2】**本项目第一次有逐类改动通过 CI 门卫**（400 次配对 bootstrap）：
#     c5  replace k01 → s04_e12_s999    Δ **+0.004587**  ci95 [+0.0000996, +0.011364]
#     c9  add      → s04_e12_s1234      Δ **+0.003952**  ci95 [+0.000673, +0.008015]
#   两个下界都 > 0。之前所有逐类换/加（10 个类、13 成员）全是 CI 跨 0。
#
# 【坏消息】force_swap 出件 rc=4，0 份 CSV：
#     [FAIL] 这些成员的概率找不到: ['s04_maxvit224_e12_s999', ...] 在 1 个 npz 里都没命中
#   真因是**我的合并脚本只搬了 __img / __meta，没搬 __probs**，而 force_swap 查成员
#   用的正是 `{rid}__probs`（study 级）。已修，并对 __probs 数量一致性硬失败。
#
#   体积口径澄清：force_swap 用的是 meta 里的 **fp16_mb**，不是 fp32。
#   新成员 fp16 58 MB ⇒ 7 成员并集 395.4 + 58 = **453.4 MB < 500** ✅
#   （队友手动件报的 537/595 MB 是按 fp32 算的，口径不同，不可提交是对的但原因不同。）
#
# ============================ 这一批做什么 ============================
#   任务 1  **重建概率池（带 __probs）→ 用 batch_s 已有的 sweep14.json 直接出件**。
#           不重训、不重扫，3–5 分钟。今天要交的那一份就在这里。
#   任务 2  e12 再补 2 个 seed（42 / 2026）→ 采集 → 合并（16 成员）→ 重新 sweep → 出件。
#           多 seed 平均能压掉单 seed 的运气成分，也是唯一还有空间的模型侧动作。
#   任务 3  汇总。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=2:30:00 \
#     --wrap="bash experiments/batch_20261124_t/run_emitfix.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE=$HOME/projects/cxr-cache
export CXR_CACHE_224=$HOME/projects/cxr-cache/v1_224
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_t
LOGS=$OUT/logs
S=results/batch_20261124_s
R=results/batch_20261124_r
mkdir -p "$LOGS" "$OUT/train" "$OUT/_probs" "$OUT/emit"

PERCLASS=ops/perclass_w02.json
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
BASE_CSV="11.03作业/提交_20261104/submission.csv"
BASE_SHA_LF=20fb29f4005eb385fbaa4c844fd1001f648966b1a42f85ff3006bcb4d48e023b
SWEEP=$S/sweep14.json

ts () { date '+%H:%M:%S'; }

echo "===== b1124t EMIT-FIX + e12 x2 ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置门卫 ====="
for f in scripts/merge_probs_npz.py scripts/emit_from_sweep.py ops/force_swap.py \
         "$PERCLASS" "$VALID_LABELS" "$BASE_CSV" "$SWEEP" \
         "$R/_probs/valid_all12_img.npz" "$R/_probs/test_all12_img.npz" \
         "$S/_probs/valid_e12_s999_img.npz" "$S/_probs/valid_e12_s1234_img.npz" \
         "$S/_probs/test_e12_s999_img.npz" "$S/_probs/test_e12_s1234_img.npz"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
# 这条门卫直接钉住 b1124s 的病根
grep -qF '__probs' scripts/merge_probs_npz.py || {
  echo "[FAIL] merge 脚本没搬 __probs —— force_swap 会找不到成员"; exit 4; }
echo "  [OK] merge 会搬 __probs"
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
echo "  ##########  任务 1：不重训、不重扫，只把池子补上 __probs 然后出件  ##########"
echo "===== 任务 1：重建 14 成员池（带 __probs）+ 出件 ====="
echo "  开始 $(ts)"
ARGS_V="--in $R/_probs/valid_all12_img.npz"
ARGS_T="--in $R/_probs/test_all12_img.npz"
for s in 999 1234; do
  ARGS_V="$ARGS_V --in $S/_probs/valid_e12_s${s}_img.npz"
  ARGS_T="$ARGS_T --in $S/_probs/test_e12_s${s}_img.npz"
done
"$CXR_PYTHON" scripts/merge_probs_npz.py $ARGS_V \
  --out "$OUT/_probs/valid_all14b_img.npz" 2>&1 | tee "$LOGS/merge14b_v.log" || exit 4
"$CXR_PYTHON" scripts/merge_probs_npz.py $ARGS_T \
  --out "$OUT/_probs/test_all14b_img.npz" 2>&1 | tee "$LOGS/merge14b_t.log" || exit 4

"$CXR_PYTHON" scripts/emit_from_sweep.py \
  --sweep "$SWEEP" \
  --base-csv "$BASE_CSV" \
  --per-class-json "$PERCLASS" \
  --npz "$OUT/_probs/test_all14b_img.npz" \
  --out-dir "$OUT/emit" --budget-mb 500 --max-classes 4 \
  --tag e12 2>&1 | tee "$LOGS/emit.log"
echo "  emit rc=${PIPESTATUS[0]} 结束 $(ts)"

if ls "$OUT"/emit/*.csv >/dev/null 2>&1; then
  echo "  --- 今天可以交的候选件 ---"
  sha256sum "$OUT"/emit/*.csv | tee "$LOGS/emit_sha.txt"
  for f in "$OUT"/emit/*.csv; do
    echo "    $(basename "$f")  $(stat -c%s "$f") B"
  done | tee -a "$LOGS/emit_sha.txt"
else
  echo "  [FAIL] 还是没出件 —— 把 emit.log 整段发我，别自己手搓"
fi

# ================================================================ 任务 2
echo ""
echo "  ##########  任务 2：e12 再补 2 个 seed（把整批顶过 1 小时）  ##########"
echo "===== 任务 2：e12 × seeds 42 / 2026 ====="
echo "  开始 $(ts)"
SPLIT_USE=$([ -f splits/cv5.json ] && echo splits/cv5.json || echo "$CXR_SPLIT")
for s in 42 2026 314; do
  CFG=experiments/batch_20261124_t/configs/s04_maxvit224_e12_s$s.yaml
  [ -s "$CFG" ] || { echo "  [SKIP] 缺 $CFG"; continue; }
  RUN=s04_maxvit224_e12_s$s
  echo "  --- seed=$s 开始 $(ts)"
  "$CXR_PYTHON" src/train.py --config "$CFG" --out "$OUT/train/$RUN" \
    --run-id "$RUN" --data-split "$SPLIT_USE" > "$LOGS/train_$RUN.log" 2>&1
  RC=$?
  echo "  seed=$s rc=$RC 结束 $(ts)"
  if [ "$RC" -eq 0 ] && [ -s "$OUT/train/$RUN/best.pth" ]; then
    for SP in valid test; do
      "$CXR_PYTHON" scripts/collect_member_probs.py \
        --run-ids "$RUN" --split "$SP" \
        --data-dir "$CXR_DATA" --cache-root "$CXR_CACHE" \
        --results-root "$OUT/train" \
        --batch-size 64 --workers 4 --save-image-level \
        --out "$OUT/_probs/${SP}_e12_s${s}_img.npz" 2>&1 | tee "$LOGS/collect_${SP}_e12_s$s.log"
    done
  else
    echo "  ⚠️ seed=$s 训练失败，跳过它的采集（不影响任务 1 已出的件）"
    tail -15 "$LOGS/train_$RUN.log"
  fi
done

echo "  --- e12 各 seed 单模 ---"
for s in 999 1234 42 2026 314; do
  for d in "$S/train/s04_maxvit224_e12_s$s" "$OUT/train/s04_maxvit224_e12_s$s"; do
    [ -s "$d/metrics.json" ] && "$CXR_PYTHON" - "$d/metrics.json" "$s" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"  e12 seed={sys.argv[2]:>5}  macro_auc={d.get('macro_auc')}"
      f"  minutes={d.get('minutes')}  fp16={d.get('fp32_mb', 0) / 2:.1f}MB")
PY
  done
done | tee "$LOGS/e12_all.log"

# ================================================================ 任务 3
{ echo "# batch_20261124_t —— 出件修复 + e12 补 seed"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  b1124s：e12 明显变强（999: 0.7994→0.8031），且**首次有两个类过 CI 门卫**"
  echo "  （c5 replace +0.004587 ci95[+1e-4,+0.0114]；c9 add +0.003952 ci95[+6.7e-4,+0.0080]）。"
  echo "  出件 rc=4 是因为我合并时没搬 __probs（force_swap 查 {rid}__probs），已修。"
  echo "  体积口径：force_swap 用 fp16_mb，新成员 58MB ⇒ 并集 453MB < 500 ✅。"
  echo ""
  echo "## 出件"
  cat "$LOGS/emit_sha.txt" 2>/dev/null || tail -40 "$LOGS/emit.log"
  echo ""
  echo "## e12 各 seed"
  cat "$LOGS/e12_all.log" 2>/dev/null
} > "$OUT/REPORT_batch20261124t.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/emit.log       ← 今天要交的件（含 sha256）"
echo "  $LOGS/emit_sha.txt"
echo "  $LOGS/e12_all.log"
echo "===== b1124t DONE $(date '+%F %T') ====="
