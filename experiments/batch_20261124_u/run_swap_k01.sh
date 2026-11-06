#!/bin/bash
# batch_20261124_u —— 今天的提交件：k01 → 多seed平均的 MaxViT（e12）
#
# ⏱ 任务 1（出件）3–6 分钟，**今天交的就是它**；任务 2 是 e12 再补 3 个 seed（约 70 分钟），
#    用来把 s04ens 做到 8 seed 平均，并把整批顶过 1 小时。时限 2:30:00。
#
# ============================ 上一批为什么还是没出件 ============================
#
# b1124t：任务 1 走到 force_swap 又被体积门卫拦下：
#     部署并集 8 成员 / 并集 537.12 MB（上限 500.0）→ FAIL
# 这不是我上次以为的"键名问题"（__probs 已修好，成员这次找到了），是**真实体积**：
#
#   现有 7 成员（fp16_mb，force_swap 的口径）：
#     k01 53.08 + t02 38.51 + w02 167.04 + g04 34.55 + i05 38.51 + k04 94.34 + m02 53.08
#     = **479.11 MB**  ← 只剩 21 MB 余量
#   s04_e12 每个 fp16 = 58.0 MB
#   单类替换 c5: k01 仍留在 c1/c3/c10 ⇒ 并集 479.11 + 58.0 = **537.12 MB** ❌（日志实测正是 537.12）
#   全局换掉 k01 ⇒ 479.11 − 53.08 + 58.0 = **484.03 MB** ✅
#
# 所以：**500MB 只剩 21MB，任何新成员都加不进去，只能在"换"的形态下做。**
#
# ============================ 这一批的做法 ============================
#
#   任务 1  ① 把已有 5 个 e12 seed（999/1234/42/2026/314，单模 0.7958~0.8031）
#             平均成一个成员 **s04ens**（seed 运气被平均掉，这本来就是 seed 方差该被消掉的地方）
#           ② 用新工具 ops/member_replace_eval.py 算「k01 → s04ens」在
#             c1/c3/c5/c10 **每一个**类上的 Δ 与 CI，以及 macro Δ
#           ③ 只有 **Δ 总和 ≥ 0** 才调 force_swap `--replace k01=s04ens`
#             （成员级替换 ⇒ 并集 484.03 MB，过门卫），出件并核对 sha256
#
#   任务 2  e12 再补 3 个 seed（7 / 77 / 123），约 70 分钟 → 之后 s04ens 可做到 8 seed 平均。
#           顺带把整批顶过 1 小时。
#
# 为什么换 k01 而不是别人
#   k01_convnext_t 的单模 valid AUC **0.791569，是全池最低**；c5 的逐类 sweep 也正好
#   指向「replace k01 → s04_e12_s999 Δ+0.004587 ci95[+1e-4,+0.0114]」（首次下界>0）。
#   s04ens 的 e12 单模 0.7958~0.8031，平均后应高于 k01。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=2:30:00 \
#     --wrap="bash experiments/batch_20261124_u/run_swap_k01.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE=$HOME/projects/cxr-cache
export CXR_CACHE_224=$HOME/projects/cxr-cache/v1_224
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_u
LOGS=$OUT/logs
R=results/batch_20261124_r
S=results/batch_20261124_s
T=results/batch_20261124_t
mkdir -p "$LOGS" "$OUT/train" "$OUT/_probs" "$OUT/emit"

PERCLASS=ops/perclass_w02.json
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
BASE_CSV="11.03作业/提交_20261104/submission.csv"
BASE_SHA_LF=20fb29f4005eb385fbaa4c844fd1001f648966b1a42f85ff3006bcb4d48e023b
OLD=k01_convnext_t_320_e25_s7_full
NEW=s04ens_maxvit224_e12

ts () { date '+%H:%M:%S'; }

echo "===== b1124u SWAP k01 -> s04ens (today's submission) ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置门卫 ====="
for f in scripts/avg_members_npz.py ops/member_replace_eval.py ops/force_swap.py \
         "$PERCLASS" "$VALID_LABELS" "$BASE_CSV"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
V_IN=""
T_IN=""
for d in "$S/_probs" "$T/_probs"; do :; done
# valid / test 各 5 个 e12 seed（999/1234 在 batch_s，42/2026/314 在 batch_t）
for s in 999 1234; do
  V_IN="$V_IN --in $S/_probs/valid_e12_s${s}_img.npz"
  T_IN="$T_IN --in $S/_probs/test_e12_s${s}_img.npz"
done
for s in 42 2026 314; do
  V_IN="$V_IN --in $T/_probs/valid_e12_s${s}_img.npz"
  T_IN="$T_IN --in $T/_probs/test_e12_s${s}_img.npz"
done
for p in $S/_probs/valid_e12_s999_img.npz $T/_probs/valid_e12_s314_img.npz \
         "$R/_probs/valid_all12_img.npz" "$R/_probs/test_all12_img.npz"; do
  [ -s "$p" ] || { echo "[FAIL] 缺 $p（上游批次被清了吗）"; exit 4; }
done
echo "  [OK] 5 个 e12 seed 的 valid/test npz 都在"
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
echo "  ##########  任务 1：今天出件（3–6 分钟）  ##########"
echo "===== 任务 1a：5 个 e12 seed 平均成 $NEW ====="
echo "  开始 $(ts)"
"$CXR_PYTHON" scripts/avg_members_npz.py $V_IN --new "$NEW" \
  --out "$OUT/_probs/valid_ens_img.npz" 2>&1 | tee "$LOGS/avg_v.log" || exit 4
"$CXR_PYTHON" scripts/avg_members_npz.py $T_IN --new "$NEW" \
  --out "$OUT/_probs/test_ens_img.npz" 2>&1 | tee "$LOGS/avg_t.log" || exit 4

echo ""
echo "===== 任务 1b：k01 → $NEW 在每一个类上的 Δ ====="
"$CXR_PYTHON" ops/member_replace_eval.py \
  --npz "$R/_probs/valid_all12_img.npz" "$OUT/_probs/valid_ens_img.npz" \
  --per-class-json "$PERCLASS" --labels-csv "$VALID_LABELS" \
  --old "$OLD" --new "$NEW" --bootstrap 400 \
  --out-json "$OUT/replace_eval.json" 2>&1 | tee "$LOGS/replace_eval.log"
EVAL_RC=${PIPESTATUS[0]}
echo "  replace_eval rc=$EVAL_RC 结束 $(ts)"

if [ "$EVAL_RC" -ne 0 ]; then
  echo "  ❌ 逐类 Δ 总和为负 ⇒ 不能全局换 k01。**今天不出这份件**，把 replace_eval.log 发我"
else
  echo ""
  echo "===== 任务 1c：出件（成员级 --replace，并集 484 MB）====="
  # test 侧池子：12 成员（含 k01）+ s04ens
  "$CXR_PYTHON" scripts/merge_probs_npz.py \
    --in "$R/_probs/test_all12_img.npz" --in "$OUT/_probs/test_ens_img.npz" \
    --out "$OUT/_probs/test_swap_img.npz" 2>&1 | tee "$LOGS/merge_swap.log" || exit 4
  "$CXR_PYTHON" ops/force_swap.py \
    --base-csv "$BASE_CSV" \
    --per-class-json "$PERCLASS" \
    --npz "$OUT/_probs/test_swap_img.npz" \
    --replace "$OLD=$NEW" \
    --budget-mb 500 \
    --out "$OUT/emit/swap_k01_to_s04ens.csv" 2>&1 | tee "$LOGS/emit.log"
  RC=${PIPESTATUS[0]}
  echo "  force_swap rc=$RC 结束 $(ts)"
  if [ "$RC" -eq 0 ] && [ -s "$OUT/emit/swap_k01_to_s04ens.csv" ]; then
    echo "  --- 今天可交的件 ---"
    sha256sum "$OUT/emit/swap_k01_to_s04ens.csv" | tee "$LOGS/emit_sha.txt"
    stat -c'    %n  %s B' "$OUT/emit/swap_k01_to_s04ens.csv" | tee -a "$LOGS/emit_sha.txt"
  else
    echo "  [FAIL] 还是没出件 —— 把 emit.log 整段发我，别手搓"
  fi
fi

# ================================================================ 任务 2
echo ""
echo "  ##########  任务 2：e12 再补 3 个 seed（约 70 分钟，顶过 1 小时）  ##########"
echo "  开始 $(ts)"
SPLIT_USE=$([ -f splits/cv5.json ] && echo splits/cv5.json || echo "$CXR_SPLIT")
for s in 7 77 123; do
  CFG=experiments/batch_20261124_u/configs/s04_maxvit224_e12_s$s.yaml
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
    echo "  ⚠️ seed=$s 失败，跳过采集（不影响任务 1 已出的件）"
    tail -15 "$LOGS/train_$RUN.log"
  fi
done

# ================================================================ 任务 3
{ echo "# batch_20261124_u —— 换掉 k01（换族的 e12 多 seed 平均）"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  b1124t 出件被 500MB 并集门卫拦下（537.12 > 500）：7 成员 fp16 已占 479.11MB，"
  echo "  只剩 21MB。单类替换不减少并集，只能全局换掉某成员。"
  echo "  k01 单模 0.791569 是全池最低；c5 的 sweep 首次给出下界>0 的 Δ(+0.004587)。"
  echo ""
  echo "## 换 k01 → s04ens 的逐类 Δ"
  tail -20 "$LOGS/replace_eval.log" 2>/dev/null
  echo ""
  echo "## 出件"
  cat "$LOGS/emit_sha.txt" 2>/dev/null || tail -25 "$LOGS/emit.log" 2>/dev/null
} > "$OUT/REPORT_batch20261124u.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/avg_v.log / avg_t.log   ← 平均出来的成员体积"
echo "  $LOGS/replace_eval.log        ← 逐类 Δ + CI + 判定（最重要）"
echo "  $LOGS/emit.log + $LOGS/emit_sha.txt  ← 今天要交的件"
echo "===== b1124u DONE $(date '+%F %T') ====="
