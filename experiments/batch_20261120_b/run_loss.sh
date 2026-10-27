#!/bin/bash
# batch_20261120_b —— 换 loss 函数（ASL / LDAM），现有 15 个成员全是 bce
#
# 为什么这条轴和前面九条不一样（这是本轮的核心论点）：
#   前面九条全都在官方 valid 的 859 个 study 上做**选择**。而三个相隔很远的
#   搜索批，out-of-fold 惩罚分别是：
#       stacking      −0.01305
#       融合算子      −0.01355
#       训练期 384    −0.01414
#   三个完全不同的操作，惩罚一致落在 −0.013~−0.014 —— 这是「在同一批 859
#   study 上做任何选择」的固定偏差，不是方案本身的问题。所以 0.001 量级的
#   真实增益必然被它吃掉。
#   loss 函数不需要选择：只换训练目标，推理输出直接进现有 7 成员逐类表，
#   融合方式一个字节都不动。**零搜索 = 零选择偏差。**
#
# 为什么是这两个 loss：
#   数据极端不平衡（c1 在 859 study 里只有 24 个正例 = 2.8%，c8 的 AUC 长期
#   最低 0.7307）。ASL 压负样本端的梯度，LDAM 给稀有类加 margin —— 两种不同
#   的机制救同一批稀有类。代码在 src/train.py 里已经齐了（AsymmetricLoss /
#   MultiLabelLoss / compute_ldam_margins），一次都没跑过。
#
# 五份（对照组都是 convnext_base@320 e6 s42 loss=bce = 0.810949）：
#   l01 asl(γ⁻4, clip.05) base e6   ← 只差 loss 一行，最干净的净效应
#   l02 asl(γ⁻4, clip.05) base e10  ← ASL 收敛慢，6 轮够不够
#   l03 ldam(max_m.5)     base e6   ← 另一种机制
#   l04 asl(γ⁻2, 无 clip)  base e6   ← 「压得狠」帮了还是害了
#   l05 asl(γ⁻4, clip.05) tiny e20  ← 小模型是否同样受益
#
# 出 CSV 的方式：**不做组合搜索**。对每个新成员单独构造「现方案 7 成员 + 这 1 个」
# 的池（8 成员、2^8=256 池），精确枚举。现方案 479.11MB 已经占 96%，再加一个
# 必然超 500，所以枚举自然只选 7 个 —— 等价于「定点替换一个成员」。
# 搜索空间从 2^18（26 万）压到 2^8（256），小两个数量级，选择偏差随之大幅下降。
#
# 时间：五份串行约 65~75 分钟 + collect 8 分钟 + 5 次小搜索约 2 分钟 ≈ 85 分钟。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=4:00:00 \
#     --wrap="bash experiments/batch_20261120_b/run_loss.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261120_b
LOGS=$OUT/logs
SCRATCH=$OUT/_scratch
mkdir -p "$LOGS" "$SCRATCH"

PADLIST=experiments/batch_20261109_a/ensemble_members.txt
BASE_JSON=results/batch_20261118_a/_mb500_tta/pick_report.json
CONFIGS=experiments/batch_20261120_b/configs
RUNS="l01 l02 l03 l04 l05"
# 现方案 7 成员（118a pick_report 的 perclass.union_members），定点替换的底座
BASE7="g04_densenet201_320_e10_s42_full
i05_efficientnetv2s_full_e6_grouped_hflip_s7
k01_convnext_t_320_e25_s7_full
k04_convnext_s_320_e25_s42_full
m02_convnext_t_ssl_320_e10_s42_full
t02_efficientnetv2s_full_e8_grouped_hflip_s7
w01_convnextbase_full_e10_grouped_hflip_s42"

echo "===== b1120b LOSS $(date '+%F %T') ====="
echo "host=$(hostname) pwd=$PWD"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-<无>}"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：环境与前置 ====="
if nvidia-smi -L 2>/dev/null | grep -q '^GPU'; then
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
else
  echo "[FAIL] 当前节点没有 GPU —— 必须 sbatch 提交"
  exit 4
fi
df -h /home/scc/pb24010438/projects | tail -1 || true

echo ""
echo "--- 缓存（按内容验，离线脚本已本地测过全部失败路径）---"
"$CXR_PYTHON" ops/check_cache.py "$CXR_CACHE_320" --expect-size 320 2>&1 | tee "$LOGS/check_cache.log"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "[FAIL] v1_320 缓存校验没过"; exit 4; fi

echo ""
echo "--- git ---"
git fetch origin || echo "[WARN] fetch rc=$?"
git checkout main || echo "[WARN] checkout rc=$?"
git pull --ff-only || echo "[WARN] pull rc=$?"
echo "HEAD=$(git rev-parse HEAD)"
for pat in 'dense[order] = obs.cumsum()' '--min-gain' '--ops'; do
  grep -qF -- "$pat" scripts/fuse_search.py || { echo "[FAIL] fuse_search.py 缺 $pat"; exit 4; }
done
echo "[OK] fuse_search.py 三项特性齐"
# loss 分支必须真的在（否则五份 config 会被静默当成 bce 跑）
for pat in 'loss_name == "asl"' 'loss_name in ("ldam", "bce_w")' 'class AsymmetricLoss'; do
  grep -qF -- "$pat" src/train.py || { echo "[FAIL] src/train.py 缺 $pat，loss 分支不完整"; exit 4; }
done
echo "[OK] train.py 的 asl / ldam 分支都在"

echo ""
echo "--- split ---"
if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
SPLIT_MD5=$(md5sum "$SPLIT" | awk '{print $1}')
echo "split=$SPLIT md5=$SPLIT_MD5"
[ "$SPLIT_MD5" = "bb6f3d283154c2aee6cf898dd9db33cd" ] || { echo "[FAIL] split md5 不符"; exit 4; }

echo ""
echo "--- 落盘门卫 ---"
for f in results/batch_20261110_a/_probs15/valid_probs15.npz \
         results/batch_20261110_a/_probs15/test_probs15.npz \
         "$PADLIST"; do
  [ -s "$f" ] && echo "[OK] $f" || { echo "[FAIL] 缺 $f"; exit 4; }
done
[ -s "$BASE_JSON" ] && echo "[OK] 对照 $BASE_JSON" || { echo "[FAIL] 缺 $BASE_JSON"; exit 4; }

echo ""
echo "--- 五份 config：锚定 loss 行，不许被静默当成 bce ---"
for r in $RUNS; do
  CFG=$(ls "$CONFIGS"/${r}_*.yaml 2>/dev/null | head -1)
  [ -s "$CFG" ] || { echo "[FAIL] 缺 $r 的 config"; exit 4; }
  LOSS=$(grep -E '^loss: ' "$CFG" | head -1 | sed 's/^loss: *//')
  case "$LOSS" in
    asl)
      grep -qxF 'asl_gamma_neg: 4.0' "$CFG" || grep -qxF 'asl_gamma_neg: 2.0' "$CFG" \
        || { echo "[FAIL] $r 标了 asl 但没有 asl_gamma_neg"; exit 4; }
      sleep 0 ;;
    ldam)
      grep -qxF 'ldam_max_m: 0.5' "$CFG" || { echo "[FAIL] $r 标了 ldam 但没有 ldam_max_m"; exit 4; } ;;
    bce) echo "[FAIL] $r 还是 bce，这不是本批的目的"; exit 4 ;;
    *) echo "[FAIL] $r 的 loss=$LOSS 不认识"; exit 4 ;;
  esac
  if grep -qxF 'size: 320' "$CFG"; then :; else echo "[FAIL] $r 的 size 不是 320"; exit 4; fi
  echo "  [OK] $r  loss=$LOSS"
done

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：训 l01~l05（串行单卡）====="
declare -A DIRS
for r in $RUNS; do
  CFG=$(ls "$CONFIGS"/${r}_*.yaml | head -1)
  TAG=$(basename "$CFG" .yaml)
  DIRS[$r]=$OUT/$TAG
  echo "  --- $TAG 开始 $(date '+%T') ---"
  "$CXR_PYTHON" src/train.py \
    --config "$CFG" --out "${DIRS[$r]}" --run-id "$TAG" --data-split "$SPLIT" \
    > "$LOGS/train_$r.log" 2>&1
  echo "  $TAG rc=$? $(date '+%T')"
done

TRAIN_OK=""
for r in $RUNS; do
  D=${DIRS[$r]}
  TAG=$(basename "$D")
  if [ -s "$D/metrics.json" ] && [ -s "$D/best.pth" ]; then
    echo "[OK] $TAG 落盘"
    TRAIN_OK="$TRAIN_OK $TAG"
  else
    echo "[FAIL] $TAG 没有 metrics.json 或 best.pth"
    tail -25 "$LOGS/train_$r.log" || true
  fi
done
echo "落盘的：[$TRAIN_OK ]"
[ -n "$TRAIN_OK" ] || { echo "[FAIL] 五份全没落盘"; exit 4; }

echo ""
echo "--- 单模 macro_auc（对照 c00 convnext_base@320 e6 bce = 0.810949）---"
"$CXR_PYTHON" - "$OUT" <<'PY'
import glob, json, sys
from pathlib import Path
out = Path(sys.argv[1])
base = 0.810949
rows = []
for d in sorted(out.glob("l0[1-5]_*")):
    p = d / "metrics.json"
    if not p.is_file():
        continue
    m = json.loads(p.read_text(encoding="utf-8"))
    a = m.get("macro_auc")
    rows.append((d.name, a, None if a is None else a - base, m.get("minutes")))
for name, a, d, mins in rows:
    print(f"  {name:<44} macro_auc={a}  Δ vs c00={d:+.6f}  {mins} min"
            if a is not None else f"  {name:<44} macro_auc 缺失")
best = max((r for r in rows if r[1] is not None), key=lambda r: r[1], default=None)
if best:
    print(f"\n  最佳：{best[0]}  {best[1]:.6f}  Δ={best[2]:+.6f}")
PY

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：collect（valid + test）====="
mkdir -p "$OUT/_probs_new"
for split in valid test; do
  "$CXR_PYTHON" scripts/collect_member_probs.py --run-ids $TRAIN_OK --split $split \
    --data-dir "$CXR_DATA" --cache-root "$HOME/projects/cxr-cache" \
    --batch-size 32 --workers 4 \
    --out "$OUT/_probs_new/${split}_new.npz" 2>&1 | tee "$LOGS/collect_$split.log"
  echo "collect_$split rc=${PIPESTATUS[0]}"
done
for f in "$OUT/_probs_new/valid_new.npz" "$OUT/_probs_new/test_new.npz"; do
  [ -s "$f" ] && echo "[OK] $f" || { echo "[FAIL] 缺 $f"; exit 4; }
done
grep -E '成功 [0-9]+ / 请求' "$LOGS/collect_valid.log" "$LOGS/collect_test.log" || true

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：merge 成「7 现有 + n 新」池 ====="
cat > "$SCRATCH/merge_npz.py" <<'PY'
"""合并多份 collect 产物。study 顺序必须逐一相同，否则立刻停 ——
顺序一错，概率和标签就对不上，而结果看起来完全正常，是最难查的错。"""
import sys
import numpy as np

out, paths = sys.argv[1], sys.argv[2:]
store, study_ids = {}, None
for p in paths:
    d = np.load(p, allow_pickle=True)
    ids = [str(s) for s in d["study_ids"]]
    if study_ids is None:
        study_ids = ids
    else:
        assert ids == study_ids, f"{p} 的 study 顺序与前面不一致，停下"
    for k in d.files:
        if k.endswith("__probs") or k.endswith("__meta"):
            if k in store:
                raise SystemExit(f"[FAIL] 成员重复：{k[:-7]}")
            store[k] = d[k]
n = len([k for k in store if k.endswith("__probs")])
np.savez_compressed(out, study_ids=np.array(study_ids, dtype=str), **store)
print(f"合并 {n} 个成员 -> {out}")
PY
mkdir -p "$OUT/_probs_all"
"$CXR_PYTHON" "$SCRATCH/merge_npz.py" "$OUT/_probs_all/valid_all.npz" \
  results/batch_20261110_a/_probs15/valid_probs15.npz "$OUT/_probs_new/valid_new.npz"
M1=$?
"$CXR_PYTHON" "$SCRATCH/merge_npz.py" "$OUT/_probs_all/test_all.npz" \
  results/batch_20261110_a/_probs15/test_probs15.npz "$OUT/_probs_new/test_new.npz"
M2=$?
echo "merge rc=$M1/$M2"
[ "$M1" -eq 0 ] && [ "$M2" -eq 0 ] || { echo "[FAIL] merge 失败"; exit 4; }

echo "$BASE7" > "$SCRATCH/base7.txt"
"$CXR_PYTHON" - "$OUT/_probs_all/valid_all.npz" "$SCRATCH/base7.txt" <<'PY'
import sys
from pathlib import Path
import numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
have = set(k[:-len("__probs")] for k in d.files if k.endswith("__probs"))
want = [x.strip() for x in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if x.strip()]
missing = [w for w in want if w not in have]
print(f"现方案 7 成员：npz 里有 {7 - len(missing)}/7 个")
assert not missing, f"现方案成员缺失 {missing}，定点替换的底座不完整"
print("  [OK] 7 个底座成员齐")
PY
B7=$?
[ "$B7" -eq 0 ] || { echo "[FAIL] 现方案底座不完整"; exit 4; }

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：定点替换（每份新成员单独配 7 底座，2^8=256 池）====="
# 不做 2^18 的大组合搜索：现方案 479.11MB 已占 96%，再加一个必然超 500，
# 所以 8 成员池的枚举自然只选 7 个 —— 等价于定点替换掉一个成员。
# 搜索空间小两个数量级，选择偏差随之下降。
BEST_CSV=""
BEST_GAIN=""
BEST_TAG=""
for t in $TRAIN_OK; do
  echo ""
  echo "  --- 池 = 7 底座 + $t ---"
  grep -v pad320 "$PADLIST" | grep -v '^$' > "$SCRATCH/pool_$t.txt"
  # 池里只要 7 底座 + 这 1 个新成员，不要其它历史成员（避免又变成大搜索）
  printf '%s\n' "$BASE7" "$t" > "$SCRATCH/pool_$t.txt"
  wc -l < "$SCRATCH/pool_$t.txt" | xargs echo "  池大小"
  D=$OUT/_fuse_$t
  mkdir -p "$D"
  "$CXR_PYTHON" scripts/fuse_search.py \
    --valid-npz "$OUT/_probs_all/valid_all.npz" \
    --test-npz  "$OUT/_probs_all/test_all.npz" \
    --run-ids-file "$SCRATCH/pool_$t.txt" \
    --data-dir "$CXR_DATA" --out-dir "$D" \
    --budget-mb 500 --ops prob --min-gain 0 \
    --baseline-json "$BASE_JSON" --emit-csv 2>&1 | tee "$LOGS/fuse_$t.log"
  RC=${PIPESTATUS[0]}
  echo "  fuse[$t] rc=$RC"
  if [ "$RC" -ne 0 ]; then echo "  [WARN] $t 的搜索失败，跳过"; continue; fi
  G=$("$CXR_PYTHON" -c "
import json,sys
d=json.load(open('$D/fuse_report.json',encoding='utf-8'))
pc=d['perclass']
adopted=d.get('adopted')
cv=d.get('cv') or {}
print(f\"{d['gain_full']:.6f} {1 if adopted else 0} {1 if cv.get('passed') else 0}\" +
      ' ' + ('USENEW' if '$t' in pc['union_members'] else 'NONEW'))
")
  echo "  gain/adopted/cv/是否用到新成员: $G"
  GAIN=$(echo "$G" | cut -d' ' -f1)
  AD=$(echo "$G" | cut -d' ' -f2)
  CV=$(echo "$G" | cut -d' ' -f3)
  UN=$(echo "$G" | cut -d' ' -f4)
  # 只有「新成员真的被用上 + CV 过 + 有 CSV」才算候选
  if [ "$UN" = "USENEW" ] && [ "$CV" = "1" ] && [ -f "$D/submission_best.csv" ]; then
    if [ -z "$BEST_GAIN" ] || "$CXR_PYTHON" -c "import sys; sys.exit(0 if float('$GAIN')>float('$BEST_GAIN') else 1)"; then
      BEST_GAIN=$GAIN; BEST_CSV=$D/submission_best.csv; BEST_TAG=$t
      echo "  ★ 目前最优：$t  gain=$GAIN"
    fi
  fi
done

# ================================================================ 任务 5
echo ""
echo "===== 任务 5：结论 ====="
if [ -z "$BEST_CSV" ]; then
  echo "adopted=false —— 五份 loss 变体没有一个同时满足「新成员被用上 + CV 过」。"
  echo ""
  echo "这是有效结论，不是跑失败：五份都训了、都 collect 了、5 个池都精确搜了。"
  echo "意味着 ASL / LDAM 在这份数据上没有给出可采信的增益。"
  echo "**不要上传任何东西**，线上 77.63 保持不动。"
  echo ""
  echo "各池的 gain_full 见上面每行；详细报告在 $OUT/_fuse_*/fuse_report.json"
  exit 0
fi

echo "★ 选定 $BEST_TAG  gain_full=$BEST_GAIN"
cp -f "$BEST_CSV" "$OUT/submission_loss.csv"
cp -f "$(dirname "$BEST_CSV")/fuse_report.json" "$OUT/fuse_report_chosen.json"
echo "$BEST_TAG  gain=$BEST_GAIN" > "$OUT/oneshot_why.txt"
"$CXR_PYTHON" - "$OUT/submission_loss.csv" <<'PY' 2>&1 | tee "$LOGS/csv.log"
import csv, hashlib, sys
from pathlib import Path
p = Path(sys.argv[1])
raw = p.read_bytes()
rows = list(csv.reader(p.open(encoding="utf-8")))
study, per = [], {}
for r in rows[1:]:
    sid = r[1]
    if sid not in per:
        study.append(sid); per[sid] = 0
    per[sid] += 1
print("sha256", hashlib.sha256(raw).hexdigest())
print("bytes", len(raw), "lines", len(rows), "studies", len(study))
assert rows[0] == ["Subject_id", "Study_id", "Predict_class", "Probability"], "表头不对"
assert len(rows) == 14141, f"行数 {len(rows)} != 14141"
assert len(study) == 1414, f"study 数 {len(study)} != 1414"
assert all(v == 10 for v in per.values()), "有 study 不是 10 类"
probs = [float(r[3]) for r in rows[1:]]
assert all(0.0 <= x <= 1.0 for x in probs), "概率越界"
print(f" 概率 min={min(probs):.6f} max={max(probs):.6f} mean={sum(probs)/len(probs):.6f}")
print(" CSV_OK")
PY
[ "$?" -eq 0 ] || { echo "[FAIL] CSV 校验不通过"; exit 4; }
echo ""
echo "===== 待上传 ====="
sha256sum "$OUT/submission_loss.csv"
wc -c "$OUT/submission_loss.csv"

echo ""
echo "===== 回传清单 ====="
echo "  $LOGS/train_l01.log ~ train_l05.log"
echo "  $LOGS/collect_valid.log  $LOGS/collect_test.log"
echo "  $LOGS/fuse_l0*.log"
echo "  $OUT/fuse_report_chosen.json"
echo "  五份 metrics.json"
[ -f "$OUT/submission_loss.csv" ] && echo "  $OUT/submission_loss.csv   ← 待上传"
echo "===== b1120b LOSS DONE $(date '+%F %T') ====="
