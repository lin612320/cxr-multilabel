#!/bin/bash
# batch_20261121_b —— 长训练 + 强增强 + EMA：把配方基座换掉
#
# 为什么这一批和前面十轮不是一个性质（这轮的核心论点）：
#   前面十轮里有四条是关于「增强 / 长训练 / 容量」的，而它们**全部是在
#   epochs: 6 这个配方上测的**：
#       RRC + cutout            −0.0033
#       mixup                   负，且 e10 比 e6 更差
#       convnext_large e12      −0.0048（掉到 0.7884）
#       convnext_base@384 e8    比 e6 低
#   短训练下加正则 = 单位步数里有效信息更少，掉分是必然的、与增强好坏无关；
#   而没有正则的裸延长必然过拟合。所以那四条结论站在同一个错误基座上。
#
#   更直接的证据：train.py:1541 的 lr_lambda 是 warmup + 半余弦，而 e6 配置里
#   warmup_epochs=1 —— **17% 的预算花在爬坡，真正衰减周期只剩 5 轮**。
#   等于我们所有实验都没跑过一条完整的 cosine。
#
# 这一批：epochs 24 / warmup 2 / hflip+RRC+cutout / EMA 0.999，
# 架构、分辨率、数据、seed 口径全部与 c00 一致，只换配方。
#
# 三份：
#   p01 convnext_base e24 s42   hflip + rrc 0.7~1.0 + cutout 0.5@0.15 + EMA
#   p02 同 p01，seed 7          （1113a 的 +0.12 就是 seed 42→7 换出来的，
#                                配方站住之后要立刻有第二个 seed 可用）
#   p03 更狠的增强 rrc 0.5~1.0 + cutout 0.7@0.20，seed 2024
#       （用来判断 24 轮 + 这套增强处在过拟合侧还是欠拟合侧）
#
# 判据写死：单模 **≥ 0.8200**（c00 = 0.810949）。
#   < 0.815 → 「欠训练是主因」被否，0.028 的差距在别处，训练侧到此为止
#   0.815~0.820 → 方向对但幅度不够传导到线上
#   ≥ 0.820 → 配方成立，进池重搜
#
# 出 CSV 用 --force-csv：判据没过也出一份（就是现方案的精确重算），
# 保证这一轮跑完手上一定有可交文件 —— 这是 20261120_b 那轮的教训。
#
# 时间：e24@320 约 48~52 分钟/份，三份串行 + collect + 重搜 ≈ 2 小时 45 分。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=4:00:00 \
#     --wrap="bash experiments/batch_20261121_b/run_long.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261121_b
LOGS=$OUT/logs
SCRATCH=$OUT/_scratch
mkdir -p "$LOGS" "$SCRATCH"

PADLIST=experiments/batch_20261109_a/ensemble_members.txt
BASE_JSON=results/batch_20261118_a/_mb500_tta/pick_report.json
CONFIGS=experiments/batch_20261121_b/configs
RUNS="p01 p02 p03"
PASS_AUC=0.8200      # 单模判据（c00 = 0.810949）
BASE7="g04_densenet201_320_e10_s42_full
i05_efficientnetv2s_full_e6_grouped_hflip_s7
k01_convnext_t_320_e25_s7_full
k04_convnext_s_320_e25_s42_full
m02_convnext_t_ssl_320_e10_s42_full
t02_efficientnetv2s_full_e8_grouped_hflip_s7
w01_convnextbase_full_e10_grouped_hflip_s42"

echo "===== b1121b LONG $(date '+%F %T') ====="
echo "host=$(hostname) pwd=$PWD"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-<无>}"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：环境与前置 ====="
nvidia-smi -L 2>/dev/null | grep -q '^GPU' || { echo "[FAIL] 无 GPU，必须 sbatch"; exit 4; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
df -h /home/scc/pb24010438/projects | tail -1 || true

echo ""
echo "--- 缓存 ---"
"$CXR_PYTHON" ops/check_cache.py "$CXR_CACHE_320" --expect-size 320 2>&1 | tee "$LOGS/check_cache.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[FAIL] 缓存校验没过"; exit 4; }

echo ""
echo "--- git ---"
git fetch origin || echo "[WARN] fetch rc=$?"
git checkout main || echo "[WARN] checkout rc=$?"
git pull --ff-only || echo "[WARN] pull rc=$?"
echo "HEAD=$(git rev-parse HEAD)"
# 这一批完全靠 config 里的配方键生效。任何一项不支持 = 静默跑成 e6 或没有增强，
# 而 metrics 照样写出一个 0.80x，看起来完全正常。所以逐项验代码支持：
for pat in 'warmup_epochs' 'ema_decay' 'rrc_min' 'cutout_scale' 'lr_lambda'; do
  grep -qF -- "$pat" src/train.py || { echo "[FAIL] train.py 缺 $pat"; exit 4; }
done
grep -qF 'np.cos(np.pi' src/train.py || { echo "[FAIL] train.py 里没有 cosine 调度"; exit 4; }
echo "[OK] train.py 支持 warmup / cosine / ema / rrc / cutout"
grep -qF -- '--force-csv' scripts/fuse_search.py || { echo "[FAIL] fuse_search.py 缺 --force-csv"; exit 4; }
echo "[OK] fuse_search.py 支持 --force-csv（保证本轮一定有可交文件）"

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
echo "--- 三份 config：配方必须真的写进去 ---"
for r in $RUNS; do
  CFG=$(ls "$CONFIGS"/${r}_*.yaml 2>/dev/null | head -1)
  [ -s "$CFG" ] || { echo "[FAIL] 缺 $r 的 config"; exit 4; }
  # epochs 必须 24（不是 6），warmup 2，EMA 非 0，RRC/cutout 非 0
  grep -qxF 'epochs: 24' "$CFG" || { echo "  [FAIL] $r 的 epochs 不是 24"; exit 4; }
  grep -qxF 'warmup_epochs: 2' "$CFG" || { echo "  [FAIL] $r 的 warmup 不是 2"; exit 4; }
  grep -qxF 'ema_decay: 0.999' "$CFG" || { echo "  [FAIL] $r 没开 EMA"; exit 4; }
  grep -qE '^rrc_min: 0\.[0-9]+$' "$CFG" || { echo "  [FAIL] $r 没开 RRC"; exit 4; }
  grep -qE '^cutout: 0\.[0-9]+$' "$CFG" || { echo "  [FAIL] $r 没开 cutout"; exit 4; }
  grep -qxF 'size: 320' "$CFG" || { echo "  [FAIL] $r 的 size 不是 320"; exit 4; }
  echo "  [OK] $r  e24/warmup2/EMA/RRC/cutout 全在"
done

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：训 p01~p03（e24，串行单卡，约 2.5 小时）====="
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
  # 配方必须真的生效 —— 日志里有这行才算
  grep -qF '训练增广' "$LOGS/train_$r.log" \
    && echo "    [OK] $(grep -F '训练增广' "$LOGS/train_$r.log" | head -1 | sed 's/^ *//')" \
    || echo "    [FAIL] 日志里没有「训练增广」，增强没生效"
  grep -qF 'EMA' "$LOGS/train_$r.log" \
    && echo "    [OK] EMA 已开" || echo "    [WARN] 日志里没看到 EMA"
done

TRAIN_OK=""
for r in $RUNS; do
  D=${DIRS[$r]}
  TAG=$(basename "$D")
  if [ -s "$D/metrics.json" ] && [ -s "$D/best.pth" ]; then
    TRAIN_OK="$TRAIN_OK $TAG"
  else
    echo "[FAIL] $TAG 没落盘"
    tail -25 "$LOGS/train_$r.log" || true
  fi
done
echo "落盘的：[$TRAIN_OK ]"
[ -n "$TRAIN_OK" ] || { echo "[FAIL] 三份全没落盘"; exit 4; }

echo ""
echo "--- 单模 macro_auc（c00 = 0.810949，判据 ≥ $PASS_AUC）---"
"$CXR_PYTHON" - "$OUT" "$PASS_AUC" <<'PY'
import glob, json, sys
from pathlib import Path
out, thr = Path(sys.argv[1]), float(sys.argv[2])
base = 0.810949
rows = []
for d in sorted(out.glob("p0[1-3]_*")):
    p = d / "metrics.json"
    if not p.is_file():
        continue
    m = json.loads(p.read_text(encoding="utf-8"))
    rows.append((d.name, m.get("macro_auc"), m.get("minutes"), m.get("epochs")))
ok = []
for name, a, mins, eps in rows:
    if a is None:
        print(f"  {name:<44} macro_auc 缺失")
        continue
    mark = "✅" if a >= thr else ("~" if a >= 0.815 else "❌")
    print(f"  {name:<44} {a:.6f}  Δ vs c00={a-base:+.6f}  e{eps} {mins}min  {mark}")
    if a >= thr:
        ok.append(name)
print()
if ok:
    print(f"  ★ 配方成立：{len(ok)} 份单模 ≥ {thr}")
elif any(r[1] and r[1] >= 0.815 for r in rows):
    print("  ~ 方向对但幅度不够（0.815~阈值之间），传导不到线上")
else:
    print("  ❌ 「欠训练是主因」被否 —— 单模连 0.815 都没到，")
    print("     0.028 的差距不在配方，训练侧到此为止")
PY

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：collect ====="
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

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：merge + 定点替换（7 底座 + 1 新成员，2^8=256 池）====="
cat > "$SCRATCH/merge_npz.py" <<'PY'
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
assert not missing, f"底座缺 {missing}"
print(f"  [OK] 底座 7 成员齐")
PY
[ "$?" -eq 0 ] || { echo "[FAIL] 底座不完整"; exit 4; }

# 所有候选池都跑；不管 adopted 与否都用 --force-csv 出一份，最后按 gain 选最好的
BEST_CSV=""; BEST_GAIN=""; BEST_TAG=""; BEST_ADOPT=0
for t in $TRAIN_OK; do
  echo ""
  echo "  --- 池 = 7 底座 + $t ---"
  printf '%s\n' "$BASE7" "$t" > "$SCRATCH/pool_$t.txt"
  D=$OUT/_fuse_$t
  mkdir -p "$D"
  "$CXR_PYTHON" scripts/fuse_search.py \
    --valid-npz "$OUT/_probs_all/valid_all.npz" \
    --test-npz  "$OUT/_probs_all/test_all.npz" \
    --run-ids-file "$SCRATCH/pool_$t.txt" \
    --data-dir "$CXR_DATA" --out-dir "$D" \
    --budget-mb 500 --ops prob --min-gain 0 \
    --baseline-json "$BASE_JSON" --emit-csv --force-csv 2>&1 | tee "$LOGS/fuse_$t.log"
  RC=${PIPESTATUS[0]}
  echo "  fuse[$t] rc=$RC"
  [ "$RC" -eq 0 ] || { echo "  [WARN] 跳过"; continue; }
  [ -f "$D/submission_best.csv" ] || { echo "  [WARN] 没出 CSV，跳过"; continue; }
  GAIN=$("$CXR_PYTHON" -c "import json;print(f\"{json.load(open('$D/fuse_report.json',encoding='utf-8'))['gain_full']:.6f}\")")
  UN=$("$CXR_PYTHON" -c "import json;d=json.load(open('$D/fuse_report.json',encoding='utf-8'));print('YES' if '$t' in d['perclass']['union_members'] else 'NO')")
  AD=$("$CXR_PYTHON" -c "import json;print(1 if json.load(open('$D/fuse_report.json',encoding='utf-8'))['adopted'] else 0)")
  echo "  gain=$GAIN  used_new=$UN  adopted=$AD"
  if [ -z "$BEST_GAIN" ] || "$CXR_PYTHON" -c "import sys;sys.exit(0 if float('$GAIN')>float('$BEST_GAIN') else 1)"; then
    BEST_GAIN=$GAIN; BEST_CSV=$D/submission_best.csv; BEST_TAG=$t; BEST_ADOPT=$AD
  fi
done

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：结论 ====="
if [ -z "$BEST_CSV" ]; then
  echo "[FAIL] 连兜底 CSV 都没出来 —— 这不是「没涨分」，是脚本坏了，原样回传日志"
  exit 4
fi
echo "选定 $BEST_TAG  gain=$BEST_GAIN  adopted=$BEST_ADOPT"
cp -f "$BEST_CSV" "$OUT/submission_long.csv"
cp -f "$(dirname "$BEST_CSV")/fuse_report.json" "$OUT/fuse_report_chosen.json"
echo "$BEST_TAG gain=$BEST_GAIN adopted=$BEST_ADOPT" > "$OUT/why.txt"

"$CXR_PYTHON" - "$OUT/submission_long.csv" <<'PY' 2>&1 | tee "$LOGS/csv.log"
import csv, hashlib, sys
from pathlib import Path
p = Path(sys.argv[1]); raw = p.read_bytes()
rows = list(csv.reader(p.open(encoding="utf-8")))
study, per = [], {}
for r in rows[1:]:
    sid = r[1]
    if sid not in per:
        study.append(sid); per[sid] = 0
    per[sid] += 1
print("sha256", hashlib.sha256(raw).hexdigest())
print("bytes", len(raw), "lines", len(rows), "studies", len(study))
assert rows[0] == ["Subject_id", "Study_id", "Predict_class", "Probability"]
assert len(rows) == 14141 and len(study) == 1414
assert all(v == 10 for v in per.values())
probs = [float(r[3]) for r in rows[1:]]
assert all(0.0 <= x <= 1.0 for x in probs)
print(f" 概率 min={min(probs):.6f} max={max(probs):.6f}")
print(" CSV_OK")
PY
[ "$?" -eq 0 ] || { echo "[FAIL] CSV 校验不通过"; exit 4; }

echo ""
echo "如果 adopted=$BEST_ADOPT："
if [ "$BEST_ADOPT" = "1" ]; then
  echo "  → 判据过了，这份是新方案，值得交。"
else
  echo "  → 判据没过，这份是现方案的精确重算（不预期涨分），但**有文件可交**。"
fi
sha256sum "$OUT/submission_long.csv"
wc -c "$OUT/submission_long.csv"
echo ""
echo "===== 回传清单 ====="
echo "  $LOGS/train_p01.log ~ train_p03.log"
echo "  $LOGS/collect_valid.log  $LOGS/collect_test.log"
echo "  $LOGS/fuse_p0*.log"
echo "  $OUT/fuse_report_chosen.json"
echo "  三份 metrics.json"
echo "  $OUT/submission_long.csv"
echo "===== b1121b LONG DONE $(date '+%F %T') ====="
