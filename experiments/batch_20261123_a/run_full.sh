#!/bin/bash
# batch_20261123_a —— **全量数据训练**：把每个成员从 80% 训练数据补到 100%
#
# 打的是全部历史里唯一一个 4/4 同配置对照为正、而我们一直没用的东西：
#
#   `项目历程复盘.md` 第七节：
#     | 2 | 全量数据训练（CV 折 24,283 → 全部 30,344 图） | +0.003 | 4/4 同配置对照为正 |
#
#   而现有 15 个成员的 config 全是 `valid_official: false` + `fold: 0`。
#   `src/dataset.py:460` 写着「valid_official=True：用官方 valid 做验证，
#   训练集用全部 train」—— 反过来说 fold0 模式下训练集只有 cv5 fold0 的
#   train 部分：**24,283 图 / 14,810 study，只有全部的 80%**。
#   每个成员都少看了 6,061 图 / 3,703 study。
#
# 为什么这条不用赌（和前面十来轮的区别）：
#   · 本地能测 —— 全量训练后用官方 valid 859 study 评估，干净口径
#     （官方 valid 全程不参与训练，合规、无泄漏，规则第 2/3 条都没碰）
#   · 有历史对照 —— 4/4 同配置对照为正，不是 2 次运气
#   · 机制直接 —— 多 25% 训练数据，不是换个玄学超参
#
# 五份，每份与底座里对应成员只差 `valid_official` 一行：
#   u01 densenet201    @320 e10 s42    ← g04 的全量版（6/10 类）
#   u02 convnext_small @320 e25 s42    ← k04 的全量版（4/10 类）
#   u03 convnext_t+SSL @320 e10 s42    ← m02 的全量版（4/10 类）
#   u04 convnext_base  @320 e10 s7     ← w02 的全量版（7/10 类，影响面最大）
#   u05 effv2s         @320 e6 s7      ← i05 的全量版（2/10 类，单模最强）
#
# 最重要的门卫：日志里 `train study` 必须是 **18,513**（全量），
# 不是 14,810（fold0）。这一条不过，整批就是白跑 —— 所以放第一位。
#
# 时间：五份合计约 105 分钟 + collect 12 分钟 + 5 次搜索 5 分钟 ≈ 2 小时。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=4:00:00 \
#     --wrap="bash experiments/batch_20261123_a/run_full.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261123_a
LOGS=$OUT/logs
SCRATCH=$OUT/_scratch
mkdir -p "$LOGS" "$SCRATCH"

PADLIST=experiments/batch_20261109_a/ensemble_members.txt
BASE_JSON=results/batch_20261118_a/_mb500_tta/pick_report.json
CONFIGS=experiments/batch_20261123_a/configs
RUNS="u01 u02 u03 u04 u05"
SSL_CKPT=results/ssl/cnx_t_ssl.pth

# 全量训练后的 train study 数（fold0 是 14,810，全量是 18,513）
FULL_STUDY=18513
FOLD0_STUDY=14810

# 底座 = 线上 77.71 那份的成员表（含 w02）
BASE7="g04_densenet201_320_e10_s42_full
i05_efficientnetv2s_full_e6_grouped_hflip_s7
k01_convnext_t_320_e25_s7_full
k04_convnext_s_320_e25_s42_full
m02_convnext_t_ssl_320_e10_s42_full
t02_efficientnetv2s_full_e8_grouped_hflip_s7
w02_convnextbase_full_e10_grouped_hflip_s7"

# 各成员 fold0 口径的单模分，用来判断"全量到底补上了多少"
declare -A REF_AUC=( [u01]=0.7981 [u02]=0.8016 [u03]=0.8020 [u04]=0.8090 [u05]=0.8039 )

echo "===== b1123a FULL $(date '+%F %T') ====="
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
grep -qF -- '--force-csv' scripts/fuse_search.py || { echo "[FAIL] 缺 --force-csv"; exit 4; }
grep -qF 'if valid_official:' src/dataset.py || { echo "[FAIL] dataset.py 里没有 valid_official 分支"; exit 4; }
echo "[OK] fuse_search --force-csv / dataset valid_official 都在"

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
[ -s "$SSL_CKPT" ] && echo "[OK] SSL 权重 $SSL_CKPT" || { echo "[FAIL] 缺 SSL 权重（u03 要用）"; exit 4; }

echo ""
echo "--- 五份 config：valid_official 必须是 true（全量的开关）---"
for r in $RUNS; do
  CFG=$(ls "$CONFIGS"/${r}_*.yaml 2>/dev/null | head -1)
  [ -s "$CFG" ] || { echo "[FAIL] 缺 $r 的 config"; exit 4; }
  grep -qxF 'valid_official: true' "$CFG" \
    || { echo "  [FAIL] $r 的 valid_official 不是 true —— 那就还是 fold0 的 80% 数据"; exit 4; }
  grep -qxF 'merge_official_valid: false' "$CFG" \
    || { echo "  [FAIL] $r 的 merge_official_valid 不是 false"; exit 4; }
  echo "  [OK] $r valid_official=true（用全部 train 训练，官方 valid 评估）"
done

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：训 u01~u05（全量，串行单卡，约 105 分钟）====="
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
  # ★ 最关键的门卫：训练集必须真的是全量
  NS=$(grep -oE 'train study [0-9,]+' "$LOGS/train_$r.log" | head -1 | grep -oE '[0-9,]+' | tr -d ',')
  echo "    train study = ${NS:-<没读到>}"
  if [ -z "${NS:-}" ]; then
    echo "    [FAIL] 日志里没有 train study，读不到训练集规模"
  elif [ "$NS" = "$FOLD0_STUDY" ]; then
    echo "    [FAIL] train study=$NS 是 fold0 的规模，valid_official 没生效，这一份白跑"
  elif [ "$NS" -ge "$FULL_STUDY" ] 2>/dev/null; then
    echo "    [OK] 全量训练（>= $FULL_STUDY）"
  else
    echo "    [WARN] train study=$NS 既不是 fold0 也不是全量，请核对"
  fi
done

TRAIN_OK=""
for r in $RUNS; do
  D=${DIRS[$r]}
  TAG=$(basename "$D")
  if [ -s "$D/metrics.json" ] && [ -s "$D/best.pth" ]; then
    TRAIN_OK="$TRAIN_OK $TAG"
  else
    echo "[FAIL] $TAG 没落盘"
    tail -20 "$LOGS/train_$r.log" || true
  fi
done
echo "落盘的：[$TRAIN_OK ]"
[ -n "$TRAIN_OK" ] || { echo "[FAIL] 五份全没落盘"; exit 4; }

echo ""
echo "--- 单模 macro_auc（对照各自的 fold0 版本）---"
"$CXR_PYTHON" - "$OUT" <<'PY'
import glob, json, sys
from pathlib import Path
out = Path(sys.argv[1])
ref = {"u01": ("g04 densenet201", 0.7981), "u02": ("k04 convnext_s", 0.8016),
       "u03": ("m02 convnext_t_ssl", 0.8020), "u04": ("w02 convnext_base", 0.8090),
       "u05": ("i05 effv2s", 0.8039)}
rows = []
for d in sorted(out.glob("u0[1-5]_*")):
    p = d / "metrics.json"
    if not p.is_file():
        continue
    m = json.loads(p.read_text(encoding="utf-8"))
    rows.append((d.name, m.get("macro_auc"), m.get("minutes"), m.get("train_images")))
for name, a, mins, timg in rows:
    key = name.split("_")[0]
    tip = ""
    if key in ref and a is not None:
        b = ref[key][1]
        tip = f"   vs {ref[key][0]} {b:.4f}  Δ={a-b:+.4f}"
    print(f"  {name:<42} {a}  train_images={timg} {mins}min{tip}")
print("")
deltas = [(n.split('_')[0], a - ref[n.split('_')[0]][1])
          for n, a, _, _ in rows if a is not None and n.split('_')[0] in ref]
if deltas:
    pos = [d for _, d in deltas if d > 0]
    print(f"  正向 {len(pos)}/{len(deltas)} 份；平均 Δ = {sum(d for _, d in deltas)/len(deltas):+.4f}")
    print("  （历史对照：全量训练 +0.003，4/4 同配置对照为正）")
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
grep -E '成功 [0-9]+ / 请求' "$LOGS/collect_valid.log" || true

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：merge + 逐成员定点替换（底座 = 线上 77.71 的 7 成员）====="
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
assert not missing, f"底座缺 {missing}（底座用的是 w02，不是 w01）"
print("  [OK] 底座 7 成员齐（含 w02）")
PY
[ "$?" -eq 0 ] || { echo "[FAIL] 底座不完整"; exit 4; }

SUMMARY=$OUT/candidates.txt
: > "$SUMMARY"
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
  [ "$RC" -eq 0 ] || { echo "  [WARN] $t 搜索失败"; continue; }
  [ -f "$D/submission_best.csv" ] || { echo "  [WARN] $t 没出 CSV"; continue; }
  # 注意：baseline(json) 是 w01 版、底座是 w02，fuse_search 会打
  # 「⚠️ 现方案这些成员不在清单里…对照会偏低」并把 gate2 判红 ——
  # 这只说明"对照版本与底座版本不匹配"，不是新成员的问题。
  # 所以这里只记录、不因此中断（上一轮我的断言就是因此误中断的）。
  grep -q 'gate2' "$LOGS/fuse_$t.log" 2>/dev/null && \
    grep -E '验收点 2' "$LOGS/fuse_$t.log" | head -1 | sed 's/^ *//' | sed 's/^/    /' || true
  LINE=$("$CXR_PYTHON" - "$D/fuse_report.json" "$t" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
pc, cv = d["perclass"], d.get("cv") or {}
tag = sys.argv[2]
used = tag in pc["union_members"]
print(f"{tag}\tused_new={'YES' if used else 'NO'}\tunion={len(pc['union_members'])}个"
      f"{pc['union_mb']:.2f}MB\tauc={pc['auc_all']:.6f}\t"
      f"nopa={pc['auc_nopa']:.6f}\tcv_gain={cv.get('gain')}")
PY
)
  echo "  $LINE"
  echo "$LINE" >> "$SUMMARY"
done

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：候选汇总 ====="
"$CXR_PYTHON" - "$OUT" "$SUMMARY" <<'PY'
import sys
from pathlib import Path
out = Path(sys.argv[1])
lines = [l.strip() for l in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if l.strip()]
if not lines:
    print("  [FAIL] 一个候选都没有")
    raise SystemExit(0)
rows = []
for l in lines:
    parts = dict(p.split("=", 1) for p in l.split("\t")[1:])
    rows.append((l.split("\t")[0], parts))
rows.sort(key=lambda r: -float(r[1]["auc"]))
print("  按本地官方 valid 的 auc_all 排序：")
for i, (tag, p) in enumerate(rows, 1):
    print(f"   {i}. {tag:<42} auc={p['auc']}  used_new={p['used_new']}  {p['union']}")
print("")
print("  注意两点：")
print("  · baseline json 是 w01 版、底座是 w02，所以 gain 和 gate2 都不可信：")
print("    gain 里混了「把 w02 加回一个被削弱的 6 人对照」这一步。")
print("    真正能比的是 auc_all 与 auc_nopa。")
print("  · used_new=YES 才有资格占一次上传机会（说明新成员真被选进部署集）。")
PY

echo ""
echo "===== 回传清单 ====="
echo "  $LOGS/train_u0*.log     ← 含 train study 那行（验证全量生效）"
echo "  $LOGS/collect_valid.log  $LOGS/collect_test.log"
echo "  $LOGS/fuse_*.log"
echo "  $OUT/candidates.txt"
echo "  各 _fuse_*/submission_best.csv"
echo "  各 u0*/metrics.json"
echo "===== b1123a FULL DONE $(date '+%F %T') ====="
