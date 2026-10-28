#!/bin/bash
# batch_20261122_a —— 训 seed 7 版本，为明天的两次试错备料
#
# 为什么是 seed（这是今天两次线上试错换来的结论，不是猜）：
#   同一个底座、每次只换一个成员，线上结果：
#     i04 → i05   effv2s  seed 42 → 7     77.51 → 77.63   涨 +0.12
#     w01 → w02   convnext seed 42 → 7     77.63 → 77.71   涨 +0.08
#     w01 → x01   convnext + mixup0.2      没涨
#   两次「换 seed 42→7」都涨，唯一那次「换训练配方」没涨。
#   同一天的长训练批（e24 + RRC + cutout + EMA）三份全部低于 e6 的 c00，
#   曲线峰值在第 8~9 轮之后单调下滑 —— 从另一侧印证：差异来自 seed，不来自配方。
#
# 而线上 77.71 那份的 7 个成员里，还有三个是 seed 42 且**现有 13 成员里没有
# 它们的 seed 7 版本**：
#     g04 densenet201     (6/10 类, 34.55MB)
#     k04 convnext_s      (4/10 类, 94.34MB)
#     m02 convnext_t_ssl  (4/10 类, 53.08MB)
# 明天只有两次试错，所以要把这三个方向都备好料，一次挑两个最稳的上。
#
# 一份可能不用训：历史上已经训过 m01_convnext_t_ssl_320_e10_s7_full，
# 那就是 m02 的 seed 7 版本。脚本会先查它在不在，在就直接复用。
#
# 三份 config，每份与对应成员只差 `seed` 一行：
#   q01 densenet201    @320 e10 s7   ← g04 的对照
#   q02 convnext_small @320 e25 s7   ← k04 的对照
#   q03 convnext_t+SSL @320 e10 s7   ← m02 的对照（若 m01 已有则跳过训练）
#
# 出 CSV：底座用线上 77.71 那份的成员表（g04/i05/k01/k04/m02/t02/**w02**），
# 对每个新成员单独配「7 底座 + 这 1 个」的池做 2^8=256 精确枚举，
# 逐类表允许在池内重选。每份都给本地 Δ，一起回传，明天你挑两份上传。
#
# 时间：q02 约 25 分钟 + q01 约 16 分钟 + q03 约 12 分钟
#       + collect 10 分钟 + 3 次搜索 3 分钟 ≈ 70 分钟。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=4:00:00 \
#     --wrap="bash experiments/batch_20261122_a/run_seed7.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261122_a
LOGS=$OUT/logs
SCRATCH=$OUT/_scratch
mkdir -p "$LOGS" "$SCRATCH"

PADLIST=experiments/batch_20261109_a/ensemble_members.txt
BASE_JSON=results/batch_20261118_a/_mb500_tta/pick_report.json
CONFIGS=experiments/batch_20261122_a/configs
SSL_CKPT=results/ssl/cnx_t_ssl.pth
M01_RUNID=m01_convnext_t_ssl_320_e10_s7_full

# 底座 = 线上 77.71 那份（altA）的成员表 —— 注意是 w02 不是 w01
BASE7="g04_densenet201_320_e10_s42_full
i05_efficientnetv2s_full_e6_grouped_hflip_s7
k01_convnext_t_320_e25_s7_full
k04_convnext_s_320_e25_s42_full
m02_convnext_t_ssl_320_e10_s42_full
t02_efficientnetv2s_full_e8_grouped_hflip_s7
w02_convnextbase_full_e10_grouped_hflip_s7"

echo "===== b1122a SEED7 $(date '+%F %T') ====="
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
echo "[OK] fuse_search 支持 --force-csv"
grep -qF 'init_from' src/train.py || { echo "[FAIL] train.py 缺 init_from（q03 要用）"; exit 4; }
echo "[OK] train.py 支持 init_from"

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
echo "--- 三份 config：必须真的只差 seed ---"
for r in q01 q02 q03; do
  CFG=$(ls "$CONFIGS"/${r}_*.yaml 2>/dev/null | head -1)
  [ -s "$CFG" ] || { echo "[FAIL] 缺 $r 的 config"; exit 4; }
  grep -qxF 'seed: 7' "$CFG" || { echo "  [FAIL] $r 的 seed 不是 7"; exit 4; }
  grep -qxF 'size: 320' "$CFG" || { echo "  [FAIL] $r 的 size 不是 320"; exit 4; }
  echo "  [OK] $r seed=7 size=320"
done

echo ""
echo "--- 检查 m01（m02 的 seed 7 版）是否已训过，能复用就跳过 q03 训练 ---"
M01_DIR=$(find results -maxdepth 3 -type d -name "$M01_RUNID" 2>/dev/null | head -1)
M01_OK=0
if [ -n "$M01_DIR" ] && [ -s "$M01_DIR/best.pth" ] && [ -s "$M01_DIR/metrics.json" ]; then
  echo "[OK] 复用 $M01_DIR（已有 best.pth + metrics.json）"
  M01_OK=1
  "$CXR_PYTHON" -c "
import json,sys
d=json.load(open('$M01_DIR/metrics.json',encoding='utf-8'))
print(f\"     macro_auc={d.get('macro_auc')} size={d.get('size')} seed={d.get('seed')}\")
"
else
  echo "[INFO] m01 不在或不全，q03 需要真训"
  [ -s "$SSL_CKPT" ] && echo "[OK] SSL 权重在：$SSL_CKPT" \
    || { echo "[FAIL] 缺 SSL 权重 $SSL_CKPT —— q03 跑不了，请先确认它在哪"; exit 4; }
fi

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：训 q01 / q02（q03 视 m01 是否存在）====="
declare -A DIRS
TRAIN_LIST="q01 q02"
[ "$M01_OK" -eq 1 ] || TRAIN_LIST="q01 q02 q03"
echo "要训的：$TRAIN_LIST"

for r in $TRAIN_LIST; do
  CFG=$(ls "$CONFIGS"/${r}_*.yaml | head -1)
  TAG=$(basename "$CFG" .yaml)
  DIRS[$r]=$OUT/$TAG
  echo "  --- $TAG 开始 $(date '+%T') ---"
  "$CXR_PYTHON" src/train.py \
    --config "$CFG" --out "${DIRS[$r]}" --run-id "$TAG" --data-split "$SPLIT" \
    > "$LOGS/train_$r.log" 2>&1
  echo "  $TAG rc=$? $(date '+%T')"
  grep -qF 'seed = 7' "$LOGS/train_$r.log" && echo "    [OK] seed=7 生效" \
    || echo "    [WARN] 日志里没看到 seed = 7"
done

NEW_IDS=""
echo ""
echo "--- 落盘与单模分（对照各自的 seed 42 版本）---"
"$CXR_PYTHON" - "$OUT" "$M01_DIR" "$M01_OK" "$BASE_JSON" <<'PY'
import glob, json, sys
from pathlib import Path
out, m01dir, m01ok = Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1"
ref = {"q01": ("g04", 0.7981), "q02": ("k04", 0.8016), "q03": ("m02", 0.8020)}
rows = []
for d in sorted(out.glob("q0[1-3]_*")):
    p = d / "metrics.json"
    if not p.is_file():
        continue
    m = json.loads(p.read_text(encoding="utf-8"))
    rows.append((d.name, m.get("macro_auc"), m.get("minutes"), m.get("seed")))
if m01ok and m01dir:
    p = Path(m01dir) / "metrics.json"
    if p.is_file():
        m = json.loads(p.read_text(encoding="utf-8"))
        rows.append((Path(m01dir).name + "（复用）", m.get("macro_auc"), None, m.get("seed")))
for name, a, mins, sd in rows:
    key = name.split("_")[0]
    tip = ""
    if key in ref:
        tip = f"  vs {ref[key][0]} {ref[key][1]:.4f} Δ={a - ref[key][1]:+.4f}" if a else ""
    print(f"  {name:<44} {a}  seed={sd} {mins if mins else ''}{tip}")
PY

echo ""
echo "===== 任务 2：collect 新成员 ====="
# 收集：新训的 + 复用的 m01
for r in $TRAIN_LIST; do
  CFG=$(ls "$CONFIGS"/${r}_*.yaml | head -1)
  NEW_IDS="$NEW_IDS $(basename "$CFG" .yaml)"
done
[ "$M01_OK" -eq 1 ] && NEW_IDS="$NEW_IDS $M01_RUNID"
echo "新成员：$NEW_IDS"
mkdir -p "$OUT/_probs_new"
for split in valid test; do
  "$CXR_PYTHON" scripts/collect_member_probs.py --run-ids $NEW_IDS --split $split \
    --data-dir "$CXR_DATA" --cache-root "$HOME/projects/cxr-cache" \
    --batch-size 32 --workers 4 \
    --out "$OUT/_probs_new/${split}_new.npz" 2>&1 | tee "$LOGS/collect_$split.log"
  echo "collect_$split rc=${PIPESTATUS[0]}"
done
for f in "$OUT/_probs_new/valid_new.npz" "$OUT/_probs_new/test_new.npz"; do
  [ -s "$f" ] && echo "[OK] $f" || { echo "[FAIL] 缺 $f"; exit 4; }
done
grep -E '成功 [0-9]+ / 请求' "$LOGS/collect_valid.log" || true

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
assert not missing, f"底座缺 {missing}（注意底座用的是 w02，不是 w01）"
print("  [OK] 底座 7 成员齐（含 w02）")
PY
[ "$?" -eq 0 ] || { echo "[FAIL] 底座不完整"; exit 4; }

SUMMARY=$OUT/candidates.txt
: > "$SUMMARY"
for t in $NEW_IDS; do
  t=$(echo "$t" | xargs)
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
  LINE=$("$CXR_PYTHON" - "$D/fuse_report.json" "$t" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
pc, cv = d["perclass"], d.get("cv") or {}
tag = sys.argv[2]
used = tag in pc["union_members"]
print(f"{tag}\tgain={d['gain_full']:+.6f}\tused_new={'YES' if used else 'NO'}\t"
      f"union={len(pc['union_members'])}个{pc['union_mb']:.2f}MB\t"
      f"auc={pc['auc_all']:.6f}\tcv_gain={cv.get('gain')}")
PY
)
  echo "  $LINE"
  echo "$LINE" >> "$SUMMARY"
done

echo ""
echo "===== 任务 4：给明天的两次试错备料（按本地 gain 排序）====="
"$CXR_PYTHON" - "$OUT" "$SUMMARY" <<'PY'
import json
from pathlib import Path
import sys
out = Path(sys.argv[1])
lines = [l.strip() for l in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if l.strip()]
rows = []
for l in lines:
    parts = dict(p.split("=", 1) for p in l.split("\t")[1:])
    tag = l.split("\t")[0]
    rows.append((tag, float(parts["gain"]), parts["used_new"], parts["union"]))
rows.sort(key=lambda r: -r[1])
print("  按本地 gain 从高到低（明天从这里挑两份）：")
for i, (tag, g, u, uu) in enumerate(rows, 1):
    d = out / f"_fuse_{tag}"
    csv = d / "submission_best.csv"
    print(f"   {i}. {tag}")
    print(f"      gain={g:+.6f}  used_new={u}  并集 {uu}")
    print(f"      {csv.relative_to(out.parent.parent) if csv.exists() else '（无 CSV）'}")
print("")
print("  注意：本地 gain 只用来排序、**不用来否决**。线上两次验证已经说明")
print("  「换 seed 42→7」在本地几乎不动（i04→i05 本地 +0.0003、w01→w02 未测）")
print("  但线上 +0.12 / +0.08。所以本地 gain 接近 0 不是坏事，反而是预期的。")
print("  真正该看的是 used_new：YES 说明这个新成员确实被选进部署集了。")
PY

echo ""
echo "===== 回传清单 ====="
echo "  $LOGS/train_q0*.log"
echo "  $LOGS/collect_valid.log  $LOGS/collect_test.log"
echo "  $LOGS/fuse_*.log"
echo "  $OUT/candidates.txt"
echo "  各 _fuse_*/submission_best.csv（明天上传用）"
echo "  各 q0*/metrics.json（+ 复用的 m01 的）"
echo "===== b1122a SEED7 DONE $(date '+%F %T') ====="
