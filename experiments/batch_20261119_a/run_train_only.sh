#!/bin/bash
# batch_20261119_a 第二段：cv5 换 fold 训练 + 17 成员精确重搜 + 出 CSV
#
# 背景（必须先读，决定这 2 小时值不值）：
#   第一段（run_fuse_only.sh）已经在 3 分半里把「融合算子」这条轴关掉了：
#   rank/logit/sqrt/log 四种算子在同一批 13 成员上只值 +0.00041，
#   逐类×逐算子精确搜索虽然能凑出 +0.00120，但 out-of-fold 是 -0.01355
#   且 5 折全输 —— 典型的在 859 个 study 上过拟合。所以本脚本
#   **只用 prob 算子**（就是现在线上 77.63 那版用的融合方式），
#   唯一的新东西是 4 份换 fold 训练的成员。
#
# 打的是什么：
#   现有 15 个成员的 config 全部写着 fold: 0，吃的是同一份训练集。
#   换 seed 换不来多样性（成员间概率相关 0.97+，加更强的 convnext_base
#   只值 +0.0003）。换 fold 是真的换数据划分：fold1 的训练集包含 fold0 的
#   val_studies，而 fold1 自己的 val_studies 不进训练。官方 valid 859 study
#   全程不参与训练，所以拿它评估仍然合规（规则第 2 条）。
#
# 为什么重搜用 fuse_search --ops prob 而不是 pick_final_ensemble：
#   后者是**贪心加成员**（谁单体 AUC 高先加谁），而 w01 一个人吃 167MB
#   （占 479MB 的 35%），先塞进它等于挤掉 3 个 53MB 成员的位子。
#   fuse_search 是 2^n 全池精确枚举 + 逐类最优，同一预算下必然不劣于贪心。
#   --min-gain 0 是刻意的：两者都是概率平均，精确解不会更差，所以不设
#   增益门槛；真正把关的是 CV（--min-cv-gain 0.001，沿用默认）。
#
# 时间：训练 4×约 30 分钟串行 ≈ 2 小时，collect + merge + 重搜 ≈ 8 分钟。
#       合计约 2 小时 10 分，在 MaxWall=04:00:00 之内。
#
# 跑法：本脚本**必须 sbatch 提交**，不要在登录节点直接 bash（登录节点没有 GPU）。
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=4:00:00 \
#     --wrap="bash experiments/batch_20261119_a/run_train_only.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261119_a
LOGS=$OUT/logs
SCRATCH=$OUT/_scratch
mkdir -p "$LOGS" "$SCRATCH"

OLD_CSV_SHA=d475c78053c46d832d8087d4300d4985cd1283afa43aa9034ef6efe614ee5d86
PADLIST=experiments/batch_20261109_a/ensemble_members.txt
BASE_JSON=results/batch_20261118_a/_mb500_tta/pick_report.json
CONFIGS=experiments/batch_20261119_a/configs
FOLDS="1 2 3 4"

echo "===== b1119a TRAIN-ONLY $(date '+%F %T') ====="
echo "host=$(hostname) pwd=$PWD"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-<无>}"

# ---------------------------------------------------------------- 任务 0
echo ""
echo "===== 任务 0：运行环境（先确认真的有卡，别在登录节点白跑）====="
if nvidia-smi -L 2>/dev/null | grep -q '^GPU'; then
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
else
  echo "[FAIL] 当前节点没有可用 GPU —— 本脚本必须 sbatch 提交，不能在登录节点直接 bash"
  exit 4
fi
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')
echo "可见 GPU 数 $NGPU（四份 fold 串行，1 张就够）"
df -h /home/scc/pb24010438/projects | tail -1 || true

echo ""
echo "--- git ---"
git fetch origin || echo "[WARN] fetch rc=$?"
git checkout main || echo "[WARN] checkout rc=$?"
git pull --ff-only || echo "[WARN] pull rc=$?"
HEAD=$(git rev-parse HEAD)
echo "HEAD=$HEAD"
if grep -qF 'dense[order] = obs.cumsum()' scripts/fuse_search.py; then
  echo "[OK] fuse_search.py 含 scatter 写法（_rankdata 已修）"
else
  echo "[FAIL] fuse_search.py 还是旧的 gather 写法"
  exit 4
fi
if grep -qF -- '--min-gain' scripts/fuse_search.py; then
  echo "[OK] fuse_search.py 支持 --min-gain"
else
  echo "[FAIL] fuse_search.py 没有 --min-gain，HEAD 没拉到最新"
  exit 4
fi

echo ""
echo "--- split ---"
if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
SPLIT_MD5=$(md5sum "$SPLIT" | awk '{print $1}')
echo "split=$SPLIT md5=$SPLIT_MD5"
if [ "$SPLIT_MD5" != "bb6f3d283154c2aee6cf898dd9db33cd" ]; then echo "[FAIL] split md5 不符"; exit 4; fi

echo ""
echo "--- 落盘门卫 ---"
for f in \
  results/batch_20261110_a/_probs15/valid_probs15.npz \
  results/batch_20261110_a/_probs15/test_probs15.npz \
  "$PADLIST" ; do
  if [ -s "$f" ]; then echo "[OK] $f"; else echo "[FAIL] 缺 $f"; exit 4; fi
done
if [ -s "$BASE_JSON" ]; then echo "[OK] 对照 $BASE_JSON"; else echo "[FAIL] 缺 $BASE_JSON，没对照无法裁决"; exit 4; fi
for f in $FOLDS; do
  CFG=$CONFIGS/f$(printf '%02d' "$f")_convnextbase_fold${f}_e6_s42.yaml
  if [ -s "$CFG" ]; then echo "[OK] $CFG"; else echo "[FAIL] 缺 $CFG"; exit 4; fi
  if grep -qxF "fold: $f" "$CFG"; then echo "  [OK] fold: $f"; else echo "  [FAIL] $CFG 的 fold 行不是 $f"; exit 4; fi
done
echo "--- 四份 config 与 c00 只许差 fold 一行 ---"
C00=experiments/batch_20261111_a/configs/c00_convnextbase_fold0_nomerge_e6_s42.yaml
for f in $FOLDS; do
  CFG=$CONFIGS/f$(printf '%02d' "$f")_convnextbase_fold${f}_e6_s42.yaml
  if diff <(grep -v '^#' "$C00" | grep -v '^fold:') \
          <(grep -v '^#' "$CFG"  | grep -v '^fold:') > /dev/null; then
    echo "  [OK] f0$f 与 c00 只差 fold"
  else
    echo "  [FAIL] f0$f 与 c00 不止差 fold"; exit 4
  fi
done

grep -v pad320 "$PADLIST" | grep -v '^$' > "$SCRATCH/m13.txt"
N13=$(wc -l < "$SCRATCH/m13.txt")
echo "13 成员清单 $N13 行"
if [ "$N13" -ne 13 ]; then echo "[FAIL] 清单不是 13 行"; cat "$SCRATCH/m13.txt"; exit 4; fi

# ---------------------------------------------------------------- 任务 1
echo ""
echo "===== 任务 1：训 f01~f04（cv5 fold 1/2/3/4，串行单卡）====="
declare -A DIRS
for f in $FOLDS; do
  TAG=f$(printf '%02d' "$f")_convnextbase_fold${f}
  DIRS[$f]=$OUT/$TAG
  CFG=$CONFIGS/f$(printf '%02d' "$f")_convnextbase_fold${f}_e6_s42.yaml
  RUNID=${TAG}_e6_s42
  echo "  --- fold$f 开始 $(date '+%T') ---"
  "$CXR_PYTHON" src/train.py \
    --config "$CFG" \
    --out "${DIRS[$f]}" \
    --run-id "$RUNID" \
    --data-split "$SPLIT" > "$LOGS/train_f0$f.log" 2>&1
  echo "  fold$f rc=$? $(date '+%T')"
done

TRAIN_OK=""
for f in $FOLDS; do
  D=${DIRS[$f]}
  if [ -s "$D/metrics.json" ] && [ -s "$D/best.pth" ]; then
    echo "[OK] fold$f 落盘 metrics.json + best.pth"
    TRAIN_OK="$TRAIN_OK $f"
    LINK=$OUT/f$(printf '%02d' "$f")_convnextbase_fold${f}_e6_s42
    if [ -L "$LINK" ]; then
      echo "  [OK] 符号链接已存在"
    elif [ -e "$LINK" ]; then
      echo "  [WARN] $LINK 存在且不是符号链接，未动它"
    else
      ln -sfn "$(basename "$D")" "$LINK"
      echo "  [INFO] $LINK -> $(basename "$D")"
    fi
  else
    echo "[FAIL] fold$f 没有 metrics.json 或 best.pth"
    tail -30 "$LOGS/train_f0$f.log" || true
  fi
done
echo "落盘的 fold：[${TRAIN_OK:- 无} ]"
if [ -z "$TRAIN_OK" ]; then echo "[FAIL] 四份都没落盘，collect 没东西可收"; exit 4; fi

"$CXR_PYTHON" - "$OUT" <<'PY'
import glob, json, sys
from pathlib import Path
out = Path(sys.argv[1])
for d in sorted(out.glob("f0*_convnextbase_fold*")):
    p = d / "metrics.json"
    if not p.is_file():
        continue
    m = json.loads(p.read_text(encoding="utf-8"))
    print(f"  {d.name:<32} macro_auc={m.get('macro_auc')} "
          f"best_epoch={m.get('best_epoch')} epochs={m.get('epochs')} min={m.get('minutes')}")
PY

# ---------------------------------------------------------------- 任务 2
echo ""
echo "===== 任务 2：collect 新 fold 成员的 valid + test（plain，无 TTA）====="
NEW=""
for f in $TRAIN_OK; do
  NEW="$NEW f$(printf '%02d' "$f")_convnextbase_fold${f}_e6_s42"
done
echo "新成员：$NEW"
mkdir -p "$OUT/_probs_new"
"$CXR_PYTHON" scripts/collect_member_probs.py --run-ids $NEW --split valid \
  --data-dir "$CXR_DATA" --cache-root "$HOME/projects/cxr-cache" \
  --batch-size 32 --workers 4 \
  --out "$OUT/_probs_new/valid_new.npz" 2>&1 | tee "$LOGS/collect_valid.log"
echo "collect_valid rc=${PIPESTATUS[0]}"
"$CXR_PYTHON" scripts/collect_member_probs.py --run-ids $NEW --split test \
  --data-dir "$CXR_DATA" --cache-root "$HOME/projects/cxr-cache" \
  --batch-size 32 --workers 4 \
  --out "$OUT/_probs_new/test_new.npz" 2>&1 | tee "$LOGS/collect_test.log"
echo "collect_test rc=${PIPESTATUS[0]}"
for f in "$OUT/_probs_new/valid_new.npz" "$OUT/_probs_new/test_new.npz"; do
  if [ -s "$f" ]; then echo "[OK] $f"; else echo "[FAIL] 缺 $f"; exit 4; fi
done
grep -E '成功 [0-9]+ / 请求' "$LOGS/collect_valid.log" "$LOGS/collect_test.log" || true

# ---------------------------------------------------------------- 任务 3
echo ""
echo "===== 任务 3：merge 成 17 成员池 ====="
cat > "$SCRATCH/merge_npz.py" <<'PY'
"""把多份 collect 产物合一份。study 顺序必须逐一相同，否则立刻停 ——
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
if [ "$M1" -ne 0 ] || [ "$M2" -ne 0 ]; then echo "[FAIL] merge 失败"; exit 4; fi

cp -f "$SCRATCH/m13.txt" "$SCRATCH/m17.txt"
for f in $TRAIN_OK; do
  echo "f$(printf '%02d' "$f")_convnextbase_fold${f}_e6_s42" >> "$SCRATCH/m17.txt"
done
"$CXR_PYTHON" - "$OUT/_probs_all/valid_all.npz" "$SCRATCH/m17.txt" <<'PY'
import sys
from pathlib import Path
import numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
have = sorted(k[:-len("__probs")] for k in d.files if k.endswith("__probs"))
p = Path(sys.argv[2])
want = [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
print(f"npz 有 {len(have)} 个成员；清单 {len(want)} 个")
missing = [w for w in want if w not in have]
print("清单里但 npz 没有:", missing or "无")
assert not missing, "清单与 npz 不一致，先查 collect"
print("npz 有但清单没有:", [h for h in have if h not in want] or "无")
PY
MC=$?
echo "members_check rc=$MC"
if [ "$MC" -ne 0 ]; then echo "[FAIL] 清单与 npz 不一致"; exit 4; fi
N17=$(wc -l < "$SCRATCH/m17.txt")
echo "17 成员清单 $N17 行"
cat "$SCRATCH/m17.txt"

# ---------------------------------------------------------------- 任务 4
echo ""
echo "===== 任务 4：17 成员精确重搜（只启用 prob，2^$N17 全池枚举）====="
FUSE=$OUT/_fuse17_prob
mkdir -p "$FUSE"
echo "[INFO] --ops prob 意味着融合方式不变（仍是概率平均，线上 77.63 那版的口径）"
echo "[INFO] --min-gain 0：精确枚举不会劣于贪心，不设增益门槛；把关交给 CV"
"$CXR_PYTHON" scripts/fuse_search.py \
  --valid-npz "$OUT/_probs_all/valid_all.npz" \
  --test-npz  "$OUT/_probs_all/test_all.npz" \
  --run-ids-file "$SCRATCH/m17.txt" \
  --data-dir "$CXR_DATA" \
  --out-dir "$FUSE" \
  --budget-mb 500 \
  --ops prob \
  --min-gain 0 \
  --baseline-json "$BASE_JSON" \
  --emit-csv 2>&1 | tee "$LOGS/fuse17.log"
FRC=${PIPESTATUS[0]}
echo "fuse17 rc=$FRC"
if [ "$FRC" -ne 0 ]; then echo "[FAIL] fuse17 非零退出，原样回传日志"; tail -60 "$LOGS/fuse17.log"; exit 4; fi

"$CXR_PYTHON" - "$FUSE" "$LOGS/fuse17_report_dump.json" <<'PY'
import json, sys
from pathlib import Path
d = json.loads((Path(sys.argv[1]) / "fuse_report.json").read_text(encoding="utf-8"))
need = ["ops", "gate", "gate2", "baseline", "single_subset_best", "perclass",
        "cv", "testlike", "adopted", "gain_full"]
miss = [k for k in need if k not in d]
assert not miss, f"fuse_report 缺字段 {miss}（门卫分支只写 gate）"
assert d["ops"] == ["prob"], f"本轮只该启用 prob，实际 {d['ops']}"
assert d["gate"].get("passed") is True, f"验收点 1 未过: {d['gate']}"
assert (d.get("gate2") or {}).get("passed") is True, f"验收点 2 未过: {d.get('gate2')}"
pc = d["perclass"]
assert pc["union_mb"] <= 500 + 1e-9, f"并集 {pc['union_mb']} MB 超 500"
assert set(pc["per_class_op"].values()) == {"prob"}, "意外的非 prob 算子"
print("验收点1 ✅", d["gate"]["got"])
print("验收点2 ✅", d["gate2"]["got"])
print("")
print("现方案      ", (d.get("baseline") or {}).get("auc_all"))
print("17成员精确解", pc["auc_all"])
print("gain_full   ", round(d["gain_full"], 5), " adopted", d["adopted"])
print("并集        ", len(pc["union_members"]), "成员", round(pc["union_mb"], 2), "MB")
print("成员        ", pc["union_members"])
print("CV          ", json.dumps(d["cv"], ensure_ascii=False))
print("test-like   ", json.dumps(d["testlike"], ensure_ascii=False))
for c in range(1, 11):
    print(f"  c{c:<2} {pc['per_class_auc'][f'c{c}']:.4f}  "
          f"{', '.join(x.split('_')[0] for x in pc['per_class_members'][f'c{c}'])}")
Path(sys.argv[2]).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
print("REPORT_OK")
PY
RC=$?
echo "report_check rc=$RC"
if [ "$RC" -ne 0 ]; then echo "[FAIL] 报告不完整或验收未过"; exit 4; fi

# ---------------------------------------------------------------- 任务 5
echo ""
echo "===== 任务 5：CSV 校验 ====="
CSV=$FUSE/submission_best.csv
if [ -f "$CSV" ]; then
  "$CXR_PYTHON" - "$CSV" "$OLD_CSV_SHA" <<'PY' 2>&1 | tee "$LOGS/csv.log"
import csv, hashlib, sys
from pathlib import Path
p, old = Path(sys.argv[1]), sys.argv[2]
raw = p.read_bytes()
rows = list(csv.reader(p.open(encoding="utf-8")))
study, per = [], {}
for r in rows[1:]:
    sid = r[1]
    if sid not in per:
        study.append(sid)
        per[sid] = 0
    per[sid] += 1
h = hashlib.sha256(raw).hexdigest()
print("sha256", h)
print("bytes", len(raw), "lines", len(rows), "studies", len(study))
print("header", rows[0])
print("BOM", raw[:3] == b"\xef\xbb\xbf")
assert rows[0] == ["Subject_id", "Study_id", "Predict_class", "Probability"], "表头不对"
assert len(rows) == 14141, f"行数 {len(rows)} != 14141"
assert len(study) == 1414, f"study 数 {len(study)} != 1414"
assert all(v == 10 for v in per.values()), "有 study 不是 10 类"
probs = [float(r[3]) for r in rows[1:]]
assert all(0.0 <= x <= 1.0 for x in probs), "概率越界"
print(f" 概率 min={min(probs):.6f} max={max(probs):.6f} mean={sum(probs)/len(probs):.6f}")
print("与上一版(d475c780)相同:", h == old)
print(" CSV_OK")
PY
  CRC=$?
  echo "csv_check rc=$CRC"
  if [ "$CRC" -ne 0 ]; then echo "[FAIL] CSV 校验不通过"; exit 4; fi
  cp -f "$CSV" "$OUT/submission_upload.csv"
  sha256sum "$OUT/submission_upload.csv"
  wc -c "$OUT/submission_upload.csv"
else
  echo "[INFO] 没出 CSV（adopted=false，CV 那道坎没过）。这是允许的结果，不算失败，"
  echo "       也不要拿旧 CSV 顶一份新的交上去。"
fi
cp -f "$FUSE/fuse_report.json" "$OUT/fuse_report_chosen.json"

echo ""
echo "===== 回传清单 ====="
echo "  $LOGS/train_f01.log ~ train_f04.log"
echo "  $LOGS/collect_valid.log  $LOGS/collect_test.log"
echo "  $LOGS/fuse17.log"
echo "  $LOGS/fuse17_report_dump.json"
echo "  $OUT/fuse_report_chosen.json"
echo "  四份 metrics.json"
if [ -f "$OUT/submission_upload.csv" ]; then echo "  $OUT/submission_upload.csv   ← 可以上传"; fi
echo "===== b1119a TRAIN-ONLY DONE $(date '+%F %T') ====="
