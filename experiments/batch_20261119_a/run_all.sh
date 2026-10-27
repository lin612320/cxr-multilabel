#!/bin/bash
# batch_20261119_a 作业脚本 —— 融合算子轴 + cv5 换 fold
#
# 两条互不干扰的线：
#   线 A（纯计算，约 3 分钟）：scripts/fuse_search.py。过去所有提交的融合方式
#     只有「概率算术平均」一种，本轮把 rank / logit / sqrt / log 四种算子和
#     「逐类 × 逐算子 × 并集体积」的精确搜索一起跑掉。零训练成本。
#   线 B（训练，约 50 分钟）：现有 15 个成员 config **全部**是 fold: 0，
#     吃同一份训练集；换 seed 换不来多样性（成员间概率相关 0.97+），
#     换 fold 才是真的换数据划分。训 f01~f04 四份 fold。
#
# 两道线汇合：13+4=17 成员池再跑一次 fuse_search，出最终 CSV。
#
# 门卫纪律（ops/GATE_RULES.md）：
#   · 只看落盘文件 / 落盘 json 字段，**不看 train.log 里的字符串**（第 6 条）
#   · grep 一律 `grep -qF --` 或 `^...$` 锚定整行，且只 grep 配置文件与 json（第 1/3 条）
#   · 每条检查都区分「检查本身失败」与「目标不存在」（第 4 条）
#   · 不静默 no-op：命令返回码必须落到变量并显式判断（第 5 条）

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
mkdir -p "$LOGS" "$SCRATCH" "$OUT/_fuse13"

OLD_CSV_SHA=d475c78053c46d832d8087d4300d4985cd1283afa43aa9034ef6efe614ee5d86
PADLIST=experiments/batch_20261109_a/ensemble_members.txt
BASE_JSON=results/batch_20261118_a/_mb500_tta/pick_report.json
CONFIGS=experiments/batch_20261119_a/configs
FOLDS="1 2 3 4"

echo "===== b1119a MAIN $(date '+%F %T') ====="
echo "host=$(hostname) pwd=$PWD"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
df -h /home/scc/pb24010438/projects | tail -1 || true

# ---------------------------------------------------------------- 任务 0 前置
echo ""
echo "===== 任务 0：git 与前置 ====="
git fetch origin || echo "[WARN] fetch rc=$?"
git checkout main || echo "[WARN] checkout rc=$?"
git pull --ff-only || echo "[WARN] pull rc=$?"
HEAD=$(git rev-parse HEAD)
echo "HEAD=$HEAD"
if git merge-base --is-ancestor 52b52a4 "$HEAD"; then echo "[OK] HEAD >= 52b52a4"; else echo "[FAIL] HEAD < 52b52a4"; exit 4; fi
git log -3 --oneline || true
echo "--- 工作区改动（不该有本轮文件被动过）---"
git status --short | head -20 || true

if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
SPLIT_MD5=$(md5sum "$SPLIT" | awk '{print $1}')
echo "split=$SPLIT md5=$SPLIT_MD5"
if [ "$SPLIT_MD5" != "bb6f3d283154c2aee6cf898dd9db33cd" ]; then echo "[FAIL] split md5 不符"; exit 4; fi

echo "--- 落盘门卫 ---"
for f in \
  results/batch_20261110_a/_probs15/valid_probs15.npz \
  results/batch_20261110_a/_probs15/test_probs15.npz \
  scripts/fuse_search.py \
  "$PADLIST" ; do
  if [ -s "$f" ]; then echo "[OK] $f"; else echo "[FAIL] 缺 $f"; exit 4; fi
done
for f in $FOLDS; do
  CFG=$CONFIGS/f$(printf '%02d' "$f")_convnextbase_fold${f}_e6_s42.yaml
  if [ -s "$CFG" ]; then echo "[OK] $CFG"; else echo "[FAIL] 缺 $CFG"; exit 4; fi
  # 锚定整行，绝不数注释里出现的 "fold: N"
  if grep -qxF "fold: $f" "$CFG"; then echo "  [OK] fold: $f"; else echo "  [FAIL] $CFG 的 fold 行不是 $f"; exit 4; fi
done

echo "--- 四份 config 与 c00 只许差 fold 一行（变量压到一个）---"
C00=experiments/batch_20261111_a/configs/c00_convnextbase_fold0_nomerge_e6_s42.yaml
if [ -s "$C00" ]; then
  for f in $FOLDS; do
    CFG=$CONFIGS/f$(printf '%02d' "$f")_convnextbase_fold${f}_e6_s42.yaml
    # 砍掉注释行和 fold 行再比，必须逐字节相同
    diff <(grep -v '^#' "$C00" | grep -v '^fold:') <(grep -v '^#' "$CFG" | grep -v '^fold:') > /dev/null
    if [ $? -eq 0 ]; then echo "  [OK] f0$f 与 c00 只差 fold"; else echo "  [FAIL] f0$f 与 c00 不止差 fold"; diff <(grep -v '^#' "$C00") <(grep -v '^#' "$CFG"); exit 4; fi
  done
else
  echo "[FAIL] 缺 c00 对照 config：$C00"
  exit 4
fi

# 13 成员清单（去掉 pad320：交付的 utils.py 只有 direct-stretch 预处理）
grep -v pad320 "$PADLIST" | grep -v '^$' > "$SCRATCH/m13.txt"
N13=$(wc -l < "$SCRATCH/m13.txt")
echo "13 成员清单行数 $N13"
if [ "$N13" -ne 13 ]; then echo "[FAIL] 清单不是 13 行"; cat "$SCRATCH/m13.txt"; exit 4; fi
cat "$SCRATCH/m13.txt"

# ---------------------------------------------------------------- 任务 1
echo ""
echo "===== 任务 1：fuse_search（13 成员，现有 npz，纯计算）====="
FUSE13=$OUT/_fuse13
BASE_ARG=""
if [ -s "$BASE_JSON" ]; then BASE_ARG="--baseline-json $BASE_JSON"; echo "对照用 $BASE_JSON"; else echo "[WARN] 缺 $BASE_JSON，本次没有现方案对照（CV/裁决会少一票）"; fi

"$CXR_PYTHON" scripts/fuse_search.py \
  --valid-npz results/batch_20261110_a/_probs15/valid_probs15.npz \
  --test-npz  results/batch_20261110_a/_probs15/test_probs15.npz \
  --run-ids-file "$SCRATCH/m13.txt" \
  --data-dir "$CXR_DATA" \
  --out-dir "$FUSE13" \
  --budget-mb 500 \
  $BASE_ARG 2>&1 | tee "$LOGS/fuse13.log"
FUSE13_RC=${PIPESTATUS[0]}
echo "fuse13 rc=$FUSE13_RC"
if [ "$FUSE13_RC" -ne 0 ]; then echo "[FAIL] fuse13 非零退出，原样回传日志"; tail -80 "$LOGS/fuse13.log"; exit 4; fi

show_fuse () {
  local dir="$1" log="$2"
  "$CXR_PYTHON" - "$dir" "$log" <<'PY'
import json, sys
from pathlib import Path
d = json.loads((Path(sys.argv[1]) / "fuse_report.json").read_text(encoding="utf-8"))
logp = Path(sys.argv[2])
need = ["ops", "gate", "baseline", "single_subset_best", "perclass",
        "cv", "testlike", "adopted", "gain_full"]
miss = [k for k in need if k not in d]
assert not miss, f"fuse_report 缺字段 {miss}"
# 复现验收必须真跑过并真的过
g = d.get("gate") or {}
if not g.get("skipped"):
    assert g.get("passed") is True, f"验收点 1 未通过: {g}"
    print("验收点1 ✅", g["got"])
g2 = d.get("gate2") or {}
if g2:
    assert g2.get("passed") is True, f"验收点 2 未通过: {g2}"
    print("验收点2 ✅ auc=", g2["got"])
pc = d["perclass"]
assert pc["union_mb"] <= 500 + 1e-9, f"并集 {pc['union_mb']} 超预算"
assert all(v in d["ops"] for v in pc["per_class_op"].values()), "per_class_op 有未知算子"
print("并集", len(pc["union_members"]), "成员", round(pc["union_mb"], 2), "MB")
print("perclass auc_all =", pc["auc_all"], "| 无PA", pc["auc_nopa"])
print("baseline =", (d.get("baseline") or {}).get("auc_all"))
print("adopted =", d["adopted"], "| gain_full =", round(d["gain_full"], 5))
print("cv =", json.dumps(d["cv"], ensure_ascii=False))
print("testlike =", json.dumps(d["testlike"], ensure_ascii=False))
print("用到的算子 =", sorted(set(pc["per_class_op"].values())))
print("逐类算子 =", json.dumps(pc["per_class_op"], ensure_ascii=False))
logp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
print("REPORT_OK")
PY
  local rc=$?
  echo "show_fuse[$dir] rc=$rc"
  return $rc
}
show_fuse "$FUSE13" "$LOGS/fuse13_report_dump.json" || { echo "[FAIL] fuse13 报告不完整或验收未过"; exit 4; }
echo "--- fuse13 关键行 ---"
grep -E '【验收点|【算子 × 单一子集】|^prob |^rank |^logit |^sqrt |^log |→ rank|【精确搜索】|【现方案】|【裁决】| 全集 Δ| oof  Δ|test-like 同号|→ ' "$LOGS/fuse13.log" || true

# ---------------------------------------------------------------- 任务 2
echo ""
echo "===== 任务 2：训 f01~f04（4 份 fold，**串行单卡**）====="
# 2026-10-27 改：原版让四份 fold 各占一卡并行（CUDA_VISIBLE_DEVICES=0..3），
# 但当前账号 qos_stu_default 的 MaxTRESPU = gres/gpu=1, cpu=4，
# `sbatch --gres=gpu:4` 会被 QOSMaxGRESPerUser 直接拒。既然作业本身只拿得到
# 1 张卡，四份就只能串行：单份约 30 分钟，四份约 2 小时，加上后面 17 成员
# 重搜约 20 分钟，仍在 MaxWall=04:00:00 之内。配额提上去之后把下面的调用
# 改回 `... &` + `wait` 即可并行，其余逻辑不用动。
mkdir -p "$OUT"
declare -A DIRS
for f in $FOLDS; do
  TAG=f$(printf '%02d' "$f")_convnextbase_fold${f}
  DIRS[$f]=$OUT/$TAG
  CFG=$CONFIGS/f$(printf '%02d' "$f")_convnextbase_fold${f}_e6_s42.yaml
  RUNID=${TAG}_e6_s42
  echo "  训 fold$f → ${DIRS[$f]}  ($(date '+%T'))"
  "$CXR_PYTHON" src/train.py \
    --config "$CFG" \
    --out "${DIRS[$f]}" \
    --run-id "$RUNID" \
    --data-split "$SPLIT" > "$LOGS/train_f0$f.log" 2>&1
  echo "  fold$f rc=$? ($(date '+%T'))"
done
echo "  训练阶段结束"

TRAIN_OK=""
for f in $FOLDS; do
  D=${DIRS[$f]}
  if [ -s "$D/metrics.json" ] && [ -s "$D/best.pth" ]; then
    echo "[OK] fold$f 落盘 metrics.json + best.pth"
    TRAIN_OK="$TRAIN_OK $f"
    LINK=$OUT/f$(printf '%02d' "$f")_convnextbase_fold${f}_e6_s42
    if [ -L "$LINK" ]; then
      :  # 已有符号链接，不动
    elif [ -e "$LINK" ]; then
      echo "[WARN] $LINK 存在且不是符号链接，未动它"
    else
      ln -sfn "$(basename "$D")" "$LINK"
      echo "[INFO] $LINK -> $(basename "$D")（collect 按 run_id 目录名找 best.pth）"
    fi
  else
    echo "[FAIL] fold$f 没有 metrics.json 或 best.pth"
    tail -40 "$LOGS/train_f0$f.log" || true
  fi
done
echo "训练落盘的 fold：[$TRAIN_OK ]"
if [ -z "$TRAIN_OK" ]; then echo "[FAIL] 四个 fold 一个都没落盘，collect 没东西可收"; exit 4; fi

"$CXR_PYTHON" - "$OUT" <<'PY'
import json, sys, glob, os
from pathlib import Path
out = Path(sys.argv[1])
for f in sorted(glob.glob(str(out / "f0*_convnextbase_fold*"))):
    p = Path(f) / "metrics.json"
    if not p.is_file():
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    print(f"  {Path(f).name:<34} macro_auc={d.get('macro_auc')} "
          f"best_epoch={d.get('best_epoch')} epochs={d.get('epochs')} min={d.get('minutes')}")
PY

# ---------------------------------------------------------------- 任务 3
echo ""
echo "===== 任务 3：collect 新 fold 成员的 valid + test ====="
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

# ---------------------------------------------------------------- 任务 4
echo ""
echo "===== 任务 4：merge 成 17 成员池，再跑 fuse_search ====="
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

# 17 成员清单 = 13（去 pad320）+ 训练落盘的 fold 成员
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
print("npz 有但清单没有:", [h for h in have if h not in want] or "无（被替代，正常）")
PY
MERGE_CHECK=$?
echo "merge_check rc=$MERGE_CHECK"
if [ "$MERGE_CHECK" -ne 0 ]; then echo "[FAIL] 清单与 npz 不一致"; exit 4; fi
N17=$(wc -l < "$SCRATCH/m17.txt")
echo "17 成员清单行数 $N17"
cat "$SCRATCH/m17.txt"

FUSE17=$OUT/_fuse17
mkdir -p "$FUSE17"
echo "[INFO] 17 成员 → 2^17 = 131072 个候选池，预计 20~25 分钟"
"$CXR_PYTHON" scripts/fuse_search.py \
  --valid-npz "$OUT/_probs_all/valid_all.npz" \
  --test-npz  "$OUT/_probs_all/test_all.npz" \
  --run-ids-file "$SCRATCH/m17.txt" \
  --data-dir "$CXR_DATA" \
  --out-dir "$FUSE17" \
  --budget-mb 500 \
  --emit-csv \
  $BASE_ARG 2>&1 | tee "$LOGS/fuse17.log"
FUSE17_RC=${PIPESTATUS[0]}
echo "fuse17 rc=$FUSE17_RC"
if [ "$FUSE17_RC" -ne 0 ]; then echo "[FAIL] fuse17 非零退出，原样回传日志"; tail -80 "$LOGS/fuse17.log"; exit 4; fi
show_fuse "$FUSE17" "$LOGS/fuse17_report_dump.json" || { echo "[FAIL] fuse17 报告不完整或验收未过"; exit 4; }
echo "--- fuse17 关键行 ---"
grep -E '【验收点|【算子 × 单一子集】|^prob |^rank |^logit |^sqrt |^log |→ rank|【精确搜索】|【现方案】|【裁决】| 全集 Δ| oof  Δ|test-like 同号|→ ' "$LOGS/fuse17.log" || true

# ---------------------------------------------------------------- 任务 5
echo ""
echo "===== 任务 5：CSV 校验 ====="
CSV=$FUSE17/submission_best.csv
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
  CSV_RC=$?
  echo "csv_check rc=$CSV_RC"
  if [ "$CSV_RC" -ne 0 ]; then echo "[FAIL] CSV 校验不通过"; exit 4; fi
  cp -f "$CSV" "$OUT/submission_upload.csv"
  cp -f "$FUSE17/fuse_report.json" "$OUT/fuse_report_chosen.json"
  sha256sum "$OUT/submission_upload.csv"
  wc -c "$OUT/submission_upload.csv"
else
  echo "[INFO] 本次没出 CSV（fuse17 判据未通过 adopted=false），这是允许的结果，不算失败"
  cp -f "$FUSE17/fuse_report.json" "$OUT/fuse_report_chosen.json"
fi

# ---------------------------------------------------------------- 任务 6
echo ""
echo "===== 任务 6：汇总 ====="
grep -E '→ 采用变体|→ 采纳|→ 不采纳' "$LOGS/fuse17.log" || true
if [ -f "$OUT/fuse_report_chosen.json" ]; then
  "$CXR_PYTHON" - "$OUT/fuse_report_chosen.json" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1], encoding="utf-8").read())
pc = d.get("perclass") or {}
print(json.dumps({
    "adopted": d.get("adopted"),
    "gain_full": d.get("gain_full"),
    "perclass_auc_all": pc.get("auc_all"),
    "perclass_auc_nopa": pc.get("auc_nopa"),
    "union_members": pc.get("union_members"),
    "union_mb": pc.get("union_mb"),
    "per_class_op": pc.get("per_class_op"),
    "cv": d.get("cv"),
    "testlike": d.get("testlike"),
}, ensure_ascii=False, indent=2))
ops = sorted(set((pc.get("per_class_op") or {}).values()))
if any(o != "prob" for o in ops):
    print("")
    print("[BLOCK] 本次用到了非 prob 算子：" + ",".join(ops))
    print("        CSV 可以直接上传（比赛提交的就是 CSV），")
    print("        但最终交付的 submit/code/predict.py 目前只支持概率平均，")
    print("        必须先补上整批融合再交交付材料。这一条已在回传报告里标出。")
PY
fi
echo ""
echo "===== b1119a DONE $(date '+%F %T') ====="
