#!/bin/bash
# batch_20261120_a —— 训练期分辨率 320 → **384**（唯一没验证过的训练维度）
#
# 为什么是这条轴：
#   现有 15 个成员的 config 全部 size: 320，训练期分辨率从来没动过。
#   CXR 多标签里大量是局部征象（结节、渗出、纤维化），320 下可能只占十几个
#   像素。提高训练分辨率是最直接的补偿，而且**参数量与 fp16 体积都不变**，
#   一分钱预算都不占 —— 在 500MB 已经用掉 96% 的现状下，这一点很关键。
#
# 为什么这不是 1112a「多尺度 TTA 已证伪」的重跑：
#   1112a 是「320 训练的模型在 384 输入上推理」，那是推理期尺度；
#   这一批是「384 训练的模型」，权重见过的细节层次完全不同。互不相干。
#
# 为什么不是换架构：
#   swin_t 在官方 valid 上只有 0.796 / 0.796 / 0.802（a01/a01b/a02），
#   三个全部落选，架构多样性这条已经用真数据否掉了，不再重复。
#
# 四份覆盖现方案的全部四个架构族：
#   r01 convnext_base 384 e6  —— 最强单体 c00 的 384 版（控制变量，只改分辨率）
#   r02 convnext_base 384 e8  —— 同上 + 多两轮 + 换 seed
#   r03 convnext_tiny 384 e12 —— k01（被逐类用 4 次，53MB）的 384 版
#   r04 densenet201   384 e10 —— g04（被逐类用 6 次，34.55MB）的 384 版
#
# 时间：四份串行约 150 分钟 + collect/merge/重搜约 15 分钟 ≈ 2 小时 45 分，
#       在 MaxWall=04:00:00 之内。QOS 只给 1 张卡，所以必须串行。
#
# 跑法（必须 sbatch，登录节点没有 GPU）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=4:00:00 \
#     --wrap="bash experiments/batch_20261120_a/run_384.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_384=/home/scc/pb24010438/projects/cxr-cache/v1_384
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261120_a
LOGS=$OUT/logs
SCRATCH=$OUT/_scratch
mkdir -p "$LOGS" "$SCRATCH"

PADLIST=experiments/batch_20261109_a/ensemble_members.txt
BASE_JSON=results/batch_20261118_a/_mb500_tta/pick_report.json
CONFIGS=experiments/batch_20261120_a/configs
RUNS="r01 r02 r03 r04"

echo "===== b1120a RES384 $(date '+%F %T') ====="
echo "host=$(hostname) pwd=$PWD"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-<无>}"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：先说清楚这张卡和这个缓存 ====="
if nvidia-smi -L 2>/dev/null | grep -q '^GPU'; then
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
else
  echo "[FAIL] 当前节点没有 GPU —— 必须 sbatch 提交，不能在登录节点直接 bash"
  exit 4
fi
df -h /home/scc/pb24010438/projects | tail -1 || true

echo ""
echo "--- v1_384 缓存：按内容校验，不数字面文件个数 ---"
# 2026-10-27 第六次门卫事故就在这一行：原来写 `ls -1 | wc -l` 要求 ≥10 个条目，
# 而这个缓存格式一共只有 4 个文件（images.npy / index.json / meta.json /
# stats_train.json），连训出全部 15 个成员的 v1_320 也只有 4 个。作业 117024
# 启动数秒就 exit 4，白烧黄建豪一整圈排队+回传流程。
# 现在交给 ops/check_cache.py 按内容验：n / size / dtype / index 条数 /
# entries_by_split 合计 / images.npy 的 shape 与字节数是否精确闭合 / stats。
# 该脚本在本地已用真规模（33984×384×384 = 5,011,144,832 B）和 7 条失败路径测过。
if [ ! -d "$CXR_CACHE_384" ]; then
  echo "[FAIL] 缓存目录不存在：$CXR_CACHE_384"
  echo "       同目录下现有的缓存："
  ls -1 "$(dirname "$CXR_CACHE_384")" 2>/dev/null || true
  exit 4
fi
"$CXR_PYTHON" ops/check_cache.py "$CXR_CACHE_384" --expect-size 384 2>&1 | tee "$LOGS/check_cache.log"
CACHE_RC=${PIPESTATUS[0]}
echo "check_cache rc=$CACHE_RC"
if [ "$CACHE_RC" -ne 0 ]; then
  echo "[FAIL] 缓存校验没过（理由见上）。缓存侧修好之后同一条 sbatch 命令重提即可，"
  echo "       config 不用动。同目录下其它缓存作对照："
  for d in "$(dirname "$CXR_CACHE_384")"/*; do
    [ -d "$d" ] && echo "  --- $d ---" && "$CXR_PYTHON" ops/check_cache.py "$d" 2>&1 | tail -4
  done
  exit 4
fi

echo ""
echo "--- git ---"
git fetch origin || echo "[WARN] fetch rc=$?"
git checkout main || echo "[WARN] checkout rc=$?"
git pull --ff-only || echo "[WARN] pull rc=$?"
HEAD=$(git rev-parse HEAD)
echo "HEAD=$HEAD"
for pat in 'dense[order] = obs.cumsum()' '--min-gain' '--ops'; do
  if grep -qF -- "$pat" scripts/fuse_search.py; then echo "[OK] fuse_search.py 含 $pat"; else
    echo "[FAIL] fuse_search.py 缺 $pat"; exit 4; fi
done

echo ""
echo "--- split ---"
if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
SPLIT_MD5=$(md5sum "$SPLIT" | awk '{print $1}')
echo "split=$SPLIT md5=$SPLIT_MD5"
if [ "$SPLIT_MD5" != "bb6f3d283154c2aee6cf898dd9db33cd" ]; then echo "[FAIL] split md5 不符"; exit 4; fi

echo ""
echo "--- 落盘门卫 ---"
for f in results/batch_20261110_a/_probs15/valid_probs15.npz \
         results/batch_20261110_a/_probs15/test_probs15.npz \
         "$PADLIST"; do
  if [ -s "$f" ]; then echo "[OK] $f"; else echo "[FAIL] 缺 $f"; exit 4; fi
done
if [ -s "$BASE_JSON" ]; then echo "[OK] 对照 $BASE_JSON"; else echo "[FAIL] 缺 $BASE_JSON"; exit 4; fi

echo "--- 四份 config：锚定 size / cache_dir 必须真的是 384 ---"
for r in $RUNS; do
  CFG=$(ls "$CONFIGS"/${r}_*.yaml 2>/dev/null | head -1)
  if [ -z "$CFG" ] || [ ! -s "$CFG" ]; then echo "[FAIL] 缺 $r 的 config"; exit 4; fi
  if grep -qxF 'size: 384' "$CFG"; then echo "  [OK] $r size: 384"; else
    echo "  [FAIL] $CFG 的 size 不是 384"; exit 4; fi
  if grep -qxF 'cache_dir: ${CXR_CACHE_384}' "$CFG"; then echo "  [OK] $r cache_dir"; else
    echo "  [FAIL] $CFG 的 cache_dir 不是 CXR_CACHE_384"; exit 4; fi
done

grep -v pad320 "$PADLIST" | grep -v '^$' > "$SCRATCH/m13.txt"
N13=$(wc -l < "$SCRATCH/m13.txt")
echo "13 成员清单 $N13 行"
if [ "$N13" -ne 13 ]; then echo "[FAIL] 清单不是 13 行"; cat "$SCRATCH/m13.txt"; exit 4; fi

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：训 r01~r04（384，串行单卡）====="
declare -A DIRS
for r in $RUNS; do
  CFG=$(ls "$CONFIGS"/${r}_*.yaml | head -1)
  TAG=$(basename "$CFG" .yaml)
  DIRS[$r]=$OUT/$TAG
  echo "  --- $TAG 开始 $(date '+%T') ---"
  "$CXR_PYTHON" src/train.py \
    --config "$CFG" \
    --out "${DIRS[$r]}" \
    --run-id "$TAG" \
    --data-split "$SPLIT" > "$LOGS/train_$r.log" 2>&1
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
    tail -30 "$LOGS/train_$r.log" || true
  fi
done
echo "落盘的：[$TRAIN_OK ]"
if [ -z "$TRAIN_OK" ]; then echo "[FAIL] 四份都没落盘"; exit 4; fi

echo ""
echo "--- 单模 macro_auc（对照：c00 convnext_base@320 e6 = 0.810949）---"
"$CXR_PYTHON" - "$OUT" <<'PY'
import glob, json, sys
from pathlib import Path
out = Path(sys.argv[1])
for d in sorted(out.glob("r0[1-4]_*")):
    p = d / "metrics.json"
    if not p.is_file():
        continue
    m = json.loads(p.read_text(encoding="utf-8"))
    print(f"  {d.name:<40} macro_auc={m.get('macro_auc')} "
          f"best_epoch={m.get('best_epoch')}/{m.get('epochs')} min={m.get('minutes')} "
          f"size={m.get('size')}")
PY

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：collect 384 成员的 valid + test ====="
NEW="$TRAIN_OK"
echo "新成员：$NEW"
mkdir -p "$OUT/_probs_new"
for split in valid test; do
  "$CXR_PYTHON" scripts/collect_member_probs.py --run-ids $NEW --split $split \
    --data-dir "$CXR_DATA" --cache-root "$(dirname "$CXR_CACHE_384")" \
    --batch-size 24 --workers 4 \
    --input-size 384 \
    --out "$OUT/_probs_new/${split}_new.npz" 2>&1 | tee "$LOGS/collect_$split.log"
  echo "collect_$split rc=${PIPESTATUS[0]}"
done
for f in "$OUT/_probs_new/valid_new.npz" "$OUT/_probs_new/test_new.npz"; do
  if [ -s "$f" ]; then echo "[OK] $f"; else echo "[FAIL] 缺 $f"; exit 4; fi
done
grep -E '成功 [0-9]+ / 请求' "$LOGS/collect_valid.log" "$LOGS/collect_test.log" || true

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：merge 成 13+n 成员池 ====="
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
if [ "$M1" -ne 0 ] || [ "$M2" -ne 0 ]; then echo "[FAIL] merge 失败"; exit 4; fi

cp -f "$SCRATCH/m13.txt" "$SCRATCH/mall.txt"
for t in $TRAIN_OK; do echo "$t" >> "$SCRATCH/mall.txt"; done
"$CXR_PYTHON" - "$OUT/_probs_all/valid_all.npz" "$SCRATCH/mall.txt" <<'PY'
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
NM=$(wc -l < "$SCRATCH/mall.txt")
echo "成员池 $NM 个"
cat "$SCRATCH/mall.txt"
if [ "$NM" -gt 18 ]; then
  echo "[FAIL] 成员池 $NM 个，2^$NM 枚举会跑不完（上限 18 → 26 万池）。先缩池。"
  exit 4
fi

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：精确重搜（只启用 prob，2^$NM 全池枚举，min-gain 0.001）====="
FUSE=$OUT/_fuse_final
mkdir -p "$FUSE"
echo "[INFO] --ops prob：融合方式不变，仍是线上 77.63 那版的口径"
echo "[INFO] --min-gain 0.001：本地配对差低于此值线上换算不到 0.1 分；CV 那道坎（min-cv-gain 默认 0.001）是第二道把关"

"$CXR_PYTHON" scripts/fuse_search.py \
  --valid-npz "$OUT/_probs_all/valid_all.npz" \
  --test-npz  "$OUT/_probs_all/test_all.npz" \
  --run-ids-file "$SCRATCH/mall.txt" \
  --data-dir "$CXR_DATA" \
  --out-dir "$FUSE" \
  --budget-mb 500 \
  --ops prob \
  --min-gain 0.001 \
  --baseline-json "$BASE_JSON" \
  --emit-csv 2>&1 | tee "$LOGS/fuse_final.log"
FRC=${PIPESTATUS[0]}
echo "fuse rc=$FRC"
if [ "$FRC" -ne 0 ]; then echo "[FAIL] fuse 非零退出，原样回传日志"; tail -60 "$LOGS/fuse_final.log"; exit 4; fi

"$CXR_PYTHON" - "$FUSE" "$LOGS/fuse_final_dump.json" <<'PY'
import json, sys
from pathlib import Path
d = json.loads((Path(sys.argv[1]) / "fuse_report.json").read_text(encoding="utf-8"))
need = ["ops", "gate", "gate2", "baseline", "single_subset_best", "perclass",
        "cv", "testlike", "adopted", "gain_full"]
miss = [k for k in need if k not in d]
assert not miss, f"fuse_report 缺字段 {miss}"
assert d["ops"] == ["prob"], f"本轮只该启用 prob，实际 {d['ops']}"
assert d["gate"].get("passed") is True, f"验收点 1 未过: {d['gate']}"
assert (d.get("gate2") or {}).get("passed") is True, f"验收点 2 未过: {d.get('gate2')}"
pc = d["perclass"]
assert pc["union_mb"] <= 500 + 1e-9, f"并集 {pc['union_mb']} MB 超 500"
print("验收点1 ✅", d["gate"]["got"])
print("验收点2 ✅", d["gate2"]["got"])
print("")
print("现方案        ", (d.get("baseline") or {}).get("auc_all"))
print("本池精确解    ", pc["auc_all"])
print("gain_full     ", round(d["gain_full"], 6), " adopted", d["adopted"])
print("并集          ", len(pc["union_members"]), "成员", round(pc["union_mb"], 2), "MB")
print("CV            ", json.dumps(d["cv"], ensure_ascii=False))
print("test-like     ", json.dumps(d["testlike"], ensure_ascii=False))
print("")
print("单算子最优（含 384 新成员后）:")
for op, b in d["single_subset_best"].items():
    print(f"  {op:<6} {b['auc_all']:.5f}  {b['mb']:.1f} MB  {len(b['members'])} 个  "
          + ", ".join(x.split("_")[0] for x in b["members"]))
print("")
print("成员:")
for m in pc["union_members"]:
    print("   ", m)
print("逐类:")
for c in range(1, 11):
    k = f"c{c}"
    print(f"   c{c:<2} {pc['per_class_auc'][k]:.4f}  "
          + ", ".join(x.split("_")[0] for x in pc["per_class_members"][k]))
Path(sys.argv[2]).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
print("REPORT_OK")
PY
RC=$?
echo "report_check rc=$RC"
if [ "$RC" -ne 0 ]; then echo "[FAIL] 报告不完整或验收未过"; exit 4; fi

# ================================================================ 任务 5
echo ""
echo "===== 任务 5：CSV ====="
CSV=$FUSE/submission_best.csv
cp -f "$FUSE/fuse_report.json" "$OUT/fuse_report_chosen.json"
if [ -f "$CSV" ]; then
  "$CXR_PYTHON" - "$CSV" <<'PY' 2>&1 | tee "$LOGS/csv.log"
import csv, hashlib, sys
from pathlib import Path
p = Path(sys.argv[1])
raw = p.read_bytes()
rows = list(csv.reader(p.open(encoding="utf-8")))
study, per = [], {}
for r in rows[1:]:
    sid = r[1]
    if sid not in per:
        study.append(sid)
        per[sid] = 0
    per[sid] += 1
print("sha256", hashlib.sha256(raw).hexdigest())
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
print(" CSV_OK")
PY
  CRC=$?
  echo "csv_check rc=$CRC"
  if [ "$CRC" -ne 0 ]; then echo "[FAIL] CSV 校验不通过"; exit 4; fi
  cp -f "$CSV" "$OUT/submission_res384.csv"
  echo ""
  echo "===== 待上传 ====="
  sha256sum "$OUT/submission_res384.csv"
  wc -c "$OUT/submission_res384.csv"
  echo ""
  echo "→ adopted=true，本地配对增益达到 0.001。这个文件可以直接传。"
else
  echo ""
  echo "===== 384 没带来足够增益（adopted=false）====="
  echo "本地配对差没到 0.001，换算线上不到 0.1 分。**不要上传**，77.63 保持不动。"
  echo "这不是跑失败 —— 四份都训了、都 collect 了、都搜了，是确认了分辨率这条轴也没货。"
  echo "四份单模分数在 $LOGS/ 的 train_r0*.log 里，报告在 $OUT/fuse_report_chosen.json。"
fi

echo ""
echo "===== 回传清单 ====="
echo "  $LOGS/train_r01.log ~ train_r04.log"
echo "  $LOGS/collect_valid.log  $LOGS/collect_test.log"
echo "  $LOGS/fuse_final.log"
echo "  $LOGS/fuse_final_dump.json"
echo "  $OUT/fuse_report_chosen.json"
echo "  四份 metrics.json"
if [ -f "$OUT/submission_res384.csv" ]; then echo "  $OUT/submission_res384.csv   ← 待上传"; fi
echo "===== b1120a RES384 DONE $(date '+%F %T') ====="
