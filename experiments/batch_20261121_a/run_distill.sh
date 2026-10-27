#!/bin/bash
# batch_20261121_a —— 知识蒸馏：把 500MB 之外的集成知识压进一个能提交的小模型
#
# 这条是 `项目历程复盘.md` 10.2 里写的「复盘下来最该早点想到的事」：
#
#   > **500MB 限制的是「提交的模型」，不是「训练时用的模型」。**
#   > teacher：4 模型集成（495MB）或 ConvNeXt-Large（790MB）—— 不受限制
#   > student：ConvNeXt-Tiny（106MB）—— 提交用
#   > 预期 +0.005 ~ +0.015
#
# 前十条轴全是在 500MB 里面挪腾（换成员 / 并入 valid / hflip TTA / 多尺度 /
# convnext_large / ImageNet-22k / stacking / 融合算子 / 训练期 384 / ASL-LDAM），
# 第十条（ASL）甚至是在重跑 20261018_a 已经判死的东西 —— 都是因为没读那份复盘。
# 这条是唯一一条**改变约束本身**的路线。
#
# teacher 用现方案 7 成员里单模最强的 3 个（fold-0 口径）：
#   i05  efficientnetv2s     0.8039   38.5MB
#   m02  convnext_t_ssl      0.8020   53.1MB
#   k04  convnext_s          0.8016   94.3MB
# 训练时三个 teacher 各跑一次前向，成本是 student 的 4 倍；但推理/提交时
# 一个 teacher 都不带，只交 student。
#
# 三份 student：
#   d01 convnext_tiny e12  alpha=0.5 T=2   ← 主力：小、快、53MB
#   d02 convnext_base e6   alpha=0.5 T=2   ← 大一点，看容量能不能吸收更多
#   d03 convnext_tiny e12  alpha=0.8 T=3   ← 蒸馏更狠，看是不是越像集成越好
#
# 判据：student 单模必须超过 c00（convnext_base@320 e6 bce = 0.810949）。
#   超过 → 集成知识真的压进去了，这个 student 值得进部署集；
#   只到 0.805 附近 → 它只学到了单个 teacher 的水平，蒸馏没产生额外信息。
#
# 时间：三个 teacher 让每份慢约 4 倍，三份合计约 125 分钟 + collect/重搜 10 分钟
#       ≈ 2 小时 15 分，在 MaxWall=04:00:00 之内。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=4:00:00 \
#     --wrap="bash experiments/batch_20261121_a/run_distill.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261121_a
LOGS=$OUT/logs
SCRATCH=$OUT/_scratch
CFGDIR=$OUT/_cfgs
mkdir -p "$LOGS" "$SCRATCH" "$CFGDIR"

PADLIST=experiments/batch_20261109_a/ensemble_members.txt
BASE_JSON=results/batch_20261118_a/_mb500_tta/pick_report.json
TEMPLATE=experiments/batch_20261121_a/configs/_template_distill.yaml

# 现方案 7 成员里单模最强的三个（fold-0：i05 0.8039 / m02 0.8020 / k04 0.8016）
TEACHER_IDS="i05_efficientnetv2s_full_e6_grouped_hflip_s7
m02_convnext_t_ssl_320_e10_s42_full
k04_convnext_s_320_e25_s42_full"

echo "===== b1121a DISTILL $(date '+%F %T') ====="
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
echo "--- 缓存 ---"
"$CXR_PYTHON" ops/check_cache.py "$CXR_CACHE_320" --expect-size 320 2>&1 | tee "$LOGS/check_cache.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[FAIL] v1_320 缓存校验没过"; exit 4; }

echo ""
echo "--- git ---"
git fetch origin || echo "[WARN] fetch rc=$?"
git checkout main || echo "[WARN] checkout rc=$?"
git pull --ff-only || echo "[WARN] pull rc=$?"
echo "HEAD=$(git rev-parse HEAD)"
# 蒸馏必须真的实现着 —— 这是整批的前提
for pat in 'distill_from' 'distill_alpha' 'distill_T' 'def load_teachers'; do
  grep -qF -- "$pat" src/train.py || { echo "[FAIL] src/train.py 缺 $pat，蒸馏不可用"; exit 4; }
done
echo "[OK] train.py 的蒸馏实现齐（distill_from / alpha / T / load_teachers）"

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
         "$PADLIST" "$TEMPLATE"; do
  [ -s "$f" ] && echo "[OK] $f" || { echo "[FAIL] 缺 $f"; exit 4; }
done
[ -s "$BASE_JSON" ] && echo "[OK] 对照 $BASE_JSON" || { echo "[FAIL] 缺 $BASE_JSON"; exit 4; }

echo ""
echo "--- 定位 3 个 teacher 的 best.pth ---"
TEACHERS=""
for rid in $TEACHER_IDS; do
  P=$(find results -maxdepth 3 -type f -path "*/${rid}/best.pth" 2>/dev/null | head -1)
  if [ -z "$P" ]; then
    # 历史上有过「输出目录名与 run_id 不同 + 符号链接」的情况，退一步按目录名模糊找
    P=$(find results -maxdepth 3 -type f -name best.pth -path "*$(echo "$rid" | cut -d_ -f1)*" 2>/dev/null | head -1)
  fi
  if [ -z "$P" ] || [ ! -s "$P" ]; then
    echo "[FAIL] 找不到 teacher 的 best.pth：$rid"
    echo "       results/ 下现有的成员目录（前 20 个）："
    find results -maxdepth 2 -type d -name "*_s*" 2>/dev/null | head -20
    exit 4
  fi
  echo "  [OK] $rid"
  echo "       $P  ($(du -h "$P" | cut -f1))"
  TEACHERS="$TEACHERS$P
"
done
echo "teacher 数量：$(echo "$TEACHERS" | grep -c .)"
NT=$(echo "$TEACHERS" | grep -c .)
if [ "$NT" -lt 2 ]; then
  echo "[FAIL] teacher 只有 $NT 个 —— 单 teacher 蒸馏学不到集成知识，"
  echo "       那还不如直接把这个 teacher 拿去提交。本批至少要 2 个。"
  exit 4
fi
echo "[OK] $NT 个 teacher"

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：从模板生成 3 份 config ====="
# 用 python 生成而不是 sed：distill_from 是 yaml 列表，缩进错一格 train.py 就会
# 静默读不到 teacher（那等于白跑，还看不出来）。生成后立刻回读校验。
"$CXR_PYTHON" - "$TEMPLATE" "$CFGDIR" "$TEACHERS" <<'PY'
import sys
from pathlib import Path

tpl = Path(sys.argv[1]).read_text(encoding="utf-8")
cfgdir = Path(sys.argv[2])
teachers = [x for x in sys.argv[3].splitlines() if x.strip()]

specs = [
    ("d01_convnexttiny_320_e12_s42_kd3", "convnext_tiny", 12, 0.5, 2.0),
    ("d02_convnextbase_320_e6_s42_kd3", "convnext_base", 6, 0.5, 2.0),
    ("d03_convnexttiny_320_e12_s42_kd3_strong", "convnext_tiny", 12, 0.8, 3.0),
]
block = "\n".join(f"  - {p}" for p in teachers)
made = []
for name, model, ep, alpha, temp in specs:
    s = (tpl.replace("__STUDENT_MODEL__", model)
            .replace("__EPOCHS__", str(ep))
            .replace("__ALPHA__", str(alpha))
            .replace("__TEMP__", str(temp))
            .replace("__TEACHERS__", block))
    assert "__" not in s.replace("__pycache__", ""), f"{name} 还有未替换的占位符"
    p = cfgdir / f"{name}.yaml"
    p.write_text(s, encoding="utf-8")
    made.append((p, model, ep, alpha, temp))
    print(f"  [OK] {p.name}  {model} e{ep} alpha={alpha} T={temp}")

# 回读校验：teacher 行必须是 __TEACHERS__ 位置上的独立列表项
import re
for p, *_ in made:
    txt = p.read_text(encoding="utf-8")
    m = re.search(r"^distill_from:\n((?:  - .+\n)+)", txt, re.M)
    assert m, f"{p.name} 的 distill_from 不是合法 yaml 列表"
    n = len(m.group(1).strip().splitlines())
    assert n == len(teachers), f"{p.name} teacher 数 {n} != {len(teachers)}"
    for line in m.group(1).strip().splitlines():
        path = line.strip()[2:]
        assert Path(path).is_file(), f"{p.name} 里的 teacher 路径不存在：{path}"
    print(f"  [OK] {p.name} 回读确认 {n} 个 teacher 且路径都存在")
PY
GEN=$?
echo "gen_configs rc=$GEN"
[ "$GEN" -eq 0 ] || { echo "[FAIL] config 生成失败"; exit 4; }

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：训三份 student（三个 teacher 各跑一遍前向，约 4 倍成本）====="
TRAIN_OK=""
for CFG in "$CFGDIR"/d0*.yaml; do
  TAG=$(basename "$CFG" .yaml)
  echo "  --- $TAG 开始 $(date '+%T') ---"
  "$CXR_PYTHON" src/train.py \
    --config "$CFG" --out "$OUT/$TAG" --run-id "$TAG" --data-split "$SPLIT" \
    > "$LOGS/train_$TAG.log" 2>&1
  echo "  $TAG rc=$? $(date '+%T')"
  # teacher 必须真的被加载了 —— 日志里有那行才算蒸馏生效
  if grep -qF '知识蒸馏' "$LOGS/train_$TAG.log"; then
    L=$(grep -F '知识蒸馏' "$LOGS/train_$TAG.log" | head -1 | sed 's/^ *//')
    echo "    [OK] $L"
  else
    echo "    [FAIL] 日志里没有「知识蒸馏」—— teacher 没被加载，这份等于普通训练"
    tail -20 "$LOGS/train_$TAG.log" || true
  fi
  if [ -s "$OUT/$TAG/metrics.json" ] && [ -s "$OUT/$TAG/best.pth" ]; then
    TRAIN_OK="$TRAIN_OK $TAG"
  else
    echo "    [FAIL] $TAG 没有 metrics.json 或 best.pth"
    tail -25 "$LOGS/train_$TAG.log" || true
  fi
done
echo "落盘的：[$TRAIN_OK ]"
[ -n "$TRAIN_OK" ] || { echo "[FAIL] 三份全没落盘"; exit 4; }

echo ""
echo "--- student 单模 macro_auc（对照 c00 convnext_base@320 e6 bce = 0.810949）---"
"$CXR_PYTHON" - "$OUT" <<'PY'
import glob, json, sys
from pathlib import Path
out = Path(sys.argv[1])
base = 0.810949
rows = []
for d in sorted(out.glob("d0[1-3]_*")):
    p = d / "metrics.json"
    if not p.is_file():
        continue
    m = json.loads(p.read_text(encoding="utf-8"))
    rows.append((d.name, m.get("macro_auc"), m.get("minutes")))
for name, a, mins in rows:
    if a is None:
        print(f"  {name:<48} macro_auc 缺失")
    else:
        print(f"  {name:<48} macro_auc={a:.6f}  Δ vs c00={a - base:+.6f}  {mins} min")
best = max((r for r in rows if r[1] is not None), key=lambda r: r[1], default=None)
if best:
    verdict = "✅ 超过 c00，集成知识真的压进去了" if best[1] > base else "❌ 未超过 c00"
    print(f"\n  最佳 {best[0]}  {best[1]:.6f}  Δ={best[1]-base:+.6f}   {verdict}")
PY

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：collect（valid + test）====="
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

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：merge + 定点替换（7 底座 + 1 个 student，2^8=256 池）====="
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

BASE7="g04_densenet201_320_e10_s42_full
i05_efficientnetv2s_full_e6_grouped_hflip_s7
k01_convnext_t_320_e25_s7_full
k04_convnext_s_320_e25_s42_full
m02_convnext_t_ssl_320_e10_s42_full
t02_efficientnetv2s_full_e8_grouped_hflip_s7
w01_convnextbase_full_e10_grouped_hflip_s42"
echo "$BASE7" > "$SCRATCH/base7.txt"
"$CXR_PYTHON" - "$OUT/_probs_all/valid_all.npz" "$SCRATCH/base7.txt" <<'PY'
import sys
from pathlib import Path
import numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
have = set(k[:-len("__probs")] for k in d.files if k.endswith("__probs"))
want = [x.strip() for x in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if x.strip()]
missing = [w for w in want if w not in have]
print(f"现方案 7 成员：npz 里有 {7-len(missing)}/7")
assert not missing, f"底座缺 {missing}"
print("  [OK] 底座齐")
PY
[ "$?" -eq 0 ] || { echo "[FAIL] 底座不完整"; exit 4; }

BEST_CSV=""; BEST_GAIN=""; BEST_TAG=""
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
    --baseline-json "$BASE_JSON" --emit-csv 2>&1 | tee "$LOGS/fuse_$t.log"
  RC=${PIPESTATUS[0]}
  echo "  fuse[$t] rc=$RC"
  [ "$RC" -eq 0 ] || { echo "  [WARN] 跳过"; continue; }
  "$CXR_PYTHON" - "$D/fuse_report.json" "$t" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
pc = d["perclass"]
cv = d.get("cv") or {}
tag = sys.argv[2]
print(f"  gain={d['gain_full']:+.6f} adopted={d['adopted']} cv={cv.get('gain')} "
      f"used_new={'YES' if tag in pc['union_members'] else 'NO'} "
      f"union={len(pc['union_members'])}成员 {pc['union_mb']:.1f}MB")
PY
  GAIN=$("$CXR_PYTHON" -c "import json;print(f\"{json.load(open('$D/fuse_report.json',encoding='utf-8'))['gain_full']:.6f}\")")
  UN=$("$CXR_PYTHON" -c "import json;d=json.load(open('$D/fuse_report.json',encoding='utf-8'));print('YES' if '$t' in d['perclass']['union_members'] else 'NO')")
  CVOK=$("$CXR_PYTHON" -c "import json;d=json.load(open('$D/fuse_report.json',encoding='utf-8'));print(1 if (d.get('cv') or {}).get('passed') else 0)")
  if [ "$UN" = "YES" ] && [ "$CVOK" = "1" ] && [ -f "$D/submission_best.csv" ]; then
    if [ -z "$BEST_GAIN" ] || "$CXR_PYTHON" -c "import sys;sys.exit(0 if float('$GAIN')>float('$BEST_GAIN') else 1)"; then
      BEST_GAIN=$GAIN; BEST_CSV=$D/submission_best.csv; BEST_TAG=$t
      echo "  ★ 目前最优：$t gain=$GAIN"
    fi
  fi
done

# ================================================================ 任务 5
echo ""
echo "===== 任务 5：结论 ====="
if [ -z "$BEST_CSV" ]; then
  echo "adopted=false —— 三份 student 没有一个同时满足「被用上 + CV 过」。"
  echo "**不要上传**，线上 77.63 保持不动。"
  echo "三份单模分见上面表格；蒸馏是否真的压进了集成知识，看 Δ vs c00 那列。"
  exit 0
fi
echo "★ 选定 $BEST_TAG  gain=$BEST_GAIN"
cp -f "$BEST_CSV" "$OUT/submission_distill.csv"
cp -f "$(dirname "$BEST_CSV")/fuse_report.json" "$OUT/fuse_report_chosen.json"
echo "$BEST_TAG gain=$BEST_GAIN" > "$OUT/why.txt"
"$CXR_PYTHON" - "$OUT/submission_distill.csv" <<'PY' 2>&1 | tee "$LOGS/csv.log"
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
print(" CSV_OK")
PY
[ "$?" -eq 0 ] || { echo "[FAIL] CSV 校验不通过"; exit 4; }
echo ""
sha256sum "$OUT/submission_distill.csv"
wc -c "$OUT/submission_distill.csv"
echo "===== b1121a DISTILL DONE $(date '+%F %T') ====="
