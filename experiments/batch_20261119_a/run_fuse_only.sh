# ⚠️ 不要再用这份脚本推给黄建豪：只有 5~8 分钟，违反 ops/TASK_DELIVERY_RULES.md
#    第一、二、四条（纯计算类不得单独成轮）。保留仅作历史记录。
#
#!/bin/bash
# batch_20261119_a 的**第一段**：只跑融合算子搜索，不需要 GPU，登录节点直接执行
#
# 为什么拆出来：
#   1. 上一轮卡在 scripts/fuse_search.py::_rankdata 的 scatter/gather 写反，
#      验收点 1 只有 0.49713。已修（见文件内注释），本脚本开头几毫秒就自检，
#      不信就直接退，不浪费任何时间。
#   2. 当前账号 qos_stu_default 只给 gres/gpu=1、cpu=4，原 run_all.sh 的
#      「f01~f04 各占一卡并行」根本起不来。而这一段**完全用不到卡**，
#      纯 numpy 读 npz，3~5 分钟能出「融合算子这条轴到底有没有货」的答案。
#   3. 有货就当场出 CSV 直接可传；没货也不白跑，省的是一次 2 小时训练的
#      排期。训练那段等这个结论出来再单独安排。
#
# 跑法：bash experiments/batch_20261119_a/run_fuse_only.sh
#
# 门卫纪律（ops/GATE_RULES.md）：只看落盘文件 / 落盘 json 字段；
# grep 一律锚定整行或 -qF --；每条检查区分「检查失败」与「目标不存在」。

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261119_a
LOGS=$OUT/logs
SCRATCH=$OUT/_scratch
mkdir -p "$LOGS" "$SCRATCH"

OLD_CSV_SHA=d475c78053c46d832d8087d4300d4985cd1283afa43aa9034ef6efe614ee5d86
PADLIST=experiments/batch_20261109_a/ensemble_members.txt
BASE_JSON=results/batch_20261118_a/_mb500_tta/pick_report.json

echo "===== b1119a FUSE-ONLY $(date '+%F %T') ====="
echo "host=$(hostname) pwd=$PWD"
echo "[INFO] 本段不需要 GPU；不要 sbatch，登录节点直接跑"

echo ""
echo "===== 任务 0：git ====="
git fetch origin || echo "[WARN] fetch rc=$?"
git checkout main || echo "[WARN] checkout rc=$?"
git pull --ff-only || echo "[WARN] pull rc=$?"
HEAD=$(git rev-parse HEAD)
echo "HEAD=$HEAD"
# 修 _rankdata 的那个 commit 是必须的；用「文件内容里有没有 scatter 写法」判定，
# 不用 commit sha —— sha 会随之后的小提交变，内容判据更稳。
if grep -qF 'dense[order] = obs.cumsum()' scripts/fuse_search.py; then
  echo "[OK] fuse_search.py 含 scatter 写法（_rankdata 已修）"
else
  echo "[FAIL] scripts/fuse_search.py 仍是旧的 gather 写法，HEAD 没拉到修复"
  grep -n 'dense = obs.cumsum' scripts/fuse_search.py || true
  exit 4
fi

echo ""
echo "===== 任务 0b：_rankdata 自检（几毫秒，比跑到验收点才发现早）====="
"$CXR_PYTHON" - <<'PY'
import sys
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import fuse_search as F

# 硬编码已知答案：这三组是上一轮出错的现场 + 上一轮漏测的现场
cases = [
    ([3.0, 1.0, 2.0], [3.0, 1.0, 2.0]),
    ([10.0, 20.0, 20.0, 30.0], [1.0, 2.5, 2.5, 4.0]),
    ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
    ([5.0, 5.0, 5.0], [2.0, 2.0, 2.0]),
]
for x, want in cases:
    got = F._rankdata(np.asarray(x)).tolist()
    assert np.allclose(got, want), f"rankdata({x}) = {got}，期望 {want}"
    print(f"  [OK] rank({x}) = {got}")

# AUC 用「逐对定义」独立核一遍，不跟自己的秩实现自洽
def auc_pairwise(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))

rng = np.random.RandomState(0)
for _ in range(20):
    n = 200
    s = rng.rand(n)
    y = (rng.rand(n) < 0.3).astype(np.int32)
    a, b = F.auc(y, s), auc_pairwise(y, s)
    assert abs(a - b) < 1e-12, f"auc {a} != 逐对定义 {b}"
print("  [OK] auc() 与逐对定义 20 组一致")
print("RANKDATA_SELFCHECK_OK")
PY
SELF_RC=$?
echo "rankdata_selfcheck rc=$SELF_RC"
if [ "$SELF_RC" -ne 0 ]; then echo "[FAIL] _rankdata 自检没过，别再往下跑"; exit 4; fi

echo ""
echo "===== 任务 0c：落盘门卫 ====="
for f in \
  results/batch_20261110_a/_probs15/valid_probs15.npz \
  results/batch_20261110_a/_probs15/test_probs15.npz \
  "$PADLIST" ; do
  if [ -s "$f" ]; then echo "[OK] $f"; else echo "[FAIL] 缺 $f"; exit 4; fi
done
if [ -s "$BASE_JSON" ]; then echo "[OK] 对照 $BASE_JSON"; else echo "[FAIL] 缺 $BASE_JSON，没有现方案对照就没法裁决"; exit 4; fi

# 13 成员（去掉 pad320：交付的 utils.py 只有 direct-stretch 预处理，
# pad-aspect 成员选进部署集会静默掉分）
grep -v pad320 "$PADLIST" | grep -v '^$' > "$SCRATCH/m13.txt"
N13=$(wc -l < "$SCRATCH/m13.txt")
echo "13 成员清单 $N13 行"
if [ "$N13" -ne 13 ]; then echo "[FAIL] 清单不是 13 行"; cat "$SCRATCH/m13.txt"; exit 4; fi
cat "$SCRATCH/m13.txt"

echo ""
echo "===== 任务 1：fuse_search 13 成员（唯一产出 CSV 的地方）====="
FUSE13=$OUT/_fuse13
mkdir -p "$FUSE13"
echo "[INFO] 2^13 = 8192 个候选池，预计 2~5 分钟"
"$CXR_PYTHON" scripts/fuse_search.py \
  --valid-npz results/batch_20261110_a/_probs15/valid_probs15.npz \
  --test-npz  results/batch_20261110_a/_probs15/test_probs15.npz \
  --run-ids-file "$SCRATCH/m13.txt" \
  --data-dir "$CXR_DATA" \
  --out-dir "$FUSE13" \
  --budget-mb 500 \
  --baseline-json "$BASE_JSON" \
  --emit-csv 2>&1 | tee "$LOGS/fuse13.log"
FUSE13_RC=${PIPESTATUS[0]}
echo "fuse13 rc=$FUSE13_RC"
if [ "$FUSE13_RC" -ne 0 ]; then
  echo "[FAIL] fuse13 非零退出，原样回传日志"
  tail -60 "$LOGS/fuse13.log"
  exit 4
fi

echo ""
echo "===== 任务 2：报告完整性 + 验收点 ====="
"$CXR_PYTHON" - "$FUSE13" "$LOGS/fuse13_report_dump.json" <<'PY'
import json, sys
from pathlib import Path
d = json.loads((Path(sys.argv[1]) / "fuse_report.json").read_text(encoding="utf-8"))
need = ["ops", "gate", "gate2", "baseline", "single_subset_best", "perclass",
        "cv", "testlike", "adopted", "gain_full"]
miss = [k for k in need if k not in d]
assert not miss, f"fuse_report 缺字段 {miss}（门卫分支只会写 gate）"
# 两道验收都必须真跑过、真的过
g, g2 = d["gate"], d["gate2"]
assert g.get("passed") is True, f"验收点 1 未通过: {g}"
print("验收点1 ✅", g["got"])
assert g2.get("passed") is True, f"验收点 2 未通过: {g2}"
print("验收点2 ✅ auc =", g2["got"], "（期望", g2["expect"], "）")
pc = d["perclass"]
assert pc["union_mb"] <= 500 + 1e-9, f"并集 {pc['union_mb']} MB 超 500"
assert all(v in d["ops"] for v in pc["per_class_op"].values()), "per_class_op 有未知算子"
print("")
print("并集", len(pc["union_members"]), "成员", round(pc["union_mb"], 2), "MB")
print("perclass auc_all =", pc["auc_all"], "| 无PA", pc["auc_nopa"])
print("baseline        =", (d.get("baseline") or {}).get("auc_all"))
print("adopted =", d["adopted"], "| gain_full =", round(d["gain_full"], 5))
print("用到的算子 =", sorted(set(pc["per_class_op"].values())))
print("逐类算子   =", json.dumps(pc["per_class_op"], ensure_ascii=False))
print("CV        =", json.dumps(d["cv"], ensure_ascii=False))
print("test-like =", json.dumps(d["testlike"], ensure_ascii=False))
Path(sys.argv[2]).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
print("REPORT_OK")
PY
REP_RC=$?
echo "report_check rc=$REP_RC"
if [ "$REP_RC" -ne 0 ]; then echo "[FAIL] 报告不完整或验收未过"; exit 4; fi

echo ""
echo "----- fuse13 关键原文（供你贴进 REPORT）-----"
grep -E '【验收点|【算子 × 单一子集】|^prob |^rank |^logit |^sqrt |^log |→ rank|【精确搜索】|【现方案】|^c[0-9]|【裁决】| 全集 Δ| oof  Δ|test-like 同号|→ ' "$LOGS/fuse13.log" || true

echo ""
echo "===== 任务 3：CSV 校验 ====="
CSV=$FUSE13/submission_best.csv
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
  sha256sum "$OUT/submission_upload.csv"
  wc -c "$OUT/submission_upload.csv"
else
  echo "[INFO] 本次没出 CSV（adopted=false，判据没过）。这是允许的结果，不算失败，"
  echo "       更不要拿旧 CSV 顶一份新的交上去。"
fi
cp -f "$FUSE13/fuse_report.json" "$OUT/fuse_report_chosen.json"

echo ""
echo "===== 任务 4：一句话结论 ====="
"$CXR_PYTHON" - "$OUT/fuse_report_chosen.json" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1], encoding="utf-8").read())
pc = d.get("perclass") or {}
ops = sorted(set((pc.get("per_class_op") or {}).values()))
b = (d.get("baseline") or {}).get("auc_all")
print(f"现方案(逐类×概率平均)      {b}")
print(f"本方案(逐类×逐算子×精确池)  {pc.get('auc_all')}")
print(f"增益 {d.get('gain_full'):+.5f}   采纳 {d.get('adopted')}   算子 {ops}")
if any(o != "prob" for o in ops):
    print("")
    print("[BLOCK] 本方案用到了非 prob 算子 —— CSV 可以上传（比赛交的就是 CSV），")
    print("        但最终交付的 submit/code/predict.py 目前只做概率平均，必须先补整批融合。")
    print("        这条我这边补，别在服务器上改交付代码。")
PY

echo ""
echo "===== 回传清单 ====="
echo "  $LOGS/fuse13.log"
echo "  $LOGS/fuse13_report_dump.json"
echo "  $LOGS/csv.log"
echo "  $OUT/fuse_report_chosen.json"
if [ -f "$OUT/submission_upload.csv" ]; then
  echo "  $OUT/submission_upload.csv   ← 可以上传"
else
  echo "  （本次未出 CSV，adopted=false）"
fi
echo "===== b1119a FUSE-ONLY DONE $(date '+%F %T') ====="
