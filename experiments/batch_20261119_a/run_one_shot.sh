# ⚠️ 不要再用这份脚本推给黄建豪：只有 5~8 分钟，违反 ops/TASK_DELIVERY_RULES.md
#    第一、二、四条（纯计算类不得单独成轮）。保留仅作历史记录。
#
#!/bin/bash
# batch_20261119_a 第三段：一次性生成**一份**候选 CSV（无 GPU，5~8 分钟）
#
# 为什么只出一份、且是这两份之一：
#   官方 valid 的 macro-AUC 95% CI 半宽是 ±0.0187（1115a 诊断批），而盘子里
#   所有还能动的量级都在 0.001 —— 本地测不出任何"会涨"的改动。唯一在线上
#   真正涨过分（77.51→77.63，+0.12）的机制是**换成员组合**，而且那次本地
#   valid 只动了 0.0003。所以这一份不追求"本地更高"，只追求：
#       「本地不降 + 成员组合与现方案不同」
#
#   满足这两条的只有一个有原则的做法：
#     A. --ops prob --min-gain 0 在 13 成员上做 2^13 全池精确枚举。
#        精确解在数学上包含贪心解，所以 AUC 必然 >= 现方案 0.82237；
#        而贪心曾经走过的那条路只是 8192 个池里的一个，精确解大概率落在
#        别的池上 —— 那就是"免费的不同"。
#     B. 如果 A 选出来的成员集合与逐类分配**与现方案完全一致**（说明贪心
#        其实已经走到全局最优），A 就没有意义。此时仍然把 B 跑出来，但
#        **只作为参考数字，不推荐上传**：
#        剔除 4 个 167MB 的大块（w01/w02/x01/x02），在剩下 9 个小成员里
#        精确搜索。这 9 个合计 504.50MB，**超预算 4.5MB**，所以精确搜索会
#        自然退到 8 个成员（403~466MB）。
#        但这份一个 convnext_base 都没有 —— 而 convnext_base 是现方案里
#        最强的单体（w01 在 10 类里被用到 7 类）。所以 B 大概率**低于**现方案，
#        拿它去占掉一次上传机会不划算。脚本会把 B 的数字打出来，
#        但明确标注不推荐，除非你看完数字后自己决定赌。
#
# 无关卡：纯 numpy 读现成 npz，登录节点直接跑。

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
VNPZ=results/batch_20261110_a/_probs15/valid_probs15.npz
TNPZ=results/batch_20261110_a/_probs15/test_probs15.npz

echo "===== b1119a ONE-SHOT $(date '+%F %T') ====="
echo "host=$(hostname) pwd=$PWD"
echo "[INFO] 本段不需要 GPU，登录节点直接跑；约 5~8 分钟"

echo ""
echo "===== 任务 0：门卫 ====="
git fetch origin || echo "[WARN] fetch rc=$?"
git checkout main || echo "[WARN] checkout rc=$?"
git pull --ff-only || echo "[WARN] pull rc=$?"
HEAD=$(git rev-parse HEAD)
echo "HEAD=$HEAD"
for pat in 'dense[order] = obs.cumsum()' '--min-gain' '--ops'; do
  if grep -qF -- "$pat" scripts/fuse_search.py; then
    echo "[OK] fuse_search.py 含 $pat"
  else
    echo "[FAIL] fuse_search.py 缺 $pat，HEAD 没拉到最新"
    exit 4
  fi
done
for f in "$VNPZ" "$TNPZ" "$PADLIST" "$BASE_JSON"; do
  if [ -s "$f" ]; then echo "[OK] $f"; else echo "[FAIL] 缺 $f"; exit 4; fi
done

grep -v pad320 "$PADLIST" | grep -v '^$' > "$SCRATCH/m13.txt"
N13=$(wc -l < "$SCRATCH/m13.txt")
echo "13 成员清单 $N13 行"
if [ "$N13" -ne 13 ]; then echo "[FAIL] 清单不是 13 行"; cat "$SCRATCH/m13.txt"; exit 4; fi

# 现方案的成员与逐类分配，用来判断「A 到底有没有给出实质不同的解」
cp -f "$BASE_JSON" "$SCRATCH/baseline_pick.json"

# ---------------------------------------------------------------- A
echo ""
echo "===== A：13 成员 × prob 精确枚举（2^13，min-gain 0）====="
A=$OUT/_oneshot_A
mkdir -p "$A"
"$CXR_PYTHON" scripts/fuse_search.py \
  --valid-npz "$VNPZ" --test-npz "$TNPZ" \
  --run-ids-file "$SCRATCH/m13.txt" \
  --data-dir "$CXR_DATA" \
  --out-dir "$A" \
  --budget-mb 500 \
  --ops prob \
  --min-gain 0 \
  --baseline-json "$BASE_JSON" \
  --emit-csv 2>&1 | tee "$LOGS/oneshot_A.log"
A_RC=${PIPESTATUS[0]}
echo "A rc=$A_RC"
if [ "$A_RC" -ne 0 ]; then echo "[FAIL] A 非零退出，原样回传日志"; tail -60 "$LOGS/oneshot_A.log"; exit 4; fi

# A 与现方案是否「实质相同」：并集成员集合 + 每类的成员集合，两者都一致才算相同
"$CXR_PYTHON" - "$A/fuse_report.json" "$SCRATCH/baseline_pick.json" > "$SCRATCH/a_same.txt" 2>&1 <<'PY'
import json, sys
from pathlib import Path
a = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
b = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
pa, pb = a["perclass"], b["perclass"]
set_a = set(pa["union_members"])
set_b = set(pb["union_members"])
same_union = set_a == set_b
same_per = True
for c in range(1, 11):
    k = f"c{c}"
    if set(pa["per_class_members"][k]) != set(pb["per_class_members"][k]):
        same_per = False
        break
print(f"A  auc_all={pa['auc_all']:.6f}  baseline={pb['auc_all']:.6f}  "
      f"Δ={pa['auc_all']-pb['auc_all']:+.6f}")
print(f"A  并集={len(set_a)} 成员 {pa['union_mb']:.2f} MB")
print(f"   现方案={len(set_b)} 成员 {pb['union_mb']:.2f} MB")
print(f"并集成员集合相同: {same_union}")
print(f"逐类成员分配相同: {same_per}")
print(f"实质相同: {same_union and same_per}")
print("SAME=" + ("1" if (same_union and same_per) else "0"))
PY
cat "$SCRATCH/a_same.txt"
SAME=$(grep -oP 'SAME=\K[01]' "$SCRATCH/a_same.txt" | head -1)
echo "A 实质相同 = ${SAME:-?}"
if [ -z "${SAME:-}" ]; then echo "[FAIL] 没能判定 A 与现方案是否相同"; exit 4; fi

if [ "$SAME" = "0" ]; then
  echo ""
  echo "→ A 给出了与现方案**实质不同**的解，且 AUC 不低于现方案。用 A。"
  CHOSEN=$A
  WHY="A：13 成员精确枚举，本地不降、成员组合与现方案不同"
else
  echo ""
  echo "→ A 与现方案实质相同（贪心其实已到全局最优），A 没有意义。降级到 B。"
  # ------------------------------------------------------------ B
  echo ""
  echo "===== B：剔除 4 个 167MB 大块，在 9 个小成员里精确搜索 ====="
  grep -v -e 'w01_convnextbase_full_e10_grouped_hflip_s42' \
          -e 'w02_convnextbase_full_e10_grouped_hflip_s7' \
          -e 'x01_convnextbase_mixup02_e6_s42' \
          -e 'x02_convnextbase_mixup02_e10_s42' \
          "$SCRATCH/m13.txt" > "$SCRATCH/m9.txt"
  N9=$(wc -l < "$SCRATCH/m9.txt")
  echo "9 成员清单 $N9 行"
  if [ "$N9" -ne 9 ]; then echo "[FAIL] 清单不是 9 行"; cat "$SCRATCH/m9.txt"; exit 4; fi
  cat "$SCRATCH/m9.txt"
  # 体积账如实摆出来：9 个不含大块的成员合计 504.50MB，**超预算 4.5MB**，
  # 所以精确搜索会自然落到 8 个成员（403~466MB）。这不影响 B 成立 ——
  # B 的意义是「成员里一个 convnext_base 都没有」，那才是最结构性的不同。
  # 这里只断言「至少有一个成员单独就装得下」，剩下的交给 fuse_search 的
  # mask_sizes + best_overall（它只会在合规池里取最优）。
  "$CXR_PYTHON" - "$VNPZ" "$SCRATCH/m9.txt" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
want = [x.strip() for x in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if x.strip()]
sizes = []
tot = 0.0
for rid in want:
    mb = float(json.loads(str(d[f"{rid}__meta"]))["fp16_mb"])
    sizes.append(mb)
    tot += mb
    print(f"  {rid:<48}{mb:>8.2f} MB")
print(f"  九个合计 {tot:.2f} MB（预算 500）")
assert min(sizes) <= 500.0, "最小的成员都装不下，数据不对"
if tot > 500.0:
    print(f"  [INFO] 超预算 {tot-500:.2f} MB —— 精确搜索会自动选 8 个，"
          f"这正是预期的退让，不是失败")
else:
    print(f"  [OK] 九个全能塞进 500MB，余量 {500-tot:.2f} MB")
PY
  SUM_RC=$?
  echo "m9_sum rc=$SUM_RC"
  if [ "$SUM_RC" -ne 0 ]; then echo "[FAIL] 9 个小成员的体积信息读不出来"; exit 4; fi

  B=$OUT/_oneshot_B
  mkdir -p "$B"
  "$CXR_PYTHON" scripts/fuse_search.py \
    --valid-npz "$VNPZ" --test-npz "$TNPZ" \
    --run-ids-file "$SCRATCH/m9.txt" \
    --data-dir "$CXR_DATA" \
    --out-dir "$B" \
    --budget-mb 500 \
    --ops prob \
    --min-gain 0 \
    --baseline-json "$BASE_JSON" \
    --emit-csv 2>&1 | tee "$LOGS/oneshot_B.log"
  B_RC=${PIPESTATUS[0]}
  echo "B rc=$B_RC"
  if [ "$B_RC" -ne 0 ]; then echo "[FAIL] B 非零退出，原样回传日志"; tail -60 "$LOGS/oneshot_B.log"; exit 4; fi
  CHOSEN=""
  WHY="A 与现方案实质相同（贪心已到全局最优）。B 仅供参考，不推荐上传 —— 它没有 convnext_base，预期低于现方案"
fi

# ---------------------------------------------------------------- 汇总
echo ""
echo "===== 最终结论 ====="
echo "WHY = $WHY"
# CHOSEN 为空时用 A 的报告（那是主方案的真相），别对空路径做 cp
REP_SRC="${CHOSEN:-$A}/fuse_report.json"
cp -f "$REP_SRC" "$OUT/oneshot_report.json"
echo "$WHY" > "$OUT/oneshot_why.txt"
"$CXR_PYTHON" - "$OUT/oneshot_report.json" "$WHY" <<'PY'
import json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
pc = d["perclass"]
print(f"理由     {sys.argv[2]}")
print(f"auc_all  {pc['auc_all']:.6f}   (现方案 {(d.get('baseline') or {}).get('auc_all')})")
print(f"无PA     {pc['auc_nopa']:.6f}")
print(f"并集     {len(pc['union_members'])} 成员 {pc['union_mb']:.2f} MB")
print(f"adopted  {d['adopted']}   gain_full {d['gain_full']:+.6f}")
print(f"CV       {json.dumps(d['cv'], ensure_ascii=False)}")
print(f"testlike {json.dumps(d['testlike'], ensure_ascii=False)}")
print("成员:")
for m in pc["union_members"]:
    print("   ", m)
print("逐类:")
for c in range(1, 11):
    k = f"c{c}"
    print(f"   c{c:<2} {pc['per_class_auc'][k]:.4f}  "
          + ", ".join(x.split("_")[0] for x in pc["per_class_members"][k]))
PY

if [ -z "$CHOSEN" ]; then
  echo ""
  echo "===== 本轮无候可选 ====="
  echo "A 与现方案实质相同（13 成员里贪心已到全局最优），B 不推荐。"
  echo "**不要上传任何东西**，现方案 77.63 保持不动。"
  echo ""
  echo "这不是「没跑」而是「跑完确认没有可涨的」：本地官方 valid 的 95% CI 半宽"
  echo "是 ±0.0187，而盘子里所有剩余改动都在 0.002 以内，小一个数量级。"
  echo "B 的数字在 $LOGS/oneshot_B.log，只作参考。"
  echo ""
  echo "===== b1119a ONE-SHOT DONE（无候）$(date '+%F %T') ====="
  exit 0     # 无候是有效结论，不是失败
fi

CSV=$CHOSEN/submission_best.csv
echo ""
echo "===== CSV 校验 ====="
if [ -f "$CSV" ]; then
  "$CXR_PYTHON" - "$CSV" "$OLD_CSV_SHA" <<'PY' 2>&1 | tee "$LOGS/oneshot_csv.log"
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
  cp -f "$CSV" "$OUT/submission_oneshot.csv"
  echo ""
  echo "===== 要上传的就是这个 ====="
  sha256sum "$OUT/submission_oneshot.csv"
  wc -c "$OUT/submission_oneshot.csv"
  echo "$WHY" > "$OUT/oneshot_why.txt"
else
  echo "[FAIL] 选定方案没出 CSV（adopted=false）"
  echo "       说明连 --min-gain 0 都没过 CV 那道坎，本轮无候可选，原样回传日志。"
  exit 4
fi

echo ""
echo "===== 回传清单 ====="
echo "  $OUT/submission_oneshot.csv   ← 唯一的待上传文件"
echo "  $OUT/oneshot_report.json"
echo "  $OUT/oneshot_why.txt"
echo "  $LOGS/oneshot_A.log"
[ -f "$LOGS/oneshot_B.log" ] && echo "  $LOGS/oneshot_B.log"
echo "  $SCRATCH/a_same.txt"
echo "===== b1119a ONE-SHOT DONE $(date '+%F %T') ====="
