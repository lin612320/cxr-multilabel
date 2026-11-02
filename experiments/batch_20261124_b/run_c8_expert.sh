#!/bin/bash
# batch_20261124_b —— c8 专家：先问「池里有没有更强的 c8 单模」（零训练成本），
#                     再补三个池外架构当替补，最后只在体积合规时出替换 CSV。
#
# ============================ 这一批要解决什么 ============================
#
# 现状：线上 77.72（control_backup）。逐类 AUC 里 c8 = 0.730624，是最低的一类。
#       而且 `candidate_manifest.json` 里四次对照的 per_class_delta 都写着
#       c8 = +0.0 —— 之前所有换成员/换算子的动作**一次都没动过 c8**。
#
# 为什么挑 c8 而不是最低的 c1：
#   c1 只有 24 个阳性 study，Hanley–McNeil 标准误 ≈ ±0.058，本地量它等于量噪声，不可验证。
#   c8 有 214 个阳性，标准误 ≈ ±0.021 —— 是唯一「量得出、也打得动」的弱类。
#   c8 从 0.7306 到 0.7800 ⇒ macro +0.00494 ⇒ 展示分 +0.49（本地 macro 与展示分
#   是 ×100 的关系，77.71→77.72 那次 +0.0001024 已验证过）。
#
# c8 现在这 4 个成员：i05(effv2s) / k04(cnx_s) / m02(cnx_t_ssl) / t02(effv2s)
#   → **i05 和 t02 是同一个架构的两个种子**，冗余最高。
#   而整个 13 成员池里一个 transformer 都没有（全是 CNN）。
#
# 所以本批四件事：
#   A. 零成本诊断：把 13 成员在**每一类**各自的 AUC 算出来（ops/agg_diagnose.py
#      --member-class-table）。回答「c8 上池里是不是已经有更强的单模」。
#      若有 → 直接换，**并集不变、体积零增长**，这是本批最便宜的一条。
#   B. 补三个池外架构（都复用已经冻结的 config，只换 model 名/不加新配方）：
#        s01  swin_t        —— 池里唯一的 transformer 归纳偏置
#        i06  densenet121   —— 6.96M，池里没有；体积增量最小
#        i08  resnet50      —— 25.6M，池里没有
#      三个都用 h06 配方（grouped_batch + hflip 0.5 + epochs 6），
#      与 i06/i08 历史 config 逐字节一致，唯一变量是架构。
#   C. 新成员在 c8 上是否比 c8 列里最弱的那个强 ≥ +0.010 → 出替换 CSV。
#   D. 体积门卫：force_swap 自己算并集，超 500 就拒，**不硬造**。
#
# ============================ 两条硬约束 ============================
#   第 8 条 500MB：计入「推理实际加载的权重 + config + 归一化统计量 + 引擎」。
#     现方案 7 个模型文件合计 420,523,461 B（401.1 MiB，w02 用 int8 存）。
#     本批每个新成员都只出 CSV，不改部署包；体积一律交给 force_swap 的门卫判。
#   第 7 条延迟：只有 RTX5090（111ms @ batch1），集群无 T4，本批不测延迟。
#
# 时间：13 成员 valid+test 概率 ~5min + 诊断 ~1min + 三次训练 6+10+18min
#       + 3 个新成员概率 ~3min + 合并诊断 ~2min + CSV ~2min ≈ 45~50 分钟。
#
# 跑法（必须 sbatch，登录节点无 GPU）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=3:50:00 \
#     --wrap="bash experiments/batch_20261124_b/run_c8_expert.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_b
LOGS=$OUT/logs
PROBS=$OUT/_probs
mkdir -p "$LOGS" "$PROBS"

CACHE_ROOTS="$HOME/projects/cxr-cache $HOME/projects/cxr-cache/pad_aspect"
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
PERCLASS=ops/perclass_w02.json
POOLLIST=experiments/batch_20261109_a/ensemble_members.txt

C8=8                 # c8 的类号（1-based）
C8_BASE_AUC=0.7306238   # 现方案 c8 逐类 AUC（从 candidate_manifest.json 独立复算）
SWAP_GAIN=0.0100        # 新成员在 c8 上比旧成员高这么多才值得换

ts () { date '+%H:%M:%S'; }

echo "===== b1124b c8 EXPERT ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：环境、前置、落盘门卫 ====="
nvidia-smi -L 2>/dev/null | grep -q '^GPU' || { echo "[FAIL] 无 GPU，必须 sbatch"; exit 4; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

"$CXR_PYTHON" ops/check_cache.py "$CXR_CACHE_320" --expect-size 320 2>&1 | tee "$LOGS/check_cache.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[FAIL] 缓存校验没过"; exit 4; }

if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
MD5=$(md5sum "$SPLIT" | awk '{print $1}')
[ "$MD5" = "bb6f3d283154c2aee6cf898dd9db33cd" ] || { echo "[FAIL] split md5 不符"; exit 4; }
echo "[OK] split md5 $MD5"

for f in ops/agg_diagnose.py ops/force_swap.py "$PERCLASS" "$VALID_LABELS" "$POOLLIST"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done

# 底座 = 线上 77.72 那一份。c8 的替换是在它上面做的，所以必须能读到。
BASE_CSV=""
for c in "11.01作业/提交_20261101/submission.csv" \
         "11.01作业/提交_20261101/cand_control_backup.csv" \
         "results/gpt_20261101_q/deploy_v1/q_control_backup/submission.csv"; do
  [ -s "$c" ] && { BASE_CSV=$c; break; }
done
[ -n "$BASE_CSV" ] || { echo "[FAIL] 找不到底座 CSV（线上 77.72 那份）"; exit 4; }
B_SHA=$(sha256sum "$BASE_CSV" | awk '{print $1}')
echo "[OK] 底座 $BASE_CSV"
# 底座必须就是线上 77.72 那一份。历史上因为「底座版本混用」踩过三次，
# 所以这里认 sha 不认文件名 —— 但**必须先去掉 CR 再算**：
# 仓库 .gitattributes 是 `* text=auto eol=lf`，同一份文件在 Windows 检出是 CRLF
# （原始 sha fb74c4f0…）、在 Linux 检出是 LF（原始 sha c0925ae9…），
# 去 CR 之后两边都是 c0925ae9c70e9025…。判据用这个才跨平台稳定。
B_SHA=$(sha256sum "$BASE_CSV" | awk '{print $1}')
B_SHA_NORM=$("$CXR_PYTHON" -c "
import hashlib, sys
b = open(sys.argv[1], 'rb').read().replace(b'\r\n', b'\n')
print(hashlib.sha256(b).hexdigest())
" "$BASE_CSV")
echo "     原始 sha256 $B_SHA"
echo "     去CR sha256 $B_SHA_NORM"
case "$B_SHA_NORM" in
  c0925ae9c70e9025*) echo "     [OK] 去CR 前缀 c0925ae9 与 77.72 一致（Windows 侧即 fb74c4f0）" ;;
  *) echo "[FAIL] 去CR sha 不是 c0925ae9…，取错文件了，停下"; exit 4 ;;
esac

# c8 那一列必须恰好是这 4 个成员，否则下面的「最弱成员」推断全错
"$CXR_PYTHON" - "$PERCLASS" "$C8" <<'PY' || exit 4
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
pc = d.get("per_class_members") or d.get("perclass", {}).get("per_class_members")
c = f"c{sys.argv[2]}"
ms = pc[c]
print(f"[OK] {c} 现成员 {len(ms)} 个：")
for m in ms:
    print(f"       {m}")
assert len(ms) == 4, f"{c} 成员数 {len(ms)} != 4，与预期不符，先停下核对"
arch = [m.split("_")[1] for m in ms]
print(f"     架构 {arch}")
assert arch.count("efficientnetv2s") == 2, "预期 c8 里有两个 effv2s（i05/t02），冗余点就在这里"
PY

# 13 成员清单（去掉 pad320：交付的 utils.py 只有 direct-stretch 预处理，
# pad-aspect 成员选进部署集会静默掉分）
grep -v pad320 "$POOLLIST" | grep -v '^$' > "$OUT/m13.txt"
N13=$(wc -l < "$OUT/m13.txt")
[ "$N13" -eq 13 ] || { echo "[FAIL] 池清单不是 13 行（实际 $N13）"; exit 4; }
mapfile -t IDS13 < "$OUT/m13.txt"
echo "[OK] 池 $N13 成员"
printf '       %s\n' "${IDS13[@]}"

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：13 成员概率（valid 图级 + test study 级）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" scripts/collect_member_probs.py \
  --run-ids "${IDS13[@]}" --split valid \
  --data-dir "$CXR_DATA" --cache-root $CACHE_ROOTS \
  --batch-size 64 --workers 4 --save-image-level \
  --out "$PROBS/valid13_img.npz" 2>&1 | tee "$LOGS/collect_valid13.log"
echo "  valid rc=${PIPESTATUS[0]} $(ts)"

"$CXR_PYTHON" scripts/collect_member_probs.py \
  --run-ids "${IDS13[@]}" --split test \
  --data-dir "$CXR_DATA" --cache-root $CACHE_ROOTS \
  --batch-size 64 --workers 4 \
  --out "$PROBS/test13.npz" 2>&1 | tee "$LOGS/collect_test13.log"
echo "  test  rc=${PIPESTATUS[0]} $(ts)"

[ -s "$PROBS/valid13_img.npz" ] || { echo "[FAIL] valid13_img.npz 没落盘，后面全废"; exit 4; }

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：零成本诊断 —— 13 成员 × 每一类 各自的 AUC ====="
"$CXR_PYTHON" ops/agg_diagnose.py \
  --npz "$PROBS/valid13_img.npz" --labels-csv "$VALID_LABELS" \
  --per-class-json "$PERCLASS" --member-class-table \
  --out "$OUT/member_class_13.json" 2>&1 | tee "$LOGS/member_class_13.log"
echo "  诊断 rc=${PIPESTATUS[0]} $(ts)"

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：池内自动裁决（能不能不训练就把 c8 换了）====="
PICK_POOL="$OUT/pick_pool.txt"
: > "$PICK_POOL"
if [ -s "$OUT/member_class_13.json" ]; then
  "$CXR_PYTHON" - "$OUT/member_class_13.json" "$PERCLASS" "$C8" "$SWAP_GAIN" "$PICK_POOL" <<'PY' 2>&1 | tee "$LOGS/pick_pool.log"
import json, sys
mct = json.load(open(sys.argv[1], encoding="utf-8"))["member_class_table"]
pcj = json.load(open(sys.argv[2], encoding="utf-8"))
pc = pcj.get("per_class_members") or pcj.get("perclass", {}).get("per_class_members")
C = int(sys.argv[3]); NEED = float(sys.argv[4]); out = sys.argv[5]

tbl = {r["rid"]: r["per_class"][str(C)] for r in mct["rows"]}
pos = mct["positives"][C - 1]
cur = pc[f"c{C}"]
# Hanley–McNeil 的 AUC 标准误：单模的精度上限就在这里，先把它印出来，
# 免得把 ±0.02 的抖动当成"更强"。
A = 0.730624
n1 = pos
n0 = mct["n_study"] - pos
if n1 and n0 > 0:
    q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
    var = (A * (1 - A) + (n1 - 1) * (q1 - A * A) + (n0 - 1) * (q2 - A * A)) / (n1 * n0)
    print(f"c{C} 阳性 {n1} / 阴性 {n0}，单模 AUC 的标准误 ≈ ±{var ** 0.5:.3f}"
          f"（4 成员融合后更小，但不会小于 ±0.01）")
else:
    print(f"c{C} 阳性 {pos}（阳性太少，不裁决）")
print("")
print(f"{'成员':<50}{'c' + str(C) + ' AUC':>10}{'宏平均':>10}")
print("-" * 72)
for r in sorted(mct["rows"], key=lambda x: -(x["per_class"][str(C)] if x["per_class"][str(C)] == x["per_class"][str(C)] else -1)):
    short = r["rid"]
    mark = "  ← c8 列" if short in cur else ""
    v = r["per_class"][str(C)]
    print(f"{short:<50}{(v if v == v else float('nan')):>10.4f}{r['macro']:>10.4f}{mark}")

incul = [(tbl[m], m) for m in cur if tbl.get(m) == tbl.get(m)]
if not incul:
    print("\n[WARN] c8 列里没有一个成员的概率在这份 npz 里，无法裁决"); raise SystemExit(0)
w_auc, w_rid = min(incul)
outc = [(a, r) for r, a in tbl.items() if r not in cur and a == a]
print("")
print(f"c8 列里最弱的成员：{w_rid}  c8={w_auc:.4f}")
if not outc:
    print("池里没有 c8 列之外的可用成员"); raise SystemExit(0)
b_auc, b_rid = max(outc)
print(f"池里 c8 列之外最强的：{b_rid}  c8={b_auc:.4f}")
gain = b_auc - w_auc
print(f"Δ = {gain:+.4f}（门槛 +{NEED:.3f}）")
# 并集 = 逐类表里出现过的成员。新成员要是不在这个并集里，换进去就会**增加**体积，
# 所以这里必须算清楚再说话，不能默认"池内成员就是免费"。
union = set()
for v in pc.values():
    union.update(v)
free = b_rid in union
print(f"部署并集 {len(union)} 成员；{b_rid} "
      f"{'已在并集里 → 体积零增长' if free else '不在并集里 → 体积会增加，交给 force_swap 的门卫判'}")
if gain >= NEED:
    print(f"→ 换：{w_rid}  →  {b_rid}")
    open(out, "w", encoding="utf-8").write(f"{w_rid}\t{b_rid}\t{gain:.6f}\n")
else:
    print("→ 池内没有明显更强的 c8 单模，走训练那条路")
PY
else
  echo "  [WARN] 没有 member_class_13.json，跳过池内裁决"
fi

NCSV=0
CANDS="$OUT/candidates.txt"
: > "$CANDS"

add_pool_csv () {   # $1=旧成员  $2=新成员  $3=Δ  $4=标签
  local o=$1 n=$2 tag=$4
  echo "  --- 池内替换 [$tag] $o → $n"
  "$CXR_PYTHON" ops/force_swap.py \
    --base-csv "$BASE_CSV" --per-class-json "$PERCLASS" \
    --npz "$PROBS/test13.npz" \
    --replace "${o}=${n}" \
    --out "$PROBS/cand_c8_pool_${tag}.csv" --budget-mb 500 2>&1 | tee "$LOGS/swap_pool_${tag}.log"
  # 紧跟管道读 PIPESTATUS[0]，否则拿到的是 tee 的状态（永远是 0）
  local rc=${PIPESTATUS[0]}
  return "$rc"
}

if [ -s "$PICK_POOL" ]; then
  W=$(awk -F'\t' 'NR==1{print $1}' "$PICK_POOL")
  B=$(awk -F'\t' 'NR==1{print $2}' "$PICK_POOL")
  G=$(awk -F'\t' 'NR==1{print $3}' "$PICK_POOL")
  if add_pool_csv "$W" "$B" "$G" "auto"; then
    echo "c8_pool_auto	$PROBS/cand_c8_pool_auto.csv	Δc8=$G	池内换 c8：$W → $B" >> "$CANDS"
    NCSV=$((NCSV+1))
  else
    echo "  [WARN] 池内替换没出 CSV（看上面的 FAIL 原因）"
  fi
fi

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：训三个池外架构（串行，约 34 分钟）====="
# 三个 config 都已冻结在 git 里；本批**只换 --out / --run-id**，一个键都不改。
# 名字统一加 _c8 后缀，避免和 20261105_a 的历史目录混淆（collect 的 find_ckpt
# 是 `*/<run_id>/best.pth` 取 sorted 第一个，同名会撞）。
declare -A CFG=(
  [s01]=experiments/batch_20261124_b/configs/s01_swint_full_e6_grouped_hflip_s7.yaml
  [i06]=experiments/batch_20261105_a/configs/i06_densenet121_full_e6_grouped_hflip_s7.yaml
  [i08]=experiments/batch_20261105_a/configs/i08_resnet50_full_e6_grouped_hflip_s7.yaml
)
NEW_OK=""
declare -A NEW_ID
for r in s01 i06 i08; do
  c=${CFG[$r]}
  if [ ! -s "$c" ]; then echo "  [FAIL] 缺 $r 的 config: $c"; continue; fi
  grep -qxF 'valid_official: true' "$c" || { echo "  [FAIL] $r 不是全量口径"; continue; }
  grep -qxF 'size: 320' "$c"          || { echo "  [FAIL] $r 的 size 不是 320"; continue; }
  TAG=$(basename "$c" .yaml)_c8
  NEW_ID[$r]=$TAG
  echo "  --- $TAG 开始 $(ts)  model=$(grep -m1 '^model:' "$c" | awk '{print $2}')"
  "$CXR_PYTHON" src/train.py --config "$c" --out "$OUT/$TAG" \
    --run-id "$TAG" --data-split "$SPLIT" > "$LOGS/train_$r.log" 2>&1
  RC=$?
  echo "  $TAG rc=$RC 结束 $(ts)"
  if [ "$RC" -eq 0 ] && [ -s "$OUT/$TAG/metrics.json" ] && [ -s "$OUT/$TAG/best.pth" ]; then
    "$CXR_PYTHON" -c "
import json
m=json.load(open('$OUT/$TAG/metrics.json',encoding='utf-8'))
print('    train_images=%s macro_auc=%.6f e%s %s分钟  agg=%s'%(m.get('train_images'),
  m.get('macro_auc') or -1, m.get('epochs'), m.get('minutes'), m.get('agg')))
assert m.get('train_images')==30344, '不是全量口径'
" && NEW_OK="$NEW_OK $r" || echo "    [FAIL] 不是全量口径"
  else
    echo "    [FAIL] 没落盘"; tail -20 "$LOGS/train_$r.log"
  fi
done
echo "新成员成功：[${NEW_OK} ]"

# ================================================================ 任务 5
echo ""
echo "===== 任务 5：新成员概率（valid 图级 + test study 级）====="
if [ -n "$NEW_OK" ]; then
  NEWIDS=""
  for r in $NEW_OK; do NEWIDS="$NEWIDS ${NEW_ID[$r]}"; done
  "$CXR_PYTHON" scripts/collect_member_probs.py \
    --run-ids $NEWIDS --split valid \
    --data-dir "$CXR_DATA" --cache-root $CACHE_ROOTS \
    --batch-size 64 --workers 4 --save-image-level \
    --out "$PROBS/valid_new_img.npz" 2>&1 | tee "$LOGS/collect_valid_new.log"
  echo "  valid rc=${PIPESTATUS[0]} $(ts)"

  "$CXR_PYTHON" scripts/collect_member_probs.py \
    --run-ids $NEWIDS --split test \
    --data-dir "$CXR_DATA" --cache-root $CACHE_ROOTS \
    --batch-size 64 --workers 4 \
    --out "$PROBS/test_new.npz" 2>&1 | tee "$LOGS/collect_test_new.log"
  echo "  test  rc=${PIPESTATUS[0]} $(ts)"
fi

# ================================================================ 任务 6
echo ""
echo "===== 任务 6：把新成员并进池，再算一次 成员×逐类 ====="
if [ -s "$PROBS/valid13_img.npz" ] && [ -s "$PROBS/valid_new_img.npz" ]; then
  "$CXR_PYTHON" - "$PROBS/valid13_img.npz" "$PROBS/valid_new_img.npz" "$PROBS/valid16_img.npz" <<'PY' 2>&1 | tee "$LOGS/merge_npz.log"
import sys
import numpy as np
a = np.load(sys.argv[1], allow_pickle=True)
b = np.load(sys.argv[2], allow_pickle=True)
if not np.array_equal(a["study_ids"], b["study_ids"]):
    print("[FAIL] 两份 npz 的 study_ids 不一致 —— 合并会静默错位，停止")
    raise SystemExit(4)
if not np.array_equal(a["study_idx"], b["study_idx"]):
    print("[FAIL] study_idx 不一致，停止")
    raise SystemExit(4)
store = {}
for k in a.files:
    store[k] = a[k]
n_add = 0
for k in b.files:
    if k in store:
        continue
    store[k] = b[k]
    if k.endswith("__img"):
        n_add += 1
np.savez_compressed(sys.argv[3], **store)
print(f"合并完成：池 {sum(1 for k in a.files if k.endswith('__img'))} 成员"
      f" + 新 {n_add} 成员 → {sys.argv[3]}")
PY
  if [ -s "$PROBS/valid16_img.npz" ]; then
    "$CXR_PYTHON" ops/agg_diagnose.py \
      --npz "$PROBS/valid16_img.npz" --labels-csv "$VALID_LABELS" \
      --per-class-json "$PERCLASS" --member-class-table \
      --out "$OUT/member_class_16.json" 2>&1 | tee "$LOGS/member_class_16.log"
    echo "  诊断 rc=${PIPESTATUS[0]} $(ts)"
  fi
else
  echo "  [WARN] 缺 npz，跳过合并与二次诊断"
fi

# ================================================================ 任务 7
echo ""
echo "===== 任务 7：新成员自动裁决（在 c8 上比最弱旧成员高 ≥ +$SWAP_GAIN 才换）====="
PICK_NEW="$OUT/pick_new.txt"
: > "$PICK_NEW"
if [ -s "$OUT/member_class_16.json" ]; then
  "$CXR_PYTHON" - "$OUT/member_class_16.json" "$PERCLASS" "$C8" "$SWAP_GAIN" "$PICK_NEW" "$NEW_OK" <<'PY' 2>&1 | tee "$LOGS/pick_new.log"
import json, sys
mct = json.load(open(sys.argv[1], encoding="utf-8"))["member_class_table"]
pcj = json.load(open(sys.argv[2], encoding="utf-8"))
pc = pcj.get("per_class_members") or pcj.get("perclass", {}).get("per_class_members")
C = int(sys.argv[3]); NEED = float(sys.argv[4]); out = sys.argv[5]
new_short = set(sys.argv[6].split())

tbl = {r["rid"]: r["per_class"][str(C)] for r in mct["rows"]}
cur = pc[f"c{C}"]
lines = []
print(f"{'新成员':<50}{'c' + str(C) + ' AUC':>10}{'宏平均':>10}")
print("-" * 72)
for r in sorted(mct["rows"], key=lambda x: -(x["macro"])):
    if r["rid"].split("_")[0] not in new_short:
        continue
    v = r["per_class"][str(C)]
    print(f"{r['rid']:<50}{(v if v == v else float('nan')):>10.4f}{r['macro']:>10.4f}")

incul = [(tbl[m], m) for m in cur if m in tbl and tbl[m] == tbl[m]]
if not incul:
    print("\n[WARN] 拿不到旧成员的 c8 AUC"); raise SystemExit(0)
w_auc, w_rid = min(incul)
print("")
print(f"c8 列里最弱的旧成员：{w_rid}  c8={w_auc:.4f}")
for r in mct["rows"]:
    short = r["rid"].split("_")[0]
    if short not in new_short:
        continue
    v = r["per_class"][str(C)]
    if v != v:
        continue
    gain = v - w_auc
    verdict = "换" if gain >= NEED else "不换"
    print(f"  {r['rid']:<50} c8={v:.4f} Δ={gain:+.4f} → {verdict}")
    if gain >= NEED:
        lines.append(f"{w_rid}\t{r['rid']}\t{gain:.6f}\n")
if lines:
    open(out, "w", encoding="utf-8").writelines(lines)
else:
    print("\n→ 三个新架构在 c8 上都没超过门槛，本批不出新成员的 CSV（不硬造）")
PY
else
  echo "  [WARN] 没有 member_class_16.json，跳过新成员裁决"
fi

if [ -s "$PICK_NEW" ]; then
  while IFS=$'\t' read -r O N G; do
    [ -n "${O:-}" ] || continue
    TAG=$(echo "$N" | awk -F'_' '{print $1}')
    echo "  --- 新成员替换 [$TAG] $O → $N"
    "$CXR_PYTHON" ops/force_swap.py \
      --base-csv "$BASE_CSV" --per-class-json "$PERCLASS" \
      --npz "$PROBS/test13.npz" "$PROBS/test_new.npz" \
      --replace "${O}=${N}" \
      --out "$PROBS/cand_c8_new_${TAG}.csv" --budget-mb 500 2>&1 | tee "$LOGS/swap_new_${TAG}.log"
    if [ "${PIPESTATUS[0]}" -eq 0 ]; then
      echo "c8_new_${TAG}	$PROBS/cand_c8_new_${TAG}.csv	Δc8=$G	c8 换：$O → $N" >> "$CANDS"
      NCSV=$((NCSV+1))
    else
      echo "  [WARN] $TAG 没出 CSV（体积超 500 或概率缺失，看上面的 FAIL）"
    fi
  done < "$PICK_NEW"
fi

echo ""
echo "候选数 $NCSV"

# ================================================================ 任务 8
echo ""
echo "===== 任务 8：汇总 ====="
{
  echo "# batch_20261124_b — c8 专家（池内零成本裁决 + 三个池外架构）"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 底座（线上 77.72）"
  echo "  $BASE_CSV"
  echo "  sha256 $(sha256sum "$BASE_CSV" | awk '{print $1}')"
  echo ""
  echo "## 现方案 c8 逐类 AUC"
  echo "  $C8_BASE_AUC（candidate_manifest.json 独立复算）"
  echo ""
  echo "## 任务 2：13 成员 × 逐类 AUC（原文）"
  sed -n '/每个成员 × 每一类/,$p' "$LOGS/member_class_13.log" 2>/dev/null | head -60
  echo ""
  echo "## 任务 3：池内裁决"
  cat "$LOGS/pick_pool.log" 2>/dev/null || echo "(未跑)"
  echo ""
  echo "## 任务 4：新成员训练"
  for r in s01 i06 i08; do
    f="$OUT/${NEW_ID[$r]:-none}/metrics.json"
    if [ -s "$f" ]; then
      echo "  ${NEW_ID[$r]}"
      "$CXR_PYTHON" -c "
import json; m=json.load(open('$f',encoding='utf-8'))
print('    macro_auc=%.6f  train_images=%s  %s分钟'%(m.get('macro_auc') or -1,m.get('train_images'),m.get('minutes')))"
    else
      echo "  ${NEW_ID[$r]:-<无>} 未完成"
    fi
  done
  echo ""
  echo "## 任务 6：合并后 成员 × 逐类（原文）"
  sed -n '/每个成员 × 每一类/,$p' "$LOGS/member_class_16.log" 2>/dev/null | head -70
  echo ""
  echo "## 任务 7：新成员裁决"
  cat "$LOGS/pick_new.log" 2>/dev/null || echo "(未跑)"
  echo ""
  echo "## 候选"
  cat "$CANDS" 2>/dev/null || echo "(无)"
} > "$OUT/REPORT_batch20261124b.md"

echo ""
echo "--- 候选清单 ---"
cat "$CANDS" 2>/dev/null || true

echo ""
echo "--- CSV 校验 ---"
for f in "$PROBS"/cand_c8_*.csv; do
  [ -s "$f" ] || continue
  "$CXR_PYTHON" - "$f" <<'PY'
import csv, hashlib, sys
from pathlib import Path
p = Path(sys.argv[1]); raw = p.read_bytes()
rows = list(csv.reader(p.open(encoding="utf-8")))
per, study = {}, []
for r in rows[1:]:
    sid = r[1]
    if sid not in per: study.append(sid); per[sid] = 0
    per[sid] += 1
assert rows[0] == ["Subject_id","Study_id","Predict_class","Probability"], rows[0]
assert len(rows) == 14141 and len(study) == 1414
assert all(v == 10 for v in per.values())
vals = [float(r[3]) for r in rows[1:]]
assert all(0.0 <= x <= 1.0 for x in vals)
print(f"  {p.name:<34} {len(raw)} B  CR={raw.count(bytes([13]))}  "
      f"sha={hashlib.sha256(raw).hexdigest()[:16]}  OK")
PY
done

echo ""
echo "===== 回传清单（就这些，不要打包、不要写报告）====="
echo "  $LOGS/member_class_13.log      ← 13 成员 × 10 类 AUC 表（本批最重要）"
echo "  $LOGS/pick_pool.log            ← 池内裁决结论"
echo "  $LOGS/member_class_16.log      ← 加了 3 个新架构后的同一张表"
echo "  $LOGS/pick_new.log             ← 新成员裁决结论"
echo "  $OUT/candidates.txt + cand_c8_*.csv"
echo "  $LOGS/train_s01.log 的最后 30 行（swin_t 有没有训成）"
echo "  失败才贴报错最后 30 行"
sha256sum "$PROBS"/*.csv 2>/dev/null | tee "$OUT/SHA256SUMS.txt" || true
echo "===== b1124b DONE $(date '+%F %T') ====="
