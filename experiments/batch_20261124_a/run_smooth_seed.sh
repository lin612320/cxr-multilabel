#!/bin/bash
# batch_20261124_a —— ①给现方案两个 s42 成员补「全量 s7 双胞胎」 ②零成本 subject 平滑实测
#
# ============================ 这一轮为什么和前面都不是一个性质 ============================
#
# 【上一轮的致命错误，也是这一轮的起点】
# 1122a 训的 q01/q02/m01 三个「s7 版」在官方 valid 上分别比它们的底座低
# 0.0143 / 0.0101 / 0.0073，看起来把「seed 42→7」这条线判死了。
# 但把 config 摊开看，q02 的注释写着「与 k04 的变量：只有 seed」——**这是假的**：
#
#   k04_convnext_s_320_e25_s42_full : valid_official: true   agg: max   无 grouped/hflip  warmup 2
#   q02_convnextsmall_320_e25_s7    : valid_official: false  agg: mean  grouped+hflip     warmup 1
#
# 变量不是 1 个，是 5 个；其中 valid_official: false 意味着**只吃了 80% 的训练数据**。
# 所以 q02 掉 0.0101 里有多少是 seed、多少是少了 20% 数据，根本分不开。
#
# 换句话说：**「seed 42→7」这条在融合里 2/2 正向的规律（i04→i05 +0.12、w01→w02 +0.08），
# 到今天为止从来没有被公平地测过一次。** 全量口径的 s7 双胞胎一个都不存在。
#
# 而现方案 7 个成员里还有 3 个是 s42：g04 / k04 / m02。
# 其中 g04（densenet201, 0.7981）和 m02（convnext_t_ssl, 0.8020）都是 e10，
# T4 上一个约 70 分钟，两个能在一夜内跑完。k04 是 e25（约 2 小时），留到下一轮。
#
# 这一轮训的就是它们的**全量 s7 双胞胎**，config 从原成员 config 复制，用 sed 只改 seed 一行，
# 并且脚本里断言「去掉注释后 diff 只有 seed 一行」——这是「只换 seed」这个说法的唯一凭据。
#
#   r01 = densenet201   @320 e10 seed 7 full   ← g04 的全量 s7 版（g04 被逐类引用 6/10）
#   r02 = convnext_t_ssl@320 e10 seed 7 full   ← m02 的全量 s7 版（m02 被引用 4/10）
#
# 【第二条线：零成本 subject 平滑】
# 官方 valid 是 859 study / 228 subject = 3.77 个/subject；
# 线上 test 是 1,414 study / 136 subject = **10.40** 个/subject（中位 6，最大 62，91.9% 的
# subject 含多个 study）。实测同 subject 内概率标准差 0.1293、全局 0.2368 —— 组内方差只有
# 全局的 55%，说明同一患者的多 study 输出高度一致，存在可利用的冗余。
# 而组内配对只占全部配对的 0.67%（约 6,650 / 999,000），压低组内分辨力的代价极小。
#
# 这正好解释了那个反常现象：**valid 上所有「更聪明的后处理」都掉分**（rank −0.0024、
# 每类最优权重 −0.0034、几何平均 −0.0050、逐类最优子集 −0.0065）——因为它们都在
# valid 上拟合，而 valid 的 subject 结构只有 test 的 1/3 强度。subject 平滑不拟合任何
# 权重，只用 test 自带的分组结构，是唯一在 valid 上"测不出、但 test 上应该有"的轴。
#
# ops/subject_smooth.py 本机 25 项测试全绿，含双向灵敏度验证：组内标签相同时 Δ=+0.0845、
# 组内标签由噪声决定时 Δ=−0.1228。所以它在 valid 上给出的结论是可解释的。
#
# ============================ 判据（写死，不许事后改） ============================
#   A. 平滑：valid 上最优 α 的 Δ ≥ +5e-4 → 出 CSV 并推荐；否则只出 control（不推荐交）
#   B. 训练：r01/r02 的单模官方 valid 与各自底座比
#        ≥ +0.002  → seed 方向成立，force_swap 强制替换出 CSV
#        在 ±0.002 内 → 方向无感，不出替换 CSV（省一次提交）
#        ≤ −0.002  → seed 方向判死，这一条从此关闭
#   C. 无论 A/B 结果如何，本轮**一定**产出：
#        results/batch_20261124_a/submission_control.csv  （逐字节 == 77.72，管线完整性凭据）
#        以及至少一份被明确标注期望值的候选 CSV —— 这是 20261120_b 那轮的教训。
#
# 时间：r01 约 70 分钟 + r02 约 75 分钟 + 后处理/collect/fuse ≈ 40 分钟 ≈ 3 小时 10 分。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=3:50:00 \
#     --wrap="bash experiments/batch_20261124_a/run_smooth_seed.sh"
#   ⚠️ --mem 必须 16G：qos_stu_default 的内存上限就是 16G，写 32G 会被
#      QOSMaxMemoryPerUser 直接拒（这一行以前写的是 32G，是错的）。

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE_320=/home/scc/pb24010438/projects/cxr-cache/v1_320
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_a
LOGS=$OUT/logs
SCRATCH=$OUT/_scratch
CONFIGS=experiments/batch_20261124_a/configs
mkdir -p "$LOGS" "$SCRATCH" "$CONFIGS"

BASE_CSV="11.01作业/提交_20261101/submission.csv"
# 底座 = **线上 77.72** 那份（control_backup，逐类表同为 perclass_w02.json）。
# 线上 77.71 的上传件 altA.csv 是 CRLF（538,781 B，sha e13a0b3f…），77.72 那份同理是
# fb74c4f0…；仓库 .gitattributes 有 `* text=auto eol=lf`，Linux 检出后是 LF（524,640 B），
# **同一份数值、两串字节**，差 14,141 B 正好等于行数 × 1。
# 所以绝不能用上传件的 sha 去卡底座：那是结构上不可满足的条件。
# 2026-10-28 就是这么被卡住的（而且任务 7 同一根因，会在训练 3 小时后才炸）。
# 判据一律用「去掉 CR 之后再算的 sha」，也就是 UPLOADED_SHA_LF 那个值。
UPLOADED_SHA="fb74c4f086137cd40977078712a6e58c0aebb856f26b7ea4a8321c6ee88065c8"
UPLOADED_SHA_LF="c0925ae9c70e9025997a7b3703d95a46766d446ae18bd963d8e1b138d6f60ba3"
PERCLASS=ops/perclass_w02.json               # w02 版逐类表（与底座同版本）
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
BASE7="g04_densenet201_320_e10_s42_full
i05_efficientv2s_full_e6_grouped_hflip_s7
k01_convnext_t_320_e25_s7_full
k04_convnext_s_320_e25_s42_full
m02_convnext_t_ssl_320_e10_s42_full
t02_efficientnetv2s_full_e8_grouped_hflip_s7
w02_convnextbase_full_e10_grouped_hflip_s7"
PASS_AUC_DELTA=0.002      # 单模相对底座的判据（配对分辨力 0.005，这里放宽到 0.002 只判方向）

echo "===== b1124a SEED+FULL / SMOOTH $(date '+%F %T') ====="
echo "host=$(hostname) pwd=$PWD"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-<无>}"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：环境与前置 ====="
nvidia-smi -L 2>/dev/null | grep -q '^GPU' || { echo "[FAIL] 无 GPU，必须 sbatch"; exit 4; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo ""
echo "--- 缓存（按内容校验，不数文件个数）---"
"$CXR_PYTHON" ops/check_cache.py "$CXR_CACHE_320" --expect-size 320 2>&1 \
  | tee "$LOGS/check_cache.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[FAIL] 缓存校验没过"; exit 4; }

echo ""
echo "--- git ---"
git fetch origin || echo "[WARN] fetch rc=$?"
git checkout main || echo "[WARN] checkout rc=$?"
git pull --ff-only || echo "[WARN] pull rc=$?"
echo "HEAD=$(git rev-parse HEAD)"

echo ""
echo "--- split ---"
if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
SPLIT_MD5=$(md5sum "$SPLIT" | awk '{print $1}')
echo "split=$SPLIT md5=$SPLIT_MD5"
[ "$SPLIT_MD5" = "bb6f3d283154c2aee6cf898dd9db33cd" ] || { echo "[FAIL] split md5 不符"; exit 4; }

echo ""
echo "--- 本轮工具与素材 ---"
for f in ops/subject_smooth.py ops/gen_prob_csv.py ops/force_swap.py \
         "$PERCLASS" "$BASE_CSV" "$VALID_LABELS"; do
  [ -s "$f" ] && echo "[OK] $f" || { echo "[FAIL] 缺 $f"; exit 4; }
done
# 底座校验走**语义**，不走 sha：输出换行符随平台变（CRLF/LF），sha 跟着变，
# 用它当门卫等于给「任何一次 git checkout」设一个必然失败的条件。
# sha 只打印，另用「归一化后 == 上传件归一化后」证明数值就是线上那一份。
"$CXR_PYTHON" - "$BASE_CSV" "$UPLOADED_SHA" "$UPLOADED_SHA_LF" <<'PY' 2>&1 | tee "$LOGS/base_check.log"
import csv, hashlib, sys
from pathlib import Path
p = Path(sys.argv[1]); up, up_lf = sys.argv[2], sys.argv[3]
raw = p.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
sha_lf = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
eol = "CRLF" if b"\r\n" in raw[:8192] else "LF"
print(f"  文件 {len(raw):,} B  换行符 {eol}  CR={raw.count(bytes([13]))}")
print(f"  sha256          {sha}")
print(f"  归一化后 sha256 {sha_lf}")
if sha == up:
    print("  [OK] 本机底座就是线上 77.72 的上传件原样（CRLF 未被 git 动过）")
elif sha_lf == up_lf:
    print("  [OK] 本机底座是上传件的 LF 归一版（数值同一份，换行符被 git 归一）")
else:
    print("  [FAIL] 底座数值与线上 77.72 上传件不一致")
    raise SystemExit(4)
rows = list(csv.reader(p.open(encoding="utf-8-sig")))
assert rows[0] == ["Subject_id", "Study_id", "Predict_class", "Probability"], rows[0]
body, per, subj = rows[1:], {}, set()
for r in body:
    assert len(r) == 4, r
    sid, cls, prob = r[1], int(r[2]), float(r[3])
    assert 1 <= cls <= 10, r
    assert 0.0 <= prob <= 1.0, r
    per[sid] = per.get(sid, 0) + 1
    subj.add(r[0])
assert len(body) == 14140, len(body)
assert len(per) == 1414, len(per)
assert all(v == 10 for v in per.values()), "有 study 不是 10 类"
print(f"  [OK] {len(body):,} 行 / {len(per):,} study / {len(subj)} subject"
      f" / 每 study 10 类 / 概率 ∈[0,1]")
PY
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[FAIL] 底座语义校验没过"; exit 4; }
"$CXR_PYTHON" -c "
import json,sys
d=json.load(open('$PERCLASS',encoding='utf-8'))
pc=d['per_class_members']
assert len(pc)==10, pc.keys()
mem={m for v in pc.values() for m in v}
print('  逐类表 7 成员并集:',sorted(m.split('_')[0] for m in mem))
assert len(mem)==7, mem
" || { echo "[FAIL] 逐类表不完整"; exit 4; }

echo ""
echo "--- 找底座成员的 config（训练对照必须从原件复制）---"
G04_CFG=$(ls experiments/batch_20261021_b/configs/g04_densenet201_320_e10_s42_full.yaml 2>/dev/null | head -1)
M02_CFG=$(ls experiments/batch_20261025_b/configs/m02_convnext_t_ssl_320_e10_s42_full.yaml 2>/dev/null | head -1)
[ -s "$G04_CFG" ] && echo "[OK] g04 config = $G04_CFG" || { echo "[FAIL] 缺 g04 config"; exit 4; }
[ -s "$M02_CFG" ] && echo "[OK] m02 config = $M02_CFG" || { echo "[FAIL] 缺 m02 config"; exit 4; }

# ---- 生成 r01 / r02：只改 seed 一行，且断言「去注释后 diff 只有 seed」 ----
make_twin () {   # $1=源 config  $2=目标  $3=seed 值
  sed "s/^seed: .*\$/seed: $3/" "$1" > "$2" || return 1
  local d
  d=$(diff <(grep -v '^[[:space:]]*#' "$1") <(grep -v '^[[:space:]]*#' "$2") | grep -c '^[<>]')
  echo "    去注释后 diff 行数 = $d（必须为 2：一行旧 seed、一行新 seed）"
  [ "$d" -eq 2 ] || { echo "    [FAIL] diff 不是 2 行，说明不止 seed 变了"; return 1; }
  grep -qxF 'valid_official: true' "$2" || { echo "    [FAIL] 不是全量训练（valid_official 不是 true）"; return 1; }
  grep -qxF 'size: 320' "$2" || { echo "    [FAIL] size 不是 320"; return 1; }
  grep -qxF "seed: $3" "$2" || { echo "    [FAIL] seed 没改成 $3"; return 1; }
  return 0
}
echo "  生成 r01（g04 的全量 s7 版）"
make_twin "$G04_CFG" "$CONFIGS/r01_densenet201_320_e10_s7_full.yaml" 7 \
  || { echo "[FAIL] r01 config 生成失败"; exit 4; }
echo "  生成 r02（m02 的全量 s7 版）"
make_twin "$M02_CFG" "$CONFIGS/r02_convnextt_ssl_320_e10_s7_full.yaml" 7 \
  || { echo "[FAIL] r02 config 生成失败"; exit 4; }

# m02 带 SSL 初始化权重（init_from）。那个 .pth 若不在，r02 一开跑就炸；
# 但 r01 不依赖它，所以只把 r02 摘掉，不让整个作业陪葬。
for c in "$CONFIGS"/r0*.yaml; do
  [ -s "$c" ] || continue
  INIT=$(grep -E '^init_from:' "$c" | head -1 | sed 's/^init_from:[[:space:]]*//' | tr -d '"' | tr -d "'")
  [ -n "$INIT" ] || continue
  if [ -s "$INIT" ]; then
    echo "  [OK] $(basename "$c") init_from 存在：$INIT"
  else
    echo "  [FAIL] $(basename "$c") init_from 不存在：$INIT —— 摘掉这一份，r01 照跑"
    mv "$c" "$c.disabled"
  fi
done

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：口径核查 —— 证明 1122a 的 s7 版不是全量，所以 seed 方向没被公平测过 ====="
"$CXR_PYTHON" - "$REPO" <<'PY' 2>&1 | tee "$LOGS/caliber_check.log"
import json, shutil, sys
from pathlib import Path
repo = Path(sys.argv[1])
# 1) 从 config 直接比对变量个数
pairs = [
    ("k04_convnext_s_320_e25_s42_full",
     "experiments/batch_20261024_b/configs/k04_convnext_s_320_e25_s42_full.yaml",
     "q02_convnextsmall_320_e25_s7",
     "experiments/batch_20261122_a/configs/q02_convnextsmall_320_e25_s7.yaml"),
]
def kv(p):
    d = {}
    for ln in Path(p).read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or ":" not in ln:
            continue
        k, v = ln.split(":", 1)
        d[k.strip()] = v.strip()
    return d
for a_name, a_cfg, b_name, b_cfg in pairs:
    if not (repo / a_cfg).exists() or not (repo / b_cfg).exists():
        print(f"  [WARN] config 缺，跳过 {a_name} vs {b_name}")
        continue
    A, B = kv(repo / a_cfg), kv(repo / b_cfg)
    keys = sorted(set(A) | set(B))
    diff = [(k, A.get(k, "<无>"), B.get(k, "<无>")) for k in keys if A.get(k) != B.get(k)]
    print(f"  {a_name}  vs  {b_name}")
    print(f"    变量 {len(diff)} 个：")
    for k, x, y in diff:
        print(f"      {k:24s} {x:22s} → {y}")
    n_seed = sum(1 for k, _x, _y in diff if k == "seed")
    print(f"    → 只有 {n_seed}/{len(diff)} 是 seed。"
          f"{'配置里写的「只有 seed」不成立。' if len(diff) > 1 else ''}")

# 2) 用 metrics.json 里的 train_images 直接证伪「全量」
print()
print("  用 metrics.json 的 train_images 判断是否全量（全量 = 30344 图）：")
for d in sorted(repo.glob("results/*/*")):
    mp = d / "metrics.json"
    if not mp.is_file():
        continue
    tag = d.name
    if not any(tag.startswith(p) for p in ("g04", "k04", "m02", "q01", "q02", "m01")):
        continue
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        continue
    ti = m.get("train_images")
    full = "全量" if ti == 30344 else ("≈80%（fold0）" if ti else "未知")
    print(f"    {tag:<46} train_images={ti}  {full}  val={m.get('macro_auc')}")
PY

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：subject 平滑在官方 valid 上的 α 网格（零成本后处置的决策）====="
mkdir -p "$OUT/smooth"
# 先找 18 成员池（含 1122a 三个新成员），没有就退回 15 成员池
VALID_NPZ=""
for c in results/batch_20261122_a/_probs_all/valid_all.npz \
         results/batch_20261110_a/_probs15/valid_probs15.npz; do
  [ -s "$c" ] && { VALID_NPZ=$c; break; }
done
TEST_NPZ=""
for c in results/batch_20261122_a/_probs_all/test_all.npz \
         results/batch_20261110_a/_probs15/test_probs15.npz; do
  [ -s "$c" ] && { TEST_NPZ=$c; break; }
done
echo "valid 池 = ${VALID_NPZ:-<无>}"
echo "test  池 = ${TEST_NPZ:-<无>}"

SMOOTH_RECOMMEND=0
SMOOTH_ALPHA=1.00
if [ -n "$VALID_NPZ" ]; then
  # 现方案在 valid 上的概率表（7 成员逐类等权 = 77.71 的口径）
  "$CXR_PYTHON" ops/gen_prob_csv.py \
    --npz "$VALID_NPZ" --per-class-json "$PERCLASS" \
    --out "$OUT/smooth/valid_prob.csv" --subject-map "$VALID_LABELS" \
    2>&1 | tee "$LOGS/gen_valid_prob.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "[FAIL] valid 概率表没生成"; exit 4; }

  "$CXR_PYTHON" ops/subject_smooth.py \
    --base-csv "$OUT/smooth/valid_prob.csv" \
    --labels-csv "$VALID_LABELS" \
    --grid 1.0,0.95,0.9,0.85,0.8,0.7,0.6,0.5,0.3,0.0 \
    --out-dir "$OUT/smooth" --report-json "$OUT/smooth/report.json" \
    2>&1 | tee "$LOGS/smooth_grid.log"
  SRC=${PIPESTATUS[0]}
  echo "smooth grid rc=$SRC"
  if [ "$SRC" -eq 0 ]; then
    read -r SMOOTH_ALPHA SMOOTH_DELTA < <("$CXR_PYTHON" - "$OUT/smooth/report.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
g = [x for x in r["grid"] if x.get("auc")]
best = max(g, key=lambda x: x["auc"])
ref = [x for x in g if abs(x["alpha"] - 1.0) < 1e-9][0]["auc"]
print(f"{best['alpha']:.2f} {best['auc']-ref:+.6f}")
PY
)
    echo "  最优 alpha=$SMOOTH_ALPHA  Δ=$SMOOTH_DELTA"
    if "$CXR_PYTHON" -c "import sys;sys.exit(0 if float('$SMOOTH_DELTA') >= 5e-4 else 1)"; then
      SMOOTH_RECOMMEND=1
      echo "  [OK] Δ ≥ +5e-4，平滑值得出一份 CSV"
    else
      echo "  [×] Δ < +5e-4，平滑在 valid 上测不出增益 —— 不出推荐 CSV（省一次提交）"
    fi
  fi
else
  echo "  [WARN] 没有 valid 概率池，跳过平滑决策"
fi

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：训 r01 / r02（全量 s7 双胞胎，各约 70~80 分钟）====="
declare -A DIRS
TRAIN_OK=""
for r in r01 r02; do
  CFG=$(ls "$CONFIGS"/${r}_*.yaml 2>/dev/null | head -1)
  [ -s "$CFG" ] || { echo "[FAIL] 缺 $r config"; continue; }
  TAG=$(basename "$CFG" .yaml)
  DIRS[$r]=$OUT/$TAG
  echo "  --- $TAG 开始 $(date '+%F %T') ---"
  "$CXR_PYTHON" src/train.py \
    --config "$CFG" --out "${DIRS[$r]}" --run-id "$TAG" --data-split "$SPLIT" \
    > "$LOGS/train_$r.log" 2>&1
  RC=$?
  echo "  $TAG rc=$RC 结束 $(date '+%F %T')"
  [ "$RC" -eq 0 ] || { echo "  [FAIL] 训练失败"; tail -25 "$LOGS/train_$r.log"; continue; }
  if [ -s "${DIRS[$r]}/metrics.json" ] && [ -s "${DIRS[$r]}/best.pth" ]; then
    TRAIN_OK="$TRAIN_OK $TAG"
    "$CXR_PYTHON" -c "
import json
m=json.load(open('${DIRS[$r]}/metrics.json',encoding='utf-8'))
print('    train_images=%s（30344=全量）  macro_auc=%.6f  e%s  %s分钟'%(
    m.get('train_images'), m.get('macro_auc') or -1, m.get('epochs'), m.get('minutes')))
assert m.get('train_images')==30344, '不是全量训练，口径不对，这一份不能用'
" || { echo "  [FAIL] $TAG 不是全量口径，丢弃"; TRAIN_OK=$(echo "$TRAIN_OK" | sed "s/ $TAG//" ); continue; }
  else
    echo "  [FAIL] $TAG 没落盘"
  fi
done
echo "落盘且全量的：[${TRAIN_OK} ]"

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：单模对比（判据 |Δ| ≥ $PASS_AUC_DELTA 才算有方向）====="
if [ -n "$TRAIN_OK" ]; then
  "$CXR_PYTHON" - "$REPO" "$OUT" "$PASS_AUC_DELTA" <<'PY' 2>&1 | tee "$LOGS/single_auc.log"
import json, sys
from pathlib import Path
repo, out, thr = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
BASE_AUC = {                      # 118a 报告 / auc_same_caliber.txt 的官方 valid 同口径
    "g04_densenet201_320_e10_s42_full": 0.798120,
    "m02_convnext_t_ssl_320_e10_s42_full": 0.802006,
    "k04_convnext_s_320_e25_s42_full": 0.801637,
}
PAIR = {"r01": "g04_densenet201_320_e10_s42_full",
        "r02": "m02_convnext_t_ssl_320_e10_s42_full"}
rows = []
for d in sorted(out.glob("r0[12]_*")):
    mp = d / "metrics.json"
    if not mp.is_file():
        continue
    m = json.loads(mp.read_text(encoding="utf-8"))
    key = d.name.split("_")[0]
    base_name = PAIR.get(key)
    base = BASE_AUC.get(base_name)
    a = m.get("macro_auc")
    if a is None or base is None:
        print(f"  {d.name:<44} 数据缺（auc={a} base={base}）")
        continue
    delta = a - base
    verdict = ("✅ seed 方向成立" if delta >= thr
               else ("❌ seed 方向判死" if delta <= -thr else "～ 无感（±%g 内）" % thr))
    print(f"  {d.name:<44} {a:.6f}  vs {base_name.split('_')[0]} {base:.6f}  "
          f"Δ={delta:+.6f}  {verdict}")
    rows.append((d.name, delta))
print()
good = [n for n, dd in rows if dd >= thr]
print(f"  ★ 成立：{len(good)} 份 {good if good else ''}")
print(f"  结论写进 why.txt 的那一行由脚本自动生成，不要事后改判据。")
# ⚠️ 通过名单必须**落盘**给任务 6 读。
# 2026-11-02 21:34 那次的缺陷：这里只把 good 打在屏幕上，任务 6 用的是 $TRAIN_OK
# （所有训练成功的），于是「单模判死」的两份照样出了 cand_swap_*.csv，和
# 「仅当单模判据成立才出替换 CSV」的规格不符。判据只在屏幕上是拦不住下游的。
pass_file = out / "pass_auc.txt"
pass_file.write_text("\n".join(good) + ("\n" if good else ""), encoding="utf-8")
print(f"  → 通过名单 {pass_file}（{len(good)} 行；0 行就表示一份都不许出替换 CSV）")
PY
fi

# ================================================================ 任务 5
echo ""
echo "===== 任务 5：collect（只要全量训练落盘的）====="
if [ -n "$TRAIN_OK" ]; then
  mkdir -p "$OUT/_probs_new"
  for split in valid test; do
    "$CXR_PYTHON" scripts/collect_member_probs.py --run-ids $TRAIN_OK --split $split \
      --data-dir "$CXR_DATA" --cache-root "$HOME/projects/cxr-cache" \
      --batch-size 32 --workers 4 \
      --out "$OUT/_probs_new/${split}_new.npz" 2>&1 | tee "$LOGS/collect_$split.log"
    echo "collect_$split rc=${PIPESTATUS[0]}"
  done
else
  echo "  [WARN] 没有可 collect 的成员"
fi

# ================================================================ 任务 6
echo ""
echo "===== 任务 6：force_swap 强制替换（不经 picker，直接换成员）====="
# force_swap 是唯一能「把新成员真的塞进部署集」的手段：
# fuse_search 的 picker 只要判定新成员在 valid 上不占优就会 used_new=NO，
# 产出的 CSV 与底座逐字节相同，等于白跑。
#
# ⚠️ 2026-11-02 22:03 本轮结果把这个注释原来的说法**证伪了**：
#    原话是「线上两次真进步（1113a +0.12 / altA +0.08）都是强制换成员换出来的」，
#    于是推论「强制换成员是杠杆」。但本轮两个**全量 s7 双胞胎**（config 去注释后
#    diff = 2 行，只有 seed 不同）单模 Δ = −0.013116 / −0.008310，双双判死。
#    结论：那两次 +0.12 / +0.08 是**线上抽签**，不是换成员的功劳 ——
#    线上噪声地板本来就 ≥0.1，比任何真实增益都大。
#    所以「强制换成员」本身不是杠杆，只有当被换上的成员**单模判据成立**时才有意义，
#    这正是下面 pass_auc.txt 门控存在的理由。
SWAP_OK=""
SWAP_TAG=""
PASS_FILE=$OUT/pass_auc.txt
if [ -n "$TRAIN_OK" ] && [ -s "$OUT/_probs_new/test_new.npz" ] && [ -n "$TEST_NPZ" ]; then
  if [ -s "$PASS_FILE" ]; then
    echo "  通过单模判据的成员：$(tr '\n' ' ' < "$PASS_FILE")"
  else
    # 判据 B 写死：单模 Δ 没过门槛就不出替换 CSV。屏幕上有结论不算数，这里必须拦。
    echo "  [SKIP] 0 份通过单模判据（Δ ≥ +$PASS_AUC_DELTA）→ 按判据 B 不生成任何替换 CSV"
  fi
  for r in r01 r02; do
    TAG=$(echo "$TRAIN_OK" | tr ' ' '\n' | grep "^$r" | head -1)
    [ -n "$TAG" ] || continue
    # 名单为空或没命中 → grep 非零 → 跳过。判据只打在屏幕上是拦不住下游的。
    grep -qxF "$TAG" "$PASS_FILE" 2>/dev/null \
      || { echo "  [SKIP] $TAG 未过单模判据（Δ < +$PASS_AUC_DELTA），不生成替换 CSV"; continue; }
    case "$r" in
      r01) OLD=g04_densenet201_320_e10_s42_full ;;
      r02) OLD=m02_convnext_t_ssl_320_e10_s42_full ;;
      *) continue ;;
    esac
    NEW=$TAG
    echo "  --- $OLD  →  $NEW ---"
    "$CXR_PYTHON" ops/force_swap.py \
      --base-csv "$BASE_CSV" --per-class-json "$PERCLASS" \
      --npz "$TEST_NPZ" "$OUT/_probs_new/test_new.npz" \
      --replace "$OLD=$NEW" \
      --out "$OUT/cand_swap_${r}.csv" --budget-mb 500 \
      2>&1 | tee "$LOGS/swap_$r.log"
    RC=${PIPESTATUS[0]}
    echo "  force_swap[$r] rc=$RC"
    # rc=4 且提示「旧成员不在逐类表里」= 这个成员没被任何类引用，换不进去（正常，跳过）
    if [ "$RC" -eq 0 ]; then SWAP_OK="$SWAP_OK $r"; SWAP_TAG="$SWAP_TAG $r"; fi
  done
else
  echo "  [WARN] 条件不足，跳过强制替换"
fi

# ================================================================ 任务 7
echo ""
echo "===== 任务 7：出最终候选 CSV ====="
CANDS="$OUT/candidates.txt"
: > "$CANDS"

# (1) control：alpha=1 必须逐字节回到 77.72 —— 管线完整性凭据
if [ -s "$BASE_CSV" ]; then
  "$CXR_PYTHON" ops/subject_smooth.py --base-csv "$BASE_CSV" --alpha 1.0 \
    --out "$OUT/submission_control.csv" 2>&1 | tee "$LOGS/control.log"
  # 控制组的语义是「平滑管线能否逐字节复现线上 77.72」。工具现在跟随输入的
  # 换行符，所以直接与底座逐字节比即可；再加一条「归一化后 == 上传件归一化后」
  # 证明数值就是线上那一份，不受平台换行符影响（2026-10-28 两个门卫同一根因）。
  CTRL_RC=0
  "$CXR_PYTHON" - "$OUT/submission_control.csv" "$BASE_CSV" "$UPLOADED_SHA_LF" \
    > "$LOGS/control_check.log" 2>&1 <<'PY' || CTRL_RC=$?
import hashlib, sys
from pathlib import Path
ctrl = Path(sys.argv[1]).read_bytes()
base = Path(sys.argv[2]).read_bytes()
up_lf = sys.argv[3]
c_sha, b_sha = hashlib.sha256(ctrl).hexdigest(), hashlib.sha256(base).hexdigest()
c_lf = hashlib.sha256(ctrl.replace(b"\r\n", b"\n")).hexdigest()
print(f"  control {len(ctrl):,} B  sha={c_sha[:16]}")
print(f"  底座    {len(base):,} B  sha={b_sha[:16]}")
same_bytes, same_lf = (c_sha == b_sha), (c_lf == up_lf)
print(f"  {'[OK]' if same_bytes else '[FAIL]'} 逐字节 == 底座")
print(f"  {'[OK]' if same_lf else '[FAIL]'} 归一化 == 线上 77.72 上传件（数值同一份）")
raise SystemExit(0 if (same_bytes and same_lf) else 1)
PY
  cat "$LOGS/control_check.log"
  if [ "$CTRL_RC" -ne 0 ]; then
    echo "  [FAIL] control 不能复现线上 77.72 —— 平滑脚本有问题，停下"
    exit 4
  fi
  echo "  [OK] control 逐字节 == 底座，且数值 == 线上 77.72（管线完整）"
  echo "control	$OUT/submission_control.csv	expect=77.72	逐字节等同底座（凭据，不提交）" >> "$CANDS"
fi

# (2) 平滑候选（仅当 valid 上 Δ ≥ 5e-4 才推荐）
if [ "$SMOOTH_RECOMMEND" -eq 1 ]; then
  "$CXR_PYTHON" ops/subject_smooth.py --base-csv "$BASE_CSV" \
    --alpha "$SMOOTH_ALPHA" --out "$OUT/submission_smooth.csv" \
    2>&1 | tee "$LOGS/smooth_test.log"
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then
    echo "  [OK] 平滑候选 alpha=$SMOOTH_ALPHA"
    echo "smooth	$OUT/submission_smooth.csv	expect=${SMOOTH_DELTA}（valid 口径；同统计量在 test 的 subject 结构下应更强）	alpha=$SMOOTH_ALPHA" >> "$CANDS"
  fi
else
  echo "  [×] 平滑不出候选（valid 上测不出增益）"
fi

# (3) 强制替换候选（仅当单模判据成立）
for r in $SWAP_OK; do
  [ -s "$OUT/cand_swap_${r}.csv" ] || continue
  echo "swap_$r	$OUT/cand_swap_${r}.csv	expect=见 single_auc.log（单模Δ≥$PASS_AUC_DELTA 才推荐交）	强制替换：$(basename "$BASE_CSV") 里换掉一个 s42 成员" >> "$CANDS"
done

echo ""
echo "--- 候选清单 ---"
cat "$CANDS" || true

# ================================================================ 任务 8
echo ""
echo "===== 任务 8：汇总 ====="
{
  echo "# batch_20261124_a —— 全量 s7 双胞胎 + subject 平滑"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 口径核查（1122a 的 s7 版不是全量，so seed 方向从未被公平测过）"
  cat "$LOGS/caliber_check.log" 2>/dev/null || echo "(无)"
  echo ""
  echo "## subject 平滑 α 网格（官方 valid）"
  cat "$LOGS/smooth_grid.log" 2>/dev/null || echo "(无)"
  echo ""
  echo "## 单模对比"
  cat "$LOGS/single_auc.log" 2>/dev/null || echo "(无)"
  echo ""
  echo "## 候选"
  cat "$CANDS" 2>/dev/null || echo "(无)"
} > "$OUT/REPORT_batch20261124a.md"

echo ""
echo "===== CSV 校验 ====="
for f in "$OUT"/submission_control.csv "$OUT"/submission_smooth.csv "$OUT"/cand_swap_*.csv; do
  [ -s "$f" ] || continue
  "$CXR_PYTHON" - "$f" <<'PY'
import csv, hashlib, sys
from pathlib import Path
p = Path(sys.argv[1]); raw = p.read_bytes()
rows = list(csv.reader(p.open(encoding="utf-8")))
per, study = {}, []
for r in rows[1:]:
    sid = r[1]
    if sid not in per:
        study.append(sid); per[sid] = 0
    per[sid] += 1
assert rows[0] == ["Subject_id", "Study_id", "Predict_class", "Probability"], rows[0]
assert len(rows) == 14141, len(rows)
assert len(study) == 1414, len(study)
assert all(v == 10 for v in per.values())
vals = [float(r[3]) for r in rows[1:]]
assert all(0.0 <= x <= 1.0 for x in vals)
print(f"  {p.name:<28} {len(raw)} B  sha={hashlib.sha256(raw).hexdigest()[:16]}  "
      f"prob=[{min(vals):.4f},{max(vals):.4f}]  OK")
PY
done

echo ""
echo "--- 回传清单 ---"
echo "  $LOGS/caliber_check.log        ← 口径核查（这一轮的核心证据）"
echo "  $LOGS/smooth_grid.log $OUT/smooth/report.json   ← 平滑 α 网格"
echo "  $LOGS/gen_valid_prob.log"
echo "  $LOGS/train_r01.log $LOGS/train_r02.log"
echo "  $LOGS/single_auc.log"
echo "  $LOGS/collect_valid.log $LOGS/collect_test.log"
echo "  $LOGS/swap_r01.log $LOGS/swap_r02.log"
echo "  $OUT/REPORT_batch20261124a.md"
echo "  $OUT/candidates.txt"
echo "  $OUT/*.csv"
echo ""
sha256sum "$OUT"/*.csv 2>/dev/null | tee "$OUT/SHA256SUMS.txt" || true
echo "===== b1124a DONE $(date '+%F %T') ====="
