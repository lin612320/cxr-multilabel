#!/bin/bash
# submit.sh — 批次 batch_20261104_a：短轮 × grouped 复验 + 合规集成搜索（**一个作业**）
#
#   cd <仓库根>
#   bash experiments/batch_20261104_a/submit.sh
#
# 只提交 **1 个 sbatch**，--array="0-9%1" 串行：
#   任务 0..8  → 9 个训练 run
#   任务 9     → 合规集成搜索（自动排在最后，不用人盯）
#
# 预计：9 个 run 约 65 分钟 + 集成约 10 分钟 ≈ 75 分钟（A100）
set -euo pipefail

# ---- 出事必须出声 ----
# 2026-10-23 事故：摘要循环里 grep 取可选键，无匹配返回 1，pipefail + set -e
# 让脚本在打印清单后**静默退出**，预检全绿但一个作业都没交。
# 这里沿用修好的写法：摘要全用 awk，并保留 ERR trap。
trap 'rc=$?; echo "" >&2; echo "[FAIL] submit.sh 在第 $LINENO 行异常退出（RC=${rc}）—— **一个作业都没有提交**" >&2; echo "       把上面这段完整贴回给林子航，不要手工 sbatch 绕过。" >&2' ERR

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

export BATCH_DIR="$HERE"
export BATCH_ID

mkdir -p "$HERE/logs" "$REPO/results/$BATCH_ID"

FAIL=0

echo "======================================================================"
echo " 提交 $BATCH_ID · 短轮 × grouped 复验 + 合规集成搜索（一个作业）"
echo ""
echo "  任务 0..8  训练（fold-0，ConvNeXt-Tiny @320，ImageNet）"
echo "   h01 grouped e10 s7        grouped 复验（种子2）"
echo "   h02 grouped e10 s2024     grouped 复验（种子3）"
echo "   h03 e6 不grouped          短轮对照"
echo "   h04 grouped e6            grouped + 短轮"
echo "   h05 e6 hflip              短轮 + 翻转（对照）"
echo "   h06 grouped e6 hflip      最可能的出货配方"
echo "   h07 h06 + RRC + Cutout    强增强能不能补回含PA"
echo "   h08 grouped e6 一致性      一致性在短轮下有没有用"
echo "   h09 grouped e6 hflip s7   h06 的第二种子"
echo "  任务 9     合规集成搜索（16 个干净成员，≤500MB/fp16，出 submission）"
echo "======================================================================"

echo ""
echo "【0】自身静态检查：禁止「命令替换里裸用 grep」"
BAD_GREP=$(awk '
  /^[[:space:]]*#/ { next }
  /\$\(grep/ && !/\|\| true/ { printf "第 %d 行: %s\n", NR, $0 }
' "$HERE/submit.sh" 2>/dev/null || true)
if [ -n "${BAD_GREP:-}" ]; then
  echo "  [FAIL] 有命令替换裸用 grep，pipefail 下会静默退出：" >&2
  echo "$BAD_GREP" | sed 's/^/    /' >&2
  FAIL=1
else
  echo "  ✅ 没有「命令替换裸用 grep」"
fi

echo ""
echo "【1】代码前置检查"
for pat_file in \
  "grouped_batch|src/train.py" \
  "study_equal|src/train.py" \
  "view_consistency|src/train.py" \
  "class GroupedStudyBatchSampler|src/train.py" \
  "AUG_KEYS|src/train.py" \
  "sha256_file|src/train.py" \
  "provenance|src/train.py" \
  "rrc_min|src/dataset.py" \
  "cutout|src/dataset.py" \
  "search_ensemble_clean|scripts/search_ensemble_clean.py"
do
  pat="${pat_file%%|*}"; f="${pat_file##*|}"
  if grep -q "$pat" "$REPO/$f" 2>/dev/null; then
    echo "  ✅ $f 含 '$pat'"
  else
    echo "  [FAIL] $f 不含 '$pat'" >&2; FAIL=1
  fi
done

echo ""
echo "【2】合规硬闸必须真的会拦"
echo "      ⚠️ 这一步会**真跑 4 次迷你训练**（每次 import torch + 建模型，8 图 1 epoch）。"
echo "         串行约 4 分钟，现在改成 4 个并行、约 1~1.5 分钟。"
echo "         期间会有几十秒没有任何输出 —— 那是在 import torch，不是卡死，别中断。"
cd "$REPO"
"${CXR_PYTHON:-python3}" -u - <<'PY' || FAIL=1
import os, subprocess, sys, tempfile
from pathlib import Path

BASE = """data_dir: {D}
cache_dir: {C}
model: densenet121
pretrained: false
size: 320
epochs: 1
batch_size: 16
lr: 1.0e-4
loss: bce
pos_weight: auto
warmup_epochs: 0
amp: false
seed: 42
fold: 0
agg: mean
workers: 0
max_train_images: 8
max_val_images: 8
save_all_epochs: false
"""
DATA = os.environ["CXR_DATA"]; CACHE = os.environ["CXR_CACHE_320"]; SPLIT = os.environ["CXR_SPLIT"]
CASES = [("医学权重 BioViL", "init_from: weights/biovil/biovil_t_resnet50.pth", True),
         ("医学权重 XRV", "init_from: weights/xrv_densenet121_all.pth", True),
         ("test_matched", "resample: test_matched", True),
         ("干净配置对照", "note: clean", False)]


def run_case(case):
    tag, extra, should_block = case
    d = Path(tempfile.mkdtemp()); p = d / "c.yaml"
    p.write_text(BASE.format(D=DATA, C=CACHE) + extra + "\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "src.train", "--config", str(p),
                        "--out", str(d / "o"), "--run-id", "gate",
                        "--data-split", SPLIT],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    blocked = ("[合规]" in out) and r.returncode != 0
    completed = "完成，用时" in out
    good = (blocked and not completed) if should_block else (completed and not blocked)
    return tag, blocked, completed, good


# 四个用例互相独立（各自一份临时 config、各自一个进程），并行跑。
# 串行 4 分钟太容易让人以为卡住了 —— 上一次就有人在这段时间里按了 Ctrl-C。
from concurrent.futures import ThreadPoolExecutor

ok = True
with ThreadPoolExecutor(max_workers=len(CASES)) as ex:
    for tag, blocked, completed, good in ex.map(run_case, CASES):
        print(f"  {'✅' if good else '❌'} {tag:<16} 被拦={blocked} 跑完={completed}",
              flush=True)
        ok &= good
if not ok:
    raise SystemExit("[FAIL] 合规硬闸没按预期工作")
print("  ✅ 该拦的全拦住，干净配置没被误拦", flush=True)
PY

echo ""
echo "【3】config 合法性（无禁用项、无双层花括号、路径变量已定义）"
BADCFG=$(grep -l '\${{' "$HERE"/configs/*.yaml 2>/dev/null || true)
if [ -n "$BADCFG" ]; then
  echo "  [FAIL] 有双层花括号：" >&2; echo "$BADCFG" | sed 's/^/    /' >&2; FAIL=1
else
  echo "  ✅ 没有双层花括号"
fi
for f in "$HERE"/configs/*.yaml; do
  for key in data_dir cache_dir; do
    val=$(grep -E "^$key:" "$f" | head -1 | awk '{print $2}' || true)
    case "$val" in
      '${'*'}')
        name=$(echo "$val" | sed 's/^\${//; s/}$//')
        eval "expanded=\${$name:-}"
        [ -n "$expanded" ] || { echo "  [FAIL] $(basename "$f"): $name 未定义" >&2; FAIL=1; }
        ;;
      '') echo "  [FAIL] $(basename "$f"): 缺 $key" >&2; FAIL=1 ;;
      *)  echo "  [FAIL] $(basename "$f"): $key 不是 \${VAR} 形式" >&2; FAIL=1 ;;
    esac
  done
  # 必填键
  for k in model pretrained size epochs seed fold agg valid_official; do
    grep -qE "^$k:" "$f" || { echo "  [FAIL] $(basename "$f"): 缺 $k" >&2; FAIL=1; }
  done
  # 禁用项：只在**非注释行**上匹配。
  # 2026-10-24 的教训：注释里为了解释"排除了什么"必然会写到那些词，
  # 扫全文件就等于让检查去拦自己的说明书。
  if awk '/^[[:space:]]*#/{next} /biovil|xrv|mocoxr|test_matched/{print; found=1} END{exit !found}' "$f"; then
    echo "  [FAIL] $(basename "$f"): 含禁用的权重或 resample（非注释行）" >&2; FAIL=1
  fi
  SE=$(grep -E '^study_equal:' "$f" | head -1 | awk '{print $2}' || true)
  VC=$(grep -E '^view_consistency:' "$f" | head -1 | awk '{print $2}' || true)
  GB=$(grep -E '^grouped_batch:' "$f" | head -1 | awk '{print $2}' || true)
  if { [ "$SE" = "true" ] || [ -n "$VC" ]; } && [ "$GB" != "true" ]; then
    echo "  [FAIL] $(basename "$f"): study_equal/view_consistency 必须配 grouped_batch: true" >&2
    FAIL=1
  fi
done
echo "  ✅ configs 全部合法"

echo ""
echo "【4】集成候选清单"
# ---------------------------------------------------------------------------
# 2026-10-24 事故：这条检查原来扫**整个文件**，而 ensemble_members.txt 的文件头注释
# 里就写着 biovil / xrv / test_matched / g06_swinv2t（因为注释要解释"排除了什么"）。
# 于是它拦住了自己的说明书，和成员干不干净毫无关系，整批直接不放行。
#
# 根治三层：
#   ① 清单文件现在**只放 run_id，零注释**（说明搬到 ensemble_members.notes.md）
#   ② 下面一律「先剔注释和空行，再匹配」，以后谁往清单里加注释也不会误报
#   ③ 每条非注释行必须是合法 run_id 形状，否则也报错
# ---------------------------------------------------------------------------
MEM="$HERE/ensemble_members.txt"
if [ ! -f "$MEM" ]; then
  echo "  [FAIL] 缺 ensemble_members.txt" >&2; FAIL=1
else
  IDS_ONLY=$(awk '/^[[:space:]]*#/{next} /^[[:space:]]*$/{next} {print}' "$MEM")
  CNT_MEM=$(printf '%s\n' "$IDS_ONLY" | awk 'NF{n++} END{print n+0}')
  echo "  候选成员 $CNT_MEM 个（应为 16，已剔除 g06）"
  if [ "$CNT_MEM" -ne 16 ]; then
    echo "  [FAIL] 成员数应为 16，实际 $CNT_MEM" >&2; FAIL=1
  fi

  BAD_SHAPE=$(printf '%s\n' "$IDS_ONLY" | awk 'NF && $0 !~ /^[a-z][0-9][0-9]_[a-z0-9_]+$/ {print NR": "$0}')
  if [ -n "${BAD_SHAPE:-}" ]; then
    echo "  [FAIL] 清单里有不像 run_id 的行（是不是把注释/标题写进清单了？）：" >&2
    echo "$BAD_SHAPE" | sed 's/^/    /' >&2
    FAIL=1
  else
    echo "  ✅ 每一行都是合法 run_id（清单里没有注释或标题）"
  fi

  DIRTY=$(printf '%s\n' "$IDS_ONLY" | grep -nE 'biovil|xrv|mocoxr|_rs_full|distill5|distill6|g06_swinv2t' || true)
  if [ -n "${DIRTY:-}" ]; then
    echo "  [FAIL] 候选里混进了脏成员或被剔除的 g06：" >&2
    echo "$DIRTY" | sed 's/^/    /' >&2
    FAIL=1
  else
    echo "  ✅ 候选里没有医学权重 / test_matched / 蒸馏学生 / 已剔除的 g06"
  fi

  MISSING=""
  if [ -f "$REPO/experiments/batch_20261103_a/clean_members.md" ]; then
    while read -r rid; do
      [ -z "$rid" ] && continue
      grep -qx "$rid" "$REPO/experiments/batch_20261103_a/clean_members.md" \
        || MISSING="$MISSING $rid"
    done <<< "$IDS_ONLY"
    if [ -n "${MISSING:-}" ]; then
      echo "  [FAIL] 这些 ID 在干净审计清单里找不到（可能拼错）：$MISSING" >&2
      FAIL=1
    else
      echo "  ✅ 每个 ID 都能在 batch_20261103_a/clean_members.md 里找到"
    fi
  fi
fi

echo ""
echo "【5】数据与缓存"
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
CACHE_ROOT="$(dirname "$CXR_CACHE_320")"
[ -d "$CACHE_ROOT/v1_384" ] || { echo "[FAIL] 384 缓存不存在（h01/h02/h03 三个成员需要）" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }
if [ -f "$REPO/results/batch_20261103_a/_infer/test_probs_clean.npz" ]; then
  echo "  ✅ 上一批的 test 概率在（集成任务会直接出 submission.csv）"
else
  echo "  [WARN] 没找到 batch_20261103_a/_infer/test_probs_clean.npz"
  echo "         集成任务仍会跑，但不会出 submission.csv"
fi
echo "  ✅ 320 / 384 缓存与切分都在"

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

N=$(ls "$HERE"/configs/*.yaml | wc -l)
if [ "$N" -ne 9 ]; then
  echo "[FAIL] 配置数应为 9，实际 $N —— 目录被污染" >&2; exit 2
fi

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"
echo "将执行的 $N 个训练 run（第 $N 个任务会跑集成搜索）："
# 只用 awk：无匹配时退出码仍是 0，不会像 grep 那样把脚本打断
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  echo "  [$i] $(basename "$f" .yaml)"
  awk -F': *' '
    /^(model|size|epochs|seed|grouped_batch|hflip|rrc_min|cutout|view_consistency):/ { v[$1]=$2 }
    END {
      printf "       %s@%s e%s seed%s  grouped=%s hflip=%s rrc=%s cutout=%s vcons=%s\n",
        v["model"], v["size"], v["epochs"], v["seed"],
        (v["grouped_batch"]    == "" ? "false" : v["grouped_batch"]),
        (v["hflip"]            == "" ? "0"     : v["hflip"]),
        (v["rrc_min"]          == "" ? "0"     : v["rrc_min"]),
        (v["cutout"]           == "" ? "0"     : v["cutout"]),
        (v["view_consistency"] == "" ? "0"     : v["view_consistency"])
    }' "$f"
  i=$((i + 1))
done
[ "$i" -eq "$N" ] || { echo "[FAIL] 配置清单只打印了 $i / $N 行，循环异常" >&2; exit 2; }

echo ""
echo "提交作业（数组 0-$N%1，共 $((N + 1)) 个任务：$N 个训练 + 1 个集成）…"
J=$(sbatch \
  --job-name="cxrH" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --array="0-$N%1" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh")
echo "  $J"
[ -n "${J:-}" ] || { echo "[FAIL] 未提交（sbatch 没返回 job id）" >&2; exit 2; }

echo ""
echo "=============================================================="
echo " 已提交：$J"
echo "   任务 0-$((N - 1))  9 个训练 run（串行，约 65 分钟）"
echo "   任务 $N       合规集成搜索（约 10 分钟，排在最后自动执行）"
echo "=============================================================="

cat <<EOF

监控：squeue -u \$USER

============ 起来后 5 分钟确认（训练任务）============
LOGDIR=$HERE/logs

grep -h "训练增广"        \$LOGDIR/cxrH*.log    # h05/h06/h07/h09 应有 hflip=0.5
grep -h "grouped_batch"   \$LOGDIR/cxrH*.log    # h01/h02/h04/h06/h07/h08/h09 应有
grep -h "view_consistency" \$LOGDIR/cxrH*.log   # 只有 h08
grep -h "Traceback\|RuntimeError\|FileNotFoundError" \$LOGDIR/cxrH*.log   # 必须无输出

============ 集成任务（最后一个）跑完确认 ============
ls -lh results/$BATCH_ID/_ensemble/
grep -h "Top 候选" -A 12 \$LOGDIR/cxrH*_$N.log

============ 回传 ============
for r in results/$BATCH_ID/h0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/packH/"\$n"
  cp "\$r"metrics.json "\$r"provenance.json "\$r"checkpoints.jsonl \\
     "\$r"val_pred.npz "\$r"train.log /tmp/packH/"\$n"/ 2>/dev/null
done
mkdir -p /tmp/packH/_ensemble && cp results/$BATCH_ID/_ensemble/* /tmp/packH/_ensemble/ 2>/dev/null
tar czf /tmp/batchH_results.tar.gz -C /tmp/packH .
# epoch_*.pth / best.pth 仍走网盘，禁止 git add

============ 判据（fold-0，双尺子）============
  参照 = batch_20261103_a 的 e01（全体 0.7993 / 无PA 0.7512 / 含PA 0.8516）

  必须先看：h01 / h02 相对 g02（seed42）的同向性
      三条同向  ⇒ grouped 真的有用，可以押
      方向不一致 ⇒ +0.008 是种子运气，整条线放弃

  h03 vs e01          短轮本身值多少
  h04 vs h03          grouped 在短轮下还有没有用
  h06 vs h05          含PA 能不能被 hflip 补回（双尺子：无PA ≥+0.005 且 含PA ≥−0.005）
  h07 vs h06          强增强在短轮下有没有额外贡献（≈0 就不用）
  h08 vs h04          一致性在短轮下有没有用（仍 ≈0 就彻底关掉）
  h09 vs h06          同配置换种子，看差稳不稳

  ⚠️ 单条 |Δ|<0.005 不等于"无效"，只等于"这一条测不出来"。
  ⚠️ 集成候选体积 ≤500MB 是按 **fp16** 算的；延迟必须实测，
     A100 上先按 mean ≤25ms 自检（×3.5 ≈ 88ms），再到 T4 复核。
EOF
