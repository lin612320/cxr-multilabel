#!/bin/bash
# submit.sh — 批次 batch_20261105_a：h06 配方全量重训 8 个异构成员 + 重搜合规集成（**一个作业**）
#
#   cd <仓库根>
#   bash experiments/batch_20261105_a/submit.sh
#
# 只提交 **1 个 sbatch**，--array="0-8%1" 串行：
#   任务 0..7 → 8 个全量训练 run（h06 配方：grouped + hflip + e6）
#   任务 8    → 重搜合规集成（14 个候选 = 8 新 + 6 旧）
#
# 预计：8 个 run 约 60 分钟 + 集成约 8 分钟 ≈ 70 分钟（A100）
set -euo pipefail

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
echo " 提交 $BATCH_ID · h06 配方全量重训 + 重搜合规集成（一个作业）"
echo ""
echo "  配方（来自 batch_20261104_a 的 h06/h09，fold-0 上首次「无PA和含PA都涨」）"
echo "     grouped_batch + hflip 0.5 + epochs 6，全量 18,513 study"
echo ""
echo "  任务 0..7  8 个异构成员（唯一变量 = 架构与种子）"
echo "   i01 convnext_tiny      s42    i05 efficientnet_v2_s s7"
echo "   i02 convnext_tiny      s7     i06 densenet121      s7"
echo "   i03 convnext_small     s42    i07 densenet201      s42"
echo "   i04 efficientnet_v2_s  s42    i08 resnet50         s7"
echo "  任务 8     重搜合规集成（14 候选 = 8 新 + 6 旧，≤500MB/fp16）"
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
echo "  ℹ️ 扫清单/配置的检查一律「先剔注释再匹配」——这是 2026-10-24 那次误报的修法。"

echo ""
echo "【1】代码前置检查"
for pat_file in \
  "grouped_batch|src/train.py" \
  "class GroupedStudyBatchSampler|src/train.py" \
  "AUG_KEYS|src/train.py" \
  "sha256_file|src/train.py" \
  "provenance|src/train.py" \
  "rrc_min|src/dataset.py" \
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
echo "      ⚠️ 这一步会**真跑 4 次迷你训练**（并行，约 1~1.5 分钟）。"
echo "         中间会有几十秒没有任何输出 —— 那是在 import torch，不是卡死，别中断。"
cd "$REPO"
"${CXR_PYTHON:-python3}" -u - <<'PY' || FAIL=1
import os, subprocess, sys, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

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
echo "【3】config 合法性（剔注释后检查禁用项 + 必填键 + 配方一致）"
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
  for k in model pretrained size epochs seed fold agg valid_official grouped_batch hflip; do
    grep -qE "^$k:" "$f" || { echo "  [FAIL] $(basename "$f"): 缺 $k" >&2; FAIL=1; }
  done
  # 禁用项：只匹配非注释行（2026-10-24 的教训）
  if awk '/^[[:space:]]*#/{next} /biovil|xrv|mocoxr|test_matched/{print; found=1} END{exit !found}' "$f"; then
    echo "  [FAIL] $(basename "$f"): 含禁用的权重或 resample（非注释行）" >&2; FAIL=1
  fi
  # 本批配方必须一致：e6 + grouped + hflip + valid_official:true
  E=$(awk -F': *' '/^epochs:/{print $2}' "$f")
  GB=$(awk -F': *' '/^grouped_batch:/{print $2}' "$f")
  HF=$(awk -F': *' '/^hflip:/{print $2}' "$f")
  VO=$(awk -F': *' '/^valid_official:/{print $2}' "$f")
  [ "$E" = "6" ] || { echo "  [FAIL] $(basename "$f"): epochs=$E，本批必须是 6" >&2; FAIL=1; }
  [ "$GB" = "true" ] || { echo "  [FAIL] $(basename "$f"): grouped_batch=$GB，本批必须是 true" >&2; FAIL=1; }
  [ "$HF" = "0.5" ] || { echo "  [FAIL] $(basename "$f"): hflip=$HF，本批必须是 0.5" >&2; FAIL=1; }
  [ "$VO" = "true" ] || { echo "  [FAIL] $(basename "$f"): valid_official=$VO，本批必须是 true" >&2; FAIL=1; }
done
echo "  ✅ 8 个 config 全部合法，且配方一致（e6 + grouped + hflip 0.5 + 全量）"

echo ""
echo "【4】集成候选清单"
MEM="$HERE/ensemble_members.txt"
if [ ! -f "$MEM" ]; then
  echo "  [FAIL] 缺 ensemble_members.txt" >&2; FAIL=1
else
  IDS_ONLY=$(awk '/^[[:space:]]*#/{next} /^[[:space:]]*$/{next} {print}' "$MEM")
  CNT_MEM=$(printf '%s\n' "$IDS_ONLY" | awk 'NF{n++} END{print n+0}')
  echo "  候选成员 $CNT_MEM 个（应为 14 = 8 新 + 6 旧）"
  [ "$CNT_MEM" -eq 14 ] || { echo "  [FAIL] 成员数应为 14，实际 $CNT_MEM" >&2; FAIL=1; }
  BAD_SHAPE=$(printf '%s\n' "$IDS_ONLY" | awk 'NF && $0 !~ /^[a-z][0-9][0-9]_[a-z0-9_]+$/ {print NR": "$0}')
  if [ -n "${BAD_SHAPE:-}" ]; then
    echo "  [FAIL] 清单里有不像 run_id 的行（是不是把注释/标题写进清单了？）：" >&2
    echo "$BAD_SHAPE" | sed 's/^/    /' >&2; FAIL=1
  else
    echo "  ✅ 每一行都是合法 run_id（清单里没有注释或标题）"
  fi
  DIRTY=$(printf '%s\n' "$IDS_ONLY" | grep -nE 'biovil|xrv|mocoxr|_rs_full|distill5|distill6|g06_swinv2t' || true)
  if [ -n "${DIRTY:-}" ]; then
    echo "  [FAIL] 候选里混进了脏成员或被剔除的 g06：" >&2
    echo "$DIRTY" | sed 's/^/    /' >&2; FAIL=1
  else
    echo "  ✅ 候选里没有医学权重 / test_matched / 蒸馏学生 / 已剔除的 g06"
  fi
  # 新成员必须都在 configs 里（防清单和 config 不一致）
  for f in $(ls "$HERE"/configs/*.yaml | sort); do
    rid=$(basename "$f" .yaml)
    printf '%s\n' "$IDS_ONLY" | grep -qx "$rid" \
      || { echo "  [FAIL] config 里的 $rid 不在集成候选清单里" >&2; FAIL=1; }
  done
  echo "  ✅ 8 个新 config 全部在集成候选清单里"
fi

echo ""
echo "【5】数据与缓存"
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
CACHE_ROOT="$(dirname "$CXR_CACHE_320")"
[ -d "$CACHE_ROOT/v1_384" ] || { echo "[FAIL] 384 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }
echo "  ✅ 320 / 384 缓存与切分都在"
if [ -f "$REPO/results/batch_20261103_a/_infer/test_probs_clean.npz" ]; then
  echo "  ✅ 旧成员的 test 概率在（但新成员没有，本批先只搜集成）"
fi

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

N=$(ls "$HERE"/configs/*.yaml | wc -l)
if [ "$N" -ne 8 ]; then
  echo "[FAIL] 配置数应为 8，实际 $N —— 目录被污染" >&2; exit 2
fi

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"
echo "将执行的 $N 个训练 run（第 $N 个任务会跑集成搜索）："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  echo "  [$i] $(basename "$f" .yaml)"
  awk -F': *' '
    /^(model|size|epochs|seed|grouped_batch|hflip|valid_official):/ { v[$1]=$2 }
    END {
      printf "       %s@%s e%s seed%s  grouped=%s hflip=%s 全量=%s\n",
        v["model"], v["size"], v["epochs"], v["seed"],
        (v["grouped_batch"] == "" ? "false" : v["grouped_batch"]),
        (v["hflip"]         == "" ? "0"     : v["hflip"]),
        (v["valid_official"]== "" ? "?"     : v["valid_official"])
    }' "$f"
  i=$((i + 1))
done
[ "$i" -eq "$N" ] || { echo "[FAIL] 配置清单只打印了 $i / $N 行，循环异常" >&2; exit 2; }

echo ""
echo "提交作业（数组 0-$N%1，共 $((N + 1)) 个任务：$N 个训练 + 1 个集成）…"
J=$(sbatch \
  --job-name="cxrI" \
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
echo "   任务 0-$((N - 1))  8 个全量训练 run（串行，约 60 分钟）"
echo "   任务 $N       重搜合规集成（约 8 分钟，排在最后自动执行）"
echo "=============================================================="

cat <<EOF

监控：squeue -u \$USER

============ 起来后 5 分钟内确认 ============
LOGDIR=$HERE/logs

grep -h "训练增广"      \$LOGDIR/cxrI*.log    # 8 个都应有 hflip=0.5
grep -h "grouped_batch" \$LOGDIR/cxrI*.log    # 8 个都应有
grep -h "官方 valid"    \$LOGDIR/cxrI*.log    # 全量模式，日志里应是官方 valid 口径
grep -h "备查材料已落盘" \$LOGDIR/cxrI*.log    # 每个 run 结束都应有
grep -h "Traceback\|RuntimeError\|FileNotFoundError" \$LOGDIR/cxrI*.log   # 必须无输出

============ 集成任务（任务 8）============
ls -lh results/$BATCH_ID/_ensemble/
grep -h "候选成员" \$LOGDIR/cxrI*_8.log        # 应为 14 个
grep -h "Top 候选" -A 12 \$LOGDIR/cxrI*_8.log

============ 回传 ============
for r in results/$BATCH_ID/i0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/packI/"\$n"
  cp "\$r"metrics.json "\$r"provenance.json "\$r"checkpoints.jsonl \\
     "\$r"val_pred.npz "\$r"train.log /tmp/packI/"\$n"/ 2>/dev/null
done
mkdir -p /tmp/packI/_ensemble && cp results/$BATCH_ID/_ensemble/* /tmp/packI/_ensemble/ 2>/dev/null
tar czf /tmp/batchI_results.tar.gz -C /tmp/packI .
# epoch_*.pth / best.pth 走网盘，禁止 git add

============ 判据 ============
  参照 1：batch_20261104_a/_ensemble 的合规集成（7 成员）全体 0.8146 / 无PA 0.7669 / 含PA 0.8779
  参照 2：旧成员单模最好 k04 = 0.8011（官方 valid 口径）

  单模：8 个 run 里有多少个 ≥ 0.8011？架构之间的排序和 fold-0 一致吗？
  集成：新成员的集成 ≥ 0.8146 才算真的往前走（同一把尺子：官方 valid 选模型）
        重点看 **无PA 子组**有没有超过 0.7669

  ⚠️ 本批是官方 valid 口径，**不能**跟 fold-0 的数字比（fold-0 训练集少 20%）。
  ⚠️ 体积按 fp16 算；延迟必须实测 —— A100 上先按 mean ≤25ms 自检（×3.5 ≈ 88ms T4），再到 T4 复核。
EOF
