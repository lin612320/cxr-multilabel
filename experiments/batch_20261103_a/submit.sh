#!/bin/bash
# submit.sh — 批次（batch_20261103_a）：老师方向 2 + 增强/EMA + 合规集成重建
#
#   cd <仓库根>
#   bash experiments/batch_20261103_a/submit.sh
#
# 一个命令提交两个作业（Slurm 每用户 1 卡，会自动串行）：
#   作业 1（训练数组，7 个 run，约 182 分钟）
#       e01 e02 e03   增强 × EMA 的配对 A/B（基线 / hflip / hflip+EMA）
#       g01 g02 g03 g04  老师方向 2：同一次会诊多视角的四个机制
#   作业 2（纯推理，17 个干净成员，约 20 分钟）
#       合规集成重建：把干净成员的 test study 级概率缓存下来，供离线搜组合
#
# 合计约 3.4 小时，分两个作业各自都在 4h MaxWall 之内。
#
# ============================================================================
# 基线（判据零点）：e01（ConvNeXt-Tiny @320 e10 seed42 fold-0，全关）
# 所有 run 都是 fold-0 判据，**只看差，不看绝对值**。
# ============================================================================
set -euo pipefail

# ---- 出事必须出声 ----
# 2026-10-23 事故：摘要循环里 `grep -E '^hflip:'` 在基线 config 上无匹配返回 1，
# pipefail + set -e 让脚本在打印「将执行的 7 个 run：」之后**静默退出**（RC=1），
# 预检全绿、看起来像提交了，实际一个作业都没交。
# 这类"静默退出"比报错危险得多，所以加 ERR trap：以后任何一行异常退出都会
# 打印行号和明确结论，不会再让人误以为提交成功。
trap 'rc=$?; echo "" >&2; echo "[FAIL] submit.sh 在第 $LINENO 行异常退出（RC=${rc}）—— **一个作业都没有提交**" >&2; echo "       把上面这段完整贴回给林子航，不要手工 sbatch 绕过。" >&2' ERR

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

export BATCH_DIR="$HERE"
export BATCH_ID

mkdir -p "$HERE/logs" "$REPO/results/$BATCH_ID"

echo "======================================================================"
echo " 提交 $BATCH_ID"
echo ""
echo " 作业1 训练（7 个 run，约 182 分钟）"
echo "  ── 增强 × EMA ──────────────────────────────────────"
echo "   e01 基线              全关（判据零点）"
echo "   e02 hflip 0.5         只加水平翻转"
echo "   e03 hflip + EMA       组合"
echo "  ── 老师方向 2：同一次会诊多视角 ────────────────────"
echo "   g01 grouped + study_equal    每个 study 一票"
echo "   g02 grouped only             控制组（只改 batch 组织）"
echo "   g03 grouped + 一致性损失      同 study 各图预测互拉"
echo "   g04 view_dim=5               AP/PA/LATERAL/LL 进分类头"
echo ""
echo " 作业2 合规集成（纯推理，17 个干净成员，约 20 分钟）"
echo "   把干净成员的 test study 级概率缓存成 npz"
echo ""
echo " 合计约 3.4 小时"
echo "======================================================================"

FAIL=0

echo ""
echo "【0】自身静态检查：禁止「命令替换里裸用 grep」"
# 2026-10-23 的静默退出就是因为 `HF=$(grep -E '^hflip:' ...)`。
# 这条检查让**同一类 bug 不可能再溜过去**：任何 `$(grep ...)` 只要没跟
# `|| true`，就必须当场失败。改脚本的人（包括我自己）都过不去。
BAD_GREP=$(awk '
  /^[[:space:]]*#/ { next }
  /\$\(grep/ && !/\|\| true/ { printf "第 %d 行: %s\n", NR, $0 }
' "$HERE/submit.sh" 2>/dev/null || true)
if [ -n "${BAD_GREP:-}" ]; then
  echo "  [FAIL] 下面这些行在命令替换里裸用 grep，pipefail 下一无匹配就会静默退出：" >&2
  echo "$BAD_GREP" | sed 's/^/    /' >&2
  FAIL=1
else
  echo "  ✅ 没有「命令替换裸用 grep」"
fi
# `grep -c` 在 0 匹配时会打印 "0" 但退出码是 1；写成 `|| echo 0` 会得到 "0\n0"，
# 后面做整数比较直接炸。必须用 `|| true`。
# 注意：判定条件必须同时要求 `$(` —— 否则会命中下面那两行 echo 的说明文字
# （它们同时含 "grep -c" 和 "|| echo"），变成自己抓自己。
BAD_CNT=$(awk '
  /^[[:space:]]*#/ { next }
  /\$\(/ && /grep -c/ && /\|\| echo/ { printf "第 %d 行: %s\n", NR, $0 }
' "$HERE/submit.sh" 2>/dev/null || true)
if [ -n "${BAD_CNT:-}" ]; then
  echo "  [FAIL] grep -c 后面用了 || echo（会输出两行，整数比较会炸）：" >&2
  echo "$BAD_CNT" | sed 's/^/    /' >&2
  FAIL=1
else
  echo "  ✅ grep -c 没有配 || echo"
fi

echo ""
echo "【1】代码前置检查"
for pat_file in \
  "class EMA|src/train.py" \
  "AUG_KEYS|src/train.py" \
  "class GroupedStudyBatchSampler|src/train.py" \
  "class ViewFusedModel|src/train.py" \
  "study_equal|src/train.py" \
  "view_consistency|src/train.py" \
  "sha256_file|src/train.py" \
  "provenance|src/train.py" \
  "load_view_map|src/dataset.py" \
  "VIEW_NAMES|src/dataset.py" \
  "collect_member_probs|scripts/collect_member_probs.py"
do
  pat="${pat_file%%|*}"; f="${pat_file##*|}"
  if grep -q "$pat" "$REPO/$f" 2>/dev/null; then
    echo "  ✅ $f 含 '$pat'"
  else
    echo "  [FAIL] $f 不含 '$pat'" >&2; FAIL=1
  fi
done

echo ""
echo "【2】合规硬闸必须真的会拦（不是看代码，是让它炸一次）"
cd "$REPO"
"${CXR_PYTHON:-python3}" - <<'PY' || FAIL=1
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
DATA = os.environ["CXR_DATA"]
CACHE = os.environ["CXR_CACHE_320"]
SPLIT = os.environ["CXR_SPLIT"]

CASES = [
    ("医学权重 BioViL", "init_from: weights/biovil/biovil_t_resnet50.pth", True),
    ("医学权重 XRV",    "init_from: weights/xrv_densenet121_all.pth",      True),
    ("医学权重 MoCo",   "init_from: weights/mocoxr_resnet50_r5w.pth",      True),
    ("test_matched",    "resample: test_matched",                          True),
    ("干净配置对照",     "note: clean",                                     False),
]

ok = True
for tag, extra, should_block in CASES:
    d = Path(tempfile.mkdtemp())
    cfg = BASE.format(D=DATA, C=CACHE) + extra + "\n"
    p = d / "c.yaml"; p.write_text(cfg, encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "src.train", "--config", str(p),
                        "--out", str(d / "o"), "--run-id", "gate",
                        "--data-split", SPLIT],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    blocked = ("[合规]" in out) and r.returncode != 0
    completed = "完成，用时" in out
    good = (blocked and not completed) if should_block else (completed and not blocked)
    print(f"  {'✅' if good else '❌'} {tag:<16} 被拦={blocked} 跑完={completed}")
    ok &= good
if not ok:
    raise SystemExit("[FAIL] 合规硬闸没按预期工作")
print("  ✅ 该拦的全拦住，干净配置没被误拦")
PY

echo ""
echo "【3】干净成员清单与代码里的一致性"
# 注意：`grep -c` 在 0 匹配时会打印 "0" 但退出码是 1。
# 若写成 `|| echo 0`，命令替换会收到 "0\n0" 两行，后面 `[ "$x" -ne ... ]` 直接报
# integer expression expected，配合 set -e 又是静默退出。所以只能用 `|| true`，
# 并且再兜一次空值。
CNT_DOC=$(sed -n '/^# MEMBERS-BEGIN$/,/^# MEMBERS-END$/p' "$HERE/clean_members.md" \
          | grep -cE '^[a-z][0-9][0-9]_.*_full$' || true)
CNT_JOB=$(sed -n '/^MEMBERS=(/,/^)$/p' "$HERE/job_infer.sh" \
          | grep -cE '^  [a-z][0-9][0-9]_.*_full$' || true)
CNT_DOC=${CNT_DOC:-0}
CNT_JOB=${CNT_JOB:-0}
echo "  clean_members.md 里 $CNT_DOC 条 / job_infer.sh 数组里 $CNT_JOB 条"
if [ "$CNT_DOC" -ne "$CNT_JOB" ]; then
  echo "  [FAIL] 两处的成员数不一致 —— 会有成员被漏掉或重复" >&2; FAIL=1
elif [ "$CNT_DOC" -lt 10 ]; then
  echo "  [FAIL] 成员数只有 $CNT_DOC，明显不对（应为 17）" >&2; FAIL=1
else
  echo "  ✅ 两处一致"
fi
# 逐个确认 job_infer.sh 里的成员都在 clean_members.md 的清单里（防手滑加错）
while read -r rid; do
  [ -z "$rid" ] && continue
  grep -qx "$rid" "$HERE/clean_members.md" \
    || { echo "  [FAIL] job_infer.sh 里的 $rid 不在干净清单里" >&2; FAIL=1; }
done < <(sed -n '/^MEMBERS=(/,/^)$/p' "$HERE/job_infer.sh" \
         | grep -oE '^  [a-z][0-9][0-9]_.*_full$' | tr -d ' ')
echo "  ✅ 数组里每个成员都能在干净清单里找到"
# 再确认数组里没有混进脏成员
if grep -qE 'biovil|xrv|mocoxr|_rs_full|distill5|distill6' "$HERE/job_infer.sh"; then
  echo "  [FAIL] job_infer.sh 里混进了脏成员（医学权重 / test_matched / 其蒸馏学生）" >&2
  grep -nE 'biovil|xrv|mocoxr|_rs_full|distill5|distill6' "$HERE/job_infer.sh" | sed 's/^/    /' >&2
  FAIL=1
else
  echo "  ✅ 数组里没有医学权重 / test_matched / 其蒸馏学生"
fi

echo ""
echo "【4】config 插值自检"
BADCFG=$(grep -l '\${{' "$HERE"/configs/*.yaml 2>/dev/null || true)
if [ -n "$BADCFG" ]; then
  echo "  [FAIL] 有双层花括号 \${{...}}：" >&2
  echo "$BADCFG" | sed 's/^/    /' >&2
  FAIL=1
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
done
echo "  ✅ 全部 config 的 data_dir / cache_dir 合法"

echo ""
echo "【5】config 组合自检（必填键 + 互锁）"
for f in "$HERE"/configs/*.yaml; do
  for k in model pretrained size epochs seed fold agg valid_official; do
    grep -qE "^$k:" "$f" || { echo "  [FAIL] $(basename "$f"): 缺 $k" >&2; FAIL=1; }
  done
  SE=$(grep -E '^study_equal:' "$f" | head -1 | awk '{print $2}' || true)
  VC=$(grep -E '^view_consistency:' "$f" | head -1 | awk '{print $2}' || true)
  GB=$(grep -E '^grouped_batch:' "$f" | head -1 | awk '{print $2}' || true)
  if { [ "$SE" = "true" ] || [ -n "$VC" ]; } && [ "$GB" != "true" ]; then
    echo "  [FAIL] $(basename "$f"): study_equal/view_consistency 必须配 grouped_batch: true" >&2
    FAIL=1
  fi
  # 本批一律不允许出现医学权重或 test_matched
  if grep -qE 'biovil|xrv|mocoxr|test_matched' "$f"; then
    echo "  [FAIL] $(basename "$f"): 含禁用的权重或 resample" >&2; FAIL=1
  fi
done
echo "  ✅ 7 个 config 必填键齐全、互锁正确、无禁用项"

echo ""
echo "【6】数据与缓存"
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
CACHE_ROOT="$(dirname "$CXR_CACHE_320")"
[ -d "$CACHE_ROOT/v1_384" ] || { echo "[FAIL] 384 缓存不存在（h01/h02/h03 需要）" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }
echo "  ✅ 320 / 384 缓存与切分都在"

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

N=$(ls "$HERE"/configs/*.yaml | wc -l)
if [ "$N" -ne 7 ]; then
  echo "[FAIL] 配置数应为 7，实际 $N —— 目录被污染" >&2; exit 2
fi

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"
echo "将执行的 7 个 run："
# ---------------------------------------------------------------------------
# 这里**只用 awk**，一个 grep 都不留。
# 原因就是 2026-10-23 那次静默退出：可选键（hflip / ema_decay / grouped_batch /
# study_equal / view_consistency / view_dim）在多数 config 里本来就不写，
# 用 `grep` 取值在 pipefail 下会返回 1，把整个 submit.sh 打断在"打印清单"这一步。
# awk 在没有任何行匹配时**退出码仍然是 0**，结构上就不可能再出这个问题。
# ---------------------------------------------------------------------------
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  echo "  [$i] $(basename "$f" .yaml)"
  awk -F': *' '
    /^(model|size|epochs|hflip|ema_decay|grouped_batch|study_equal|view_consistency|view_dim):/ {
      v[$1] = $2
    }
    END {
      printf "       %s@%s e%s  hflip=%s ema=%s grouped=%s study_equal=%s vcons=%s view_dim=%s\n",
        v["model"], v["size"], v["epochs"],
        (v["hflip"]            == "" ? "0"     : v["hflip"]),
        (v["ema_decay"]        == "" ? "0"     : v["ema_decay"]),
        (v["grouped_batch"]    == "" ? "false" : v["grouped_batch"]),
        (v["study_equal"]      == "" ? "false" : v["study_equal"]),
        (v["view_consistency"] == "" ? "0"     : v["view_consistency"]),
        (v["view_dim"]         == "" ? "0"     : v["view_dim"])
    }' "$f"
  i=$((i + 1))
done
# 打印完必须真的打出 7 行，否则说明循环被跳过 —— 立刻停
[ "$i" -eq "$N" ] || { echo "[FAIL] 配置清单只打印了 $i / $N 行，循环异常" >&2; exit 2; }

echo ""
echo "提交 作业1（训练数组，7 个 run）…"
# 捕获 job id：sbatch 失败或返回空，必须当场停，不能让人以为交上了
J1=$(sbatch \
  --job-name="cxrT1" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --array="0-$((N - 1))%1" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh")
echo "  $J1"
[ -n "${J1:-}" ] || { echo "[FAIL] 作业1 未提交（sbatch 没返回 job id）" >&2; exit 2; }

echo "提交 作业2（合规集成推理，17 个干净成员）…"
J2=$(sbatch \
  --job-name="cxrT2" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=1:30:00 \
  --output="$HERE/logs/%x_%A.log" \
  --export=ALL \
  "$HERE/job_infer.sh")
echo "  $J2"
[ -n "${J2:-}" ] || { echo "[FAIL] 作业2 未提交（sbatch 没返回 job id）" >&2; exit 2; }

echo ""
echo "=============================================================="
echo " 两个作业都已提交："
echo "   作业1 $J1   （cxrT1，7 个 run，约 182 分钟）"
echo "   作业2 $J2   （cxrT2，17 个成员，约 20 分钟）"
echo "=============================================================="

cat <<EOF

已提交两个作业（Slurm 每用户 1 卡，会自动串行，合计约 3.4 小时）。
监控：squeue -u \$USER

============ 作业1 启动后 5 分钟确认 ============
LOGDIR=$HERE/logs
grep -h "训练增广"        \$LOGDIR/cxrT1*.log     # e01 无；e02/e03 有 hflip
grep -h "EMA 已开启"      \$LOGDIR/cxrT1*.log     # 只有 e03
grep -h "grouped_batch"   \$LOGDIR/cxrT1*.log     # g01/g02/g03
grep -h "study_equal"     \$LOGDIR/cxrT1*.log     # 只有 g01
grep -h "view_consistency" \$LOGDIR/cxrT1*.log    # 只有 g03
grep -h "体位条件头"      \$LOGDIR/cxrT1*.log     # 只有 g04
grep -h "备查材料已落盘"   \$LOGDIR/cxrT1*.log     # 每轮结束都应有
grep -h "Traceback\|RuntimeError\|FileNotFoundError" \$LOGDIR/cxrT1*.log   # 必须无输出

============ 作业2 完成后确认 ============
grep -h "成功\|缺失\|失败" \$LOGDIR/cxrT2*.log
# 期望：成功 17 / 请求 17；缺失与失败都应为空
ls -lh results/$BATCH_ID/_infer/test_probs_clean.npz

============ 回传 ============
# 训练 run 的备查材料（每轮 checkpoint 也要带上，官方要求）
for r in results/$BATCH_ID/[eg]0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/packT/"\$n"
  cp "\$r"metrics.json "\$r"provenance.json "\$r"checkpoints.jsonl "\$r"val_pred.npz "\$r"train.log /tmp/packT/"\$n"/ 2>/dev/null
done
# 每轮 checkpoint（体积大，单独打包）
for r in results/$BATCH_ID/[eg]0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/packT_ckpt/"\$n"
  cp "\$r"epoch_*.pth /tmp/packT_ckpt/"\$n"/ 2>/dev/null
done
# 合规集成的推理结果
mkdir -p /tmp/packT/_infer && cp results/$BATCH_ID/_infer/* /tmp/packT/_infer/ 2>/dev/null
tar czf /tmp/batchT_results.tar.gz -C /tmp/packT .

============ 判据（fold-0，agg=mean，全部对 e01 配对比较）============
  e02 − e01 ≥ +0.005  ⇒ hflip 有用（最便宜的一条）
  e03 − max(e02, e01+EMA) > 0.002 ⇒ 增强与权重平均有正交互补
  g01 − g02 ≥ +0.005  ⇒ study 等权有用（训练/评测口径错位被修正）
  g03 − g02 ≥ +0.005  ⇒ 多视角一致性损失有用
  g04 − e01 ≥ +0.005  ⇒ 体位进头有用；重点看 AP 子组是否 ≥ +0.01
  g02 − e01           ⇒ 单纯改 batch 组织的副作用，明显为负要警惕

  ⚠️ 单条 |Δ|<0.005 不等于"无效"，只等于"这一条测不出来"。

============ 合规集成（作业2 出结果后我这边离线做）============
  在 17 个干净成员里搜 ≤500MB 的组合，用官方 valid（答疑 #29 允许选模型）。
  延迟按 T4 预算：A100 上先按 mean ≤25ms 自检（×3.5 ≈ 88ms）。
EOF
