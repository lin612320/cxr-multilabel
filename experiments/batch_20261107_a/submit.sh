#!/bin/bash
# submit.sh — 批次 batch_20261107_a：容量线 ×2 + 离线决策出 CSV（**一个作业**）
#
#   cd <仓库根>
#   bash experiments/batch_20261107_a/submit.sh
#
# 只提交 **1 个 sbatch**，--array="0-3%1" 串行：
#   任务 0..1 → 2 个容量训练（convnext_base / effv2_m）
#   任务 2    → 13 个成员的 valid + test 概率（各带 hflip TTA）
#   任务 3    → 复现验收点 → plain/TTA 对比 → 逐类选成员 → 出 submission.csv
#
# 预计：2 个训练约 35 分钟 + 收集约 25 分钟 + 决策不到 1 分钟 ≈ 60 分钟（A100）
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
echo " 提交 $BATCH_ID · 容量线 + 离线决策出 CSV（一个作业）"
echo ""
echo "  为什么是容量：13 个成员单模全挤在 0.795–0.804，集成 Top-20 全落在"
echo "  0.8160±0.0004。换组合到顶了，唯一没动过的轴是**容量**。"
echo "   v01 convnext_base   fp16≈177MB   （配合 4 个锚点合计 412MB，仍在上限内）"
echo "   v02 efficientnet_v2_m fp16≈108MB"
echo ""
echo "  任务 0..1  2 个容量训练（配方与 i01 逐位相同，只换 backbone）"
echo "  任务 2     13 个成员 valid+test 概率，各带 hflip-TTA"
echo "  任务 3     决策 + **出 submission.csv**（含 0.81514 复现验收点）"
echo "======================================================================"

echo ""
echo "【0】自身静态检查"
BAD_GREP=$(awk '
  /^[[:space:]]*#/ { next }
  /\$\(grep/ && !/\|\| true/ { printf "第 %d 行: 命令替换里裸用 grep\n", NR }
' "$HERE/submit.sh" 2>/dev/null || true)
if [ -n "${BAD_GREP:-}" ]; then
  echo "  [FAIL] $BAD_GREP" >&2
  echo "         pipefail 下 grep 返回 1 会让整条命令替换失败，脚本静默退出。" >&2
  FAIL=1
else
  echo "  ✅ 没有「命令替换裸用 grep」"
fi
# 2026-10-24 的教训：模式串以 - 开头时，grep 会把它当**选项**，
# 报 "unrecognized option" 并返回 2；stderr 被吞掉后就变成一条假的「不含」。
# 所以：所有 grep -qF "<模式>" 都必须写成 grep -qF -- "<模式>"。这条自检防止回退。
BAD_DASH=$(awk '
  /^[[:space:]]*#/ { next }
  /grep -q[Fx]e?[[:space:]]+"\$pat"/ && !/grep -q[Fx]e?[[:space:]]+--[[:space:]]+"\$pat"/ { printf "第 %d 行: %s\n", NR, $0 }
' "$HERE/submit.sh" 2>/dev/null || true)
if [ -n "${BAD_DASH:-}" ]; then
  echo "  [FAIL] 有 grep 没加 -- 保护（模式串可能是 --xxx）：" >&2
  echo "$BAD_DASH" | sed 's/^/    /' >&2; FAIL=1
else
  echo "  ✅ 所有 grep 都加了 -- 保护（模式串以 - 开头也不会被当成选项）"
fi

echo ""
echo "【1】代码前置检查"
for pat_file in \
  "--tta-out|scripts/collect_member_probs.py" \
  "sys.path.insert|scripts/pick_final_ensemble.py" \
  "def predict_study|scripts/collect_member_probs.py" \
  "def perclass_on_set|scripts/pick_final_ensemble.py" \
  "GATE_EXPECT|scripts/pick_final_ensemble.py" \
  "def best_single_subset|scripts/pick_final_ensemble.py" \
  "MIN_TTA_GAIN|scripts/pick_final_ensemble.py" \
  "grouped_batch|src/train.py" \
  "def supcon_loss|src/train.py" \
  "provenance|src/train.py" \
  "rrc_min|src/dataset.py"
do
  pat="${pat_file%%|*}"; f="${pat_file##*|}"
  # -q 静默、-F 字面、-- 终止选项解析 —— 三个都不能少
  if grep -qF -- "$pat" "$REPO/$f" 2>/tmp/cxr_grep_err.$$; then
    echo "  ✅ $f 含 '$pat'"
  else
    rc=$?
    if [ "$rc" -ge 2 ]; then
      # 这是「检查自己跑失败了」，绝不能报成「文件不含这个串」——
      # 2026-10-24 就是这样把 --tta-out 误判成缺失，整批零提交。
      echo "  [FAIL] 检查本身失败（grep rc=$rc），不是「不含」：" >&2
      sed 's/^/         /' /tmp/cxr_grep_err.$$ >&2 2>/dev/null || true
    else
      echo "  [FAIL] $f 不含 '$pat'" >&2
    fi
    FAIL=1
  fi
done
rm -f /tmp/cxr_grep_err.$$

echo ""
echo "【2】合规硬闸必须真的会拦（5 个用例，约 2 分钟，中间没输出是在 import torch）"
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
         ("supcon+mixup 互锁", "supcon_weight: 0.5\nmixup: 0.4", True),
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
    blocked = (("[合规]" in out) or ("不能同时用" in out)) and r.returncode != 0
    completed = "完成，用时" in out
    good = (blocked and not completed) if should_block else (completed and not blocked)
    return tag, blocked, completed, good


ok = True
with ThreadPoolExecutor(max_workers=len(CASES)) as ex:
    for tag, blocked, completed, good in ex.map(run_case, CASES):
        print(f"  {'✅' if good else '❌'} {tag:<16} 被拦={blocked} 跑完={completed}", flush=True)
        ok &= good
if not ok:
    raise SystemExit("[FAIL] 合规硬闸没按预期工作")
print("  ✅ 该拦的全拦住，干净配置没被误拦", flush=True)
PY

echo ""
echo "【2b】两个新脚本的冒烟（这批的交付点全靠它们）"
"${CXR_PYTHON:-python3}" -u - <<'PY' || FAIL=1
import os, subprocess, sys, tempfile
from pathlib import Path

PY = sys.executable
ok = True

# 1) 两个脚本能编译、能 --help（import 链没问题）
for s in ("scripts/collect_member_probs.py", "scripts/pick_final_ensemble.py"):
    r = subprocess.run([PY, s, "--help"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    good = r.returncode == 0 and "--out" in (r.stdout or "")
    print(f"  {'✅' if good else '❌'} {s} --help", flush=True)
    ok &= good

# 2) collect 的两个新参数必须在
r = subprocess.run([PY, "scripts/collect_member_probs.py", "--help"],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
for flag in ("--tta-out", "--limit-studies"):
    good = flag in (r.stdout or "")
    print(f"  {'✅' if good else '❌'} collect 认识 {flag}", flush=True)
    ok &= good

# 3) 决策脚本遇到「没有概率」必须 RC=2 并且明说，不能静默出个空 CSV
d = Path(tempfile.mkdtemp())
(d / "m.txt").write_text("a_1\nb_2\n", encoding="utf-8")
r = subprocess.run([PY, "scripts/pick_final_ensemble.py",
                    "--run-ids-file", str(d / "m.txt"),
                    "--valid-npz", str(d / "nope.npz"),
                    "--test-npz", str(d / "nope2.npz"),
                    "--data-dir", str(d), "--out-dir", str(d / "o")],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
msg = (r.stdout or "") + (r.stderr or "")
good = r.returncode == 2 and ("一个成员都没有" in msg)
print(f"  {'✅' if good else '❌'} 没有概率时 RC={r.returncode} 且明确报错（不是静默出空文件）",
      flush=True)
ok &= good

# 4) 从**陌生 cwd + 绝对路径 + 无 PYTHONPATH** 调 --help —— 这才是 run_decide.sh 的调用方式。
#    2026-10-24 任务 3 就是死在这：sys.path[0] 变成 <repo>/scripts，`from src...` 找不到。
#    这条闸门必须在提交前就炸，而不是等 35 分钟训练跑完才炸。
d2 = Path(tempfile.mkdtemp())
env2 = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
r = subprocess.run([PY, str(Path.cwd() / "scripts" / "pick_final_ensemble.py"), "--help"],
                   capture_output=True, text=True, encoding="utf-8",
                   errors="replace", cwd=str(d2), env=env2)
msg = (r.stdout or "") + (r.stderr or "")
good = r.returncode == 0 and "ModuleNotFoundError" not in msg
print(f"  {'✅' if good else '❌'} 陌生 cwd + 绝对路径调用 --help（src 能 import）", flush=True)
if not good:
    print("\n".join(msg.strip().splitlines()[-6:]), flush=True)
ok &= good

if not ok:
    raise SystemExit("[FAIL] 新脚本冒烟没通过")
print("  ✅ 两个脚本都能跑，护栏也在", flush=True)
PY

echo ""
echo "【3】config 合法性"
BADCFG=$(grep -l '\${{' "$HERE"/configs/*.yaml 2>/dev/null || true)
if [ -n "$BADCFG" ]; then
  echo "  [FAIL] 有双层花括号：" >&2; echo "$BADCFG" | sed 's/^/    /' >&2; FAIL=1
fi
for f in "$HERE"/configs/*.yaml; do
  base=$(basename "$f")
  for key in data_dir cache_dir; do
    val=$(awk -F': *' -v k="^$key:" '$0 ~ k {print $2; exit}' "$f")
    case "$val" in
      '${'*'}')
        name=$(echo "$val" | sed 's/^\${//; s/}$//')
        eval "expanded=\${$name:-}"
        [ -n "$expanded" ] || { echo "  [FAIL] $base: $name 未定义" >&2; FAIL=1; }
        ;;
      '') echo "  [FAIL] $base: 缺 $key" >&2; FAIL=1 ;;
      *)  echo "  [FAIL] $base: $key 不是 \${VAR} 形式" >&2; FAIL=1 ;;
    esac
  done
  for k in model pretrained size epochs seed fold agg valid_official grouped_batch hflip; do
    awk -v k="^$k:" '$0 ~ k {found=1} END{exit !found}' "$f" \
      || { echo "  [FAIL] $base: 缺 $k" >&2; FAIL=1; }
  done
  if awk '/^[[:space:]]*#/{next} /biovil|xrv|mocoxr|test_matched/{print; found=1} END{exit !found}' "$f"; then
    echo "  [FAIL] $base: 含禁用的权重或 resample（非注释行）" >&2; FAIL=1
  fi
  E=$(awk -F': *' '/^epochs:/{print $2; exit}' "$f")
  GB=$(awk -F': *' '/^grouped_batch:/{print $2; exit}' "$f")
  HF=$(awk -F': *' '/^hflip:/{print $2; exit}' "$f")
  VO=$(awk -F': *' '/^valid_official:/{print $2; exit}' "$f")
  MD=$(awk -F': *' '/^model:/{print $2; exit}' "$f")
  [ "$GB" = "true" ] || { echo "  [FAIL] $base: grouped_batch=$GB" >&2; FAIL=1; }
  [ "$HF" = "0.5" ]  || { echo "  [FAIL] $base: hflip=$HF" >&2; FAIL=1; }
  [ "$VO" = "true" ] || { echo "  [FAIL] $base: valid_official=$VO" >&2; FAIL=1; }
  [ "$E" = "6" ]     || { echo "  [FAIL] $base: epochs=$E，本批必须 6（与 i01/i05 对齐）" >&2; FAIL=1; }
  case "$MD" in
    convnext_base|efficientnet_v2_m) : ;;
    *) echo "  [FAIL] $base: model=$MD 不是本批的容量点" >&2; FAIL=1 ;;
  esac
  case "$base" in
    v0*) : ;;
    *) echo "  [FAIL] $base: run_id 必须以 v0 开头" >&2; FAIL=1 ;;
  esac
done
echo "  ✅ config 全部合法（v 组容量点 / e6 / grouped / hflip / 全量）"

echo ""
echo "【4】成员清单"
MEM="$HERE/ensemble_members.txt"
if [ ! -f "$MEM" ]; then
  echo "  [FAIL] 缺 ensemble_members.txt" >&2; FAIL=1
else
  IDS_ONLY=$(awk '/^[[:space:]]*#/{next} /^[[:space:]]*$/{next} {print $1}' "$MEM")
  CNT_MEM=$(printf '%s\n' "$IDS_ONLY" | awk 'NF{n++} END{print n+0}')
  echo "  候选成员 $CNT_MEM 个（应为 13 = 4 锚点 + 4 i 组 + s04 + t01 + t02 + 2 容量）"
  [ "$CNT_MEM" -eq 13 ] || { echo "  [FAIL] 成员数应为 13，实际 $CNT_MEM" >&2; FAIL=1; }
  BAD_SHAPE=$(printf '%s\n' "$IDS_ONLY" | awk 'NF && $0 !~ /^[a-z][0-9][0-9]_[a-z0-9_]+$/ {print NR": "$0}')
  if [ -n "${BAD_SHAPE:-}" ]; then
    echo "  [FAIL] 清单里有不像 run_id 的行：" >&2
    echo "$BAD_SHAPE" | sed 's/^/    /' >&2; FAIL=1
  else
    echo "  ✅ 每一行都是合法 run_id（没有注释或标题）"
  fi
  DIRTY=$(printf '%s\n' "$IDS_ONLY" | grep -nE 'biovil|xrv|mocoxr|_rs_full|distill5|distill6|g06_swinv2t' || true)
  if [ -n "${DIRTY:-}" ]; then
    echo "  [FAIL] 候选里混进了脏成员或被剔除的 g06：" >&2
    echo "$DIRTY" | sed 's/^/    /' >&2; FAIL=1
  else
    echo "  ✅ 没有医学权重 / test_matched / 蒸馏学生 / 已剔除的 g06"
  fi
  # 复现验收点要的 5 个成员必须在池子里，否则决策脚本第 3 步会直接失败
  for anchor in g04_densenet201_320_e10_s42_full k01_convnext_t_320_e25_s7_full \
                k04_convnext_s_320_e25_s42_full m02_convnext_t_ssl_320_e10_s42_full \
                i05_efficientnetv2s_full_e6_grouped_hflip_s7; do
    printf '%s\n' "$IDS_ONLY" | grep -qx "$anchor" \
      || { echo "  [FAIL] 池子里缺采样点成员 $anchor" >&2; FAIL=1; }
  done
  echo "  ✅ 0.81514 复现验收点的 5 个成员全在池子里"
  for f in $(ls "$HERE"/configs/*.yaml | sort); do
    rid=$(basename "$f" .yaml)
    printf '%s\n' "$IDS_ONLY" | grep -qx "$rid" \
      || { echo "  [FAIL] config 里的 $rid 不在清单里" >&2; FAIL=1; }
  done
  echo "  ✅ 2 个新 config 都在清单里"
fi

echo ""
echo "【5】数据与缓存"
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }
echo "  ✅ 320 缓存与切分都在（本批只用 320）"

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

N=$(ls "$HERE"/configs/*.yaml | wc -l)
if [ "$N" -ne 2 ]; then
  echo "[FAIL] 配置数应为 2，实际 $N —— 目录被污染" >&2; exit 2
fi

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"
echo "将执行的 $N 个训练 run："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  echo "  [$i] $(basename "$f" .yaml)"
  awk -F': *' '
    /^(model|size|epochs|seed|grouped_batch|hflip):/ { v[$1]=$2 }
    END {
      printf "       %s@%s e%s seed%s  grouped=%s hflip=%s 全量=true\n",
        v["model"], v["size"], v["epochs"], v["seed"],
        (v["grouped_batch"] == "" ? "false" : v["grouped_batch"]),
        (v["hflip"]         == "" ? "0"     : v["hflip"])
    }' "$f"
  i=$((i + 1))
done
[ "$i" -eq "$N" ] || { echo "[FAIL] 配置清单只打印了 $i / $N 行" >&2; exit 2; }

echo ""
echo "提交作业（数组 0-$((N+1))%1，共 $((N + 2)) 个任务）…"
J=$(sbatch \
  --job-name="cxrP" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --array="0-$((N + 1))%1" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh")
echo "  $J"
[ -n "${J:-}" ] || { echo "[FAIL] 未提交（sbatch 没返回 job id）" >&2; exit 2; }

echo ""
echo "=============================================================="
echo " 已提交：$J"
echo "   任务 0-$((N - 1))  2 个容量训练（串行，约 35 分钟）"
echo "   任务 $N        收集 valid+test 概率（含 TTA，约 25 分钟）"
echo "   任务 $((N + 1))       决策 + 出 CSV（不到 1 分钟）"
echo "=============================================================="

cat <<EOF

监控：squeue -u \$USER

============ 起来后 5 分钟内确认 ============
LOGDIR=$HERE/logs
grep -h "grouped_batch" \$LOGDIR/cxrP*.log
grep -h "Traceback\|RuntimeError\|FileNotFoundError" \$LOGDIR/cxrP*.log   # 必须无输出

============ 收集任务（任务 2）============
grep -h "TTA=" \$LOGDIR/cxrP*_2.log | head -3
ls -lh results/$BATCH_ID/_infer/valid results/$BATCH_ID/_infer/test

============ 决策任务（任务 3）============
grep -h "复现验收点" -A 3 \$LOGDIR/cxrP*_3.log
grep -h "变体对比" -A 4 \$LOGDIR/cxrP*_3.log
grep -h "最终方案" -A 20 \$LOGDIR/cxrP*_3.log
ls -lh results/$BATCH_ID/_final/

============ 回传 ============
for r in results/$BATCH_ID/v0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/packP/"\$n"
  cp "\$r"metrics.json "\$r"provenance.json "\$r"checkpoints.jsonl \\
     "\$r"val_pred.npz "\$r"train.log /tmp/packP/"\$n"/ 2>/dev/null
done
mkdir -p /tmp/packP/_final /tmp/packP/_infer
cp results/$BATCH_ID/_final/* /tmp/packP/_final/ 2>/dev/null
cp results/$BATCH_ID/_final/submission_best.csv /tmp/packP/ 2>/dev/null
cp results/$BATCH_ID/_infer/*/collect_meta.json /tmp/packP/_infer/ 2>/dev/null
tar czf /tmp/batchP_results.tar.gz -C /tmp/packP .
# epoch_*.pth / best.pth / *.npz 走网盘，禁止 git add

============ 判据 ============
  1) 复现验收点必须过：{i05,g04,k01,k04,m02} = 0.81514 / 无PA 0.76812 / 273.56MB
     过不了 → 口径不一致，先查错，别管后面的数
  2) 容量线：v01 对照 i01 = 0.7987；v02 对照 i04 = 0.8010
     · 有一个 ≥ +0.005 → 容量是真缺口，下一批就在容量上加深
     · 两个都 ±0.005 → 容量也不是缺口，那就只剩「换数据表示」（保长宽比缓存）
  3) 决策：最终方案的 valid 全体 ≥ 0.81602（上一批最好）才算往前走
     无PA 基线是 0.77024

  ⚠️ 官方 valid 口径，别跟 fold-0 比。
  ⚠️ 用了 TTA 的话前向次数翻倍，**必须复测 T4 延迟**（单图 batch=1 均值 < 100ms）。
  ⚠️ 提交前跑 tmp/validate_submission.py 过一遍（15 项）。
EOF
