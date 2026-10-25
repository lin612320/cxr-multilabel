#!/bin/bash
# submit.sh — 批次 batch_20261109_a：体位条件化选成员 + mixup（**一个作业、5 个任务**）
#
#   bash experiments/batch_20261109_a/submit.sh
#
# --array="0-4%1" 串行：
#   0 x01  mixup 0.2 @ e6     （对照 v01 = 0.80540）
#   1 x02  mixup 0.2 @ e10    （对照 w01 = 0.80469）
#   2      收集 15 个成员 valid+test 概率
#   3      体位条件化的逐类选成员 + 出 CSV（含 0.81514 复现验收点）
#   4      单图 batch=1 延迟实测
#
# 预计：训练约 40 分钟 + 收集 5 + 决策 2 + 延迟 3 ≈ 50 分钟（A100）
set -euo pipefail

trap 'rc=$?; echo "" >&2; echo "[FAIL] submit.sh 在第 $LINENO 行异常退出（RC=${rc}）—— **一个作业都没有提交**" >&2; echo "       把上面这段完整贴回给林子航，不要手工 sbatch 绕过。" >&2' ERR

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"
export CXR_CACHE_PAD320="${CXR_CACHE_PAD320:-$(dirname "$CXR_CACHE_320")/pad_aspect/v1_320}"
export BATCH_DIR="$HERE"
export BATCH_ID

mkdir -p "$HERE/logs" "$REPO/results/$BATCH_ID"

FAIL=0

echo "======================================================================"
echo " 提交 $BATCH_ID · 体位条件化选成员 + mixup"
echo ""
echo "  上一批线上 77.51（本地 0.82237）。三条表示侧改动（容量/长宽比/对比学习）全部为负，"
echo "  所以这批只做两件事："
echo "   ① 口径：把「逐类选成员」再加一层「按体位组（无PA/含PA）分别选」"
echo "      机制：两子群 AUC 差 0.11（0.77 vs 0.877），一把尺子挑等于两边都不最优"
echo "   ② 表示：mixup —— 我们唯一没单独跑过的经典增强（其余增强全是否掉的）"
echo ""
echo "  任务 0..1 训练 | 2 收集 | 3 决策出 CSV | 4 延迟"
echo "======================================================================"

echo ""
echo "【0】自身静态检查"
BAD_GREP=$(awk '
  /^[[:space:]]*#/ { next }
  /\$\(grep/ && !/\|\| true/ { printf "第 %d 行: 命令替换里裸用 grep\n", NR }
' "$HERE/submit.sh" 2>/dev/null || true)
if [ -n "${BAD_GREP:-}" ]; then
  echo "  [FAIL] $BAD_GREP" >&2; FAIL=1
else
  echo "  ✅ 没有「命令替换裸用 grep」"
fi
BAD_DASH=$(awk '
  /^[[:space:]]*#/ { next }
  /grep -q[Fx]e?[[:space:]]+"\$pat"/ && !/grep -q[Fx]e?[[:space:]]+--[[:space:]]+"\$pat"/ { printf "第 %d 行: %s\n", NR, $0 }
' "$HERE/submit.sh" 2>/dev/null || true)
if [ -n "${BAD_DASH:-}" ]; then
  echo "  [FAIL] 有 grep 没加 -- 保护：" >&2
  echo "$BAD_DASH" | sed 's/^/    /' >&2; FAIL=1
else
  echo "  ✅ 所有 grep 都加了 -- 保护"
fi

echo ""
echo "【1】代码前置检查"
for pat_file in \
  "def routed_macro|scripts/pick_view_ensemble.py" \
  "def perclass_on_rows|scripts/pick_view_ensemble.py" \
  "GATE_EXPECT|scripts/pick_view_ensemble.py" \
  "MIN_VIEW_GAIN|scripts/pick_view_ensemble.py" \
  "sys.path.insert|scripts/pick_view_ensemble.py" \
  "def supcon_loss|src/train.py" \
  "mixup|src/train.py" \
  "grouped_batch|src/train.py" \
  "def load_one(ckpt: Path, device)|ops/measure_latency.py"
do
  pat="${pat_file%%|*}"; f="${pat_file##*|}"
  if grep -qF -- "$pat" "$REPO/$f" 2>/tmp/cxr_grep_err.$$; then
    echo "  ✅ $f 含 '$pat'"
  else
    rc=$?
    if [ "$rc" -ge 2 ]; then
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
echo "【2】合规硬闸（5 个用例，约 2 分钟，中间没输出是在 import torch）"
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
         ("mixup 合法（本批要用）", "mixup: 0.2", False)]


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
        print(f"  {'✅' if good else '❌'} {tag:<20} 被拦={blocked} 跑完={completed}", flush=True)
        ok &= good
if not ok:
    raise SystemExit("[FAIL] 合规硬闸或 mixup 用例没按预期工作")
print("  ✅ 该拦的拦住，mixup 真的能跑", flush=True)
PY

echo ""
echo "【2b】新脚本冒烟（这批的关键闸门是 pick_view_ensemble.py）"
"${CXR_PYTHON:-python3}" -u - <<'PY' || FAIL=1
import os, subprocess, sys, tempfile
from pathlib import Path

PY = sys.executable
ok = True


def run(args, **kw):
    return subprocess.run([PY] + args, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", **kw)


# 1) 四个脚本都能 --help
for s in ("scripts/pick_view_ensemble.py", "scripts/collect_member_probs.py",
          "scripts/pick_final_ensemble.py", "ops/measure_latency.py"):
    r = run([s, "--help"])
    good = r.returncode == 0
    print(f"  {'✅' if good else '❌'} {s} --help", flush=True)
    ok &= good

# 2) pick_view 必须认识本批的两个关键 flag
r = run(["scripts/pick_view_ensemble.py", "--help"])
txt = r.stdout or ""
for flag in ("--valid-npz", "--test-npz", "--budget-mb", "--skip-gate"):
    good = flag in txt
    print(f"  {'✅' if good else '❌'} pick_view 认识 {flag}", flush=True)
    ok &= good

# 3) 没有概率时 RC=2
d = Path(tempfile.mkdtemp())
(d / "m.txt").write_text("a_1\nb_2\n", encoding="utf-8")
r = run(["scripts/pick_view_ensemble.py", "--run-ids-file", str(d / "m.txt"),
         "--valid-npz", str(d / "nope.npz"), "--test-npz", str(d / "nope2.npz"),
         "--data-dir", str(d), "--out-dir", str(d / "o")])
msg = (r.stdout or "") + (r.stderr or "")
good = r.returncode == 2 and ("空的" in msg or "一个成员" in msg)
print(f"  {'✅' if good else '❌'} 没有概率时 RC={r.returncode} 且明确报错", flush=True)
ok &= good

# 4) 陌生 cwd + 绝对路径 + 无 PYTHONPATH（2026-10-24 那次任务 3 的死法）
d2 = Path(tempfile.mkdtemp())
env2 = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
r = run([str(Path.cwd() / "scripts" / "pick_view_ensemble.py"), "--help"],
        cwd=str(d2), env=env2)
msg = (r.stdout or "") + (r.stderr or "")
good = r.returncode == 0 and "ModuleNotFoundError" not in msg
print(f"  {'✅' if good else '❌'} 陌生 cwd + 绝对路径调用 --help（src 能 import）", flush=True)
if not good:
    print("\n".join(msg.strip().splitlines()[-6:]), flush=True)
ok &= good

# 5) 延迟工具：两个缓存根 + 找不到成员 RC=2（2026-10-25 的死法）
d3 = Path(tempfile.mkdtemp())
r = run(["ops/measure_latency.py", "--run-ids", "no_such_member",
         "--results-root", str(d3), "--data-dir", os.environ["CXR_DATA"],
         "--cache-root", os.environ["CXR_CACHE_320"],
         os.environ.get("CXR_CACHE_PAD320", os.environ["CXR_CACHE_320"]),
         "--n-images", "2", "--warmup", "0", "--out", str(d3 / "l.json")])
msg = (r.stdout or "") + (r.stderr or "")
good = r.returncode == 2 and ("一个成员都没量成" in msg) and "TypeError" not in msg
print(f"  {'✅' if good else '❌'} 延迟工具：两个缓存根 + 找不到成员 RC=2", flush=True)
ok &= good

if not ok:
    raise SystemExit("[FAIL] 新脚本冒烟没通过")
print("  ✅ 脚本都能跑，护栏也在", flush=True)
PY

echo ""
echo "【3】config 合法性"
BADCFG=$(grep -l '\${{' "$HERE"/configs/*.yaml 2>/dev/null || true)
if [ -n "$BADCFG" ]; then
  echo "  [FAIL] 有双层花括号：" >&2; FAIL=1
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
  MX=$(awk -F': *' '/^mixup:/{print $2; exit}' "$f")
  [ "$MX" = "0.2" ] || { echo "  [FAIL] $base: mixup=$MX，本批必须 0.2" >&2; FAIL=1; }
  [ "$(awk -F': *' '/^model:/{print $2; exit}' "$f")" = "convnext_base" ] \
    || { echo "  [FAIL] $base: 必须以 v01/w01（convnext_base）为对照" >&2; FAIL=1; }
  case "$base" in
    x01*) [ "$(awk -F': *' '/^epochs:/{print $2; exit}' "$f")" = "6" ] || { echo "  [FAIL] $base: epochs 必须 6" >&2; FAIL=1; } ;;
    x02*) [ "$(awk -F': *' '/^epochs:/{print $2; exit}' "$f")" = "10" ] || { echo "  [FAIL] $base: epochs 必须 10" >&2; FAIL=1; } ;;
    *) echo "  [FAIL] $base: run_id 必须以 x01/x02 开头" >&2; FAIL=1 ;;
  esac
done
echo "  ✅ config 全部合法：mixup 0.2，x01 @e6 / x02 @e10，均为 convnext_base"

echo ""
echo "【4】成员清单"
MEM="$HERE/ensemble_members.txt"
if [ ! -f "$MEM" ]; then
  echo "  [FAIL] 缺 ensemble_members.txt" >&2; FAIL=1
else
  IDS_ONLY=$(awk '/^[[:space:]]*#/{next} /^[[:space:]]*$/{next} {print $1}' "$MEM")
  CNT_MEM=$(printf '%s\n' "$IDS_ONLY" | awk 'NF{n++} END{print n+0}')
  echo "  候选成员 $CNT_MEM 个（应为 15 = 上批 13 + 2 个 mixup）"
  [ "$CNT_MEM" -eq 15 ] || { echo "  [FAIL] 成员数应为 15，实际 $CNT_MEM" >&2; FAIL=1; }
  BAD_SHAPE=$(printf '%s\n' "$IDS_ONLY" | awk 'NF && $0 !~ /^[a-z][0-9][0-9]_[a-z0-9_]+$/ {print NR": "$0}')
  if [ -n "${BAD_SHAPE:-}" ]; then
    echo "  [FAIL] 清单里有不像 run_id 的行：" >&2
    echo "$BAD_SHAPE" | sed 's/^/    /' >&2; FAIL=1
  else
    echo "  ✅ 每一行都是合法 run_id（没有注释或标题）"
  fi
  DIRTY=$(printf '%s\n' "$IDS_ONLY" | grep -nE 'biovil|xrv|mocoxr|_rs_full|distill5|distill6|g06_swinv2t' || true)
  if [ -n "${DIRTY:-}" ]; then
    echo "  [FAIL] 候选里混进了脏成员：" >&2
    echo "$DIRTY" | sed 's/^/    /' >&2; FAIL=1
  else
    echo "  ✅ 没有医学权重 / test_matched / 蒸馏学生 / 已剔除的 g06"
  fi
  for anchor in g04_densenet201_320_e10_s42_full k01_convnext_t_320_e25_s7_full \
                k04_convnext_s_320_e25_s42_full m02_convnext_t_ssl_320_e10_s42_full \
                i05_efficientnetv2s_full_e6_grouped_hflip_s7; do
    printf '%s\n' "$IDS_ONLY" | grep -qx -- "$anchor" \
      || { echo "  [FAIL] 池子里缺验收点成员 $anchor" >&2; FAIL=1; }
  done
  echo "  ✅ 0.81514 复现验收点的 5 个成员全在池子里"
  for f in $(ls "$HERE"/configs/*.yaml | sort); do
    rid=$(basename "$f" .yaml)
    printf '%s\n' "$IDS_ONLY" | grep -qx -- "$rid" \
      || { echo "  [FAIL] config 里的 $rid 不在清单里" >&2; FAIL=1; }
  done
  echo "  ✅ 2 个新 config 都在清单里"
fi

echo ""
echo "【5】数据与缓存"
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }
echo "  ✅ 320 缓存与切分都在"
# pad 缓存本批不训练，但成员池里有 p01/p02，采集时要能找到它们
if [ -f "$CXR_CACHE_PAD320/meta.json" ]; then
  echo "  ✅ pad 缓存在（p01/p02 这两个成员要它才能跑前向）"
else
  echo "  [FAIL] 缺 pad 缓存 $CXR_CACHE_PAD320 —— 池子里的 p01/p02 无法采集概率" >&2
  FAIL=1
fi

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

N=$(ls "$HERE"/configs/*.yaml | wc -l)
if [ "$N" -ne 2 ]; then
  echo "[FAIL] 配置数应为 2，实际 $N —— 目录被污染" >&2; exit 2
fi

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"
echo "2 个训练 run："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  echo "  [$i] $(basename "$f" .yaml)"
  awk -F': *' '
    /^(model|epochs|seed|mixup|grouped_batch|hflip):/ { v[$1]=$2 }
    END {
      printf "       %s e%s seed%s mixup=%s grouped=%s hflip=%s\n",
        v["model"], v["epochs"], v["seed"], v["mixup"],
        (v["grouped_batch"] == "" ? "false" : v["grouped_batch"]),
        (v["hflip"] == "" ? "0" : v["hflip"])
    }' "$f"
  i=$((i + 1))
done
[ "$i" -eq "$N" ] || { echo "[FAIL] 配置清单只打印了 $i / $N 行" >&2; exit 2; }

echo ""
echo "提交作业（数组 0-$((N+2))%1，共 $((N + 3)) 个任务）…"
J=$(sbatch \
  --job-name="cxrV" \
  --partition="${CXR_PARTITION:-Students}" \
  --gres="${CXR_GRES:-gpu:A100:1}" \
  --cpus-per-task="${CXR_CPUS:-4}" \
  --mem="${CXR_MEM:-16G}" \
  --time=4:00:00 \
  --array="0-$((N + 2))%1" \
  --output="$HERE/logs/%x_%A_%a.log" \
  --export=ALL \
  "$HERE/job.sh")
echo "  $J"
[ -n "${J:-}" ] || { echo "[FAIL] 未提交（sbatch 没返回 job id）" >&2; exit 2; }

echo ""
echo "=============================================================="
echo " 已提交：$J"
echo "   任务 0-1  2 个 mixup 训练（约 40 分钟）"
echo "   任务 2    收集 15 个成员概率（约 5 分钟）"
echo "   任务 3    体位条件化决策 + 出 CSV（约 2 分钟）"
echo "   任务 4    延迟实测（约 3 分钟）"
echo "=============================================================="

cat <<EOF

监控：squeue -u \$USER
LOGDIR=$HERE/logs

============ 起来后 5 分钟自查 ============
grep -h "混合增强"   \$LOGDIR/cxrV*.log   # 2 个都应有 mixup_alpha=0.2
grep -h "Traceback\|RuntimeError\|FileNotFoundError" \$LOGDIR/cxrV*.log   # 必须无输出

============ 决策（任务 3）============
grep -h "复现验收点" -A 3 \$LOGDIR/cxrV*_3.log     # 必须 0.81514 / 0.76812 / 273.56
grep -h "【对比】"  -A 4 \$LOGDIR/cxrV*_3.log       # 看 Δ 是否 ≥ 0.0005
grep -h "逐 (类, 体位组) 明细" -A 21 \$LOGDIR/cxrV*_3.log

============ 延迟（任务 4）============
grep -h "判定 =" -B 3 \$LOGDIR/cxrV*_4.log

============ 回传 ============
for r in results/$BATCH_ID/x0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/packV/"\$n"
  cp "\$r"metrics.json "\$r"provenance.json "\$r"checkpoints.jsonl \\
     "\$r"val_pred.npz "\$r"train.log /tmp/packV/"\$n"/ 2>/dev/null
done
mkdir -p /tmp/packV/_final /tmp/packV/_infer /tmp/packV/_latency
cp results/$BATCH_ID/_final/* /tmp/packV/_final/ 2>/dev/null
cp results/$BATCH_ID/_final/submission_best.csv /tmp/packV/ 2>/dev/null
cp results/$BATCH_ID/_infer/*/collect_meta.json /tmp/packV/_infer/ 2>/dev/null
cp results/$BATCH_ID/_latency/* /tmp/packV/_latency/ 2>/dev/null
tar czf /tmp/batchV_results.tar.gz -C /tmp/packV .

============ 判据 ============
  0) 复现验收点必须过：{i05,g04,k01,k04,m02} = 0.81514 / 无PA 0.76812 / 273.56MB
  1) mixup：x01 vs v01 = 0.80540；x02 vs w01 = 0.80469
     · 两个都涨 → mixup 是真增强，下一批直接进配方
     · 只有 e10 涨 → mixup 需要更长跑道
  2) 体位条件化：Δ ≥ 0.0005 才采用（脚本自己判，不采用就退回上一版做法）
     重点看**无PA** 那一列有没有涨 —— 它占 test 的 74.8%
  3) 最终 valid ≥ 0.82237（上一批）才算前进
  4) 延迟：A100 均值 ≤ 25 ms；WARN 要到 T4 复核；FAIL 要砍成员

  ⚠️ 线上换算：本地×100 − 4.70（0.82208 → 77.51 这一个干净点）。
  ⚠️ 提交前跑 tmp/validate_submission.py 过一遍。
EOF
