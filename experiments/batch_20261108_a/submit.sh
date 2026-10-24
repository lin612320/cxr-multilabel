#!/bin/bash
# submit.sh — 批次 batch_20261108_a：三条线一起上 + 延迟实测（**一个作业**）
#
#   bash experiments/batch_20261108_a/submit.sh
#
# 前置（只需做一次）：bash experiments/batch_20261108_a/build_pad_cache.sh
#
# --array="0-8%1" 串行，共 9 个任务：
#   0 c01  SupCon 第 1 阶段（只开对比损失，存 encoder）
#   1 c02  SupCon 第 2 阶段（从 c01 的 encoder 微调）
#   2 p01  保长宽比缓存 · convnext_tiny
#   3 p02  保长宽比缓存 · effv2s
#   4 w01  容量加深 · convnext_base e10 s42
#   5 w02  容量加深 · convnext_base e10 s7
#   6      收集 13 个成员 valid+test 概率（含 TTA）
#   7      决策 + 出 submission.csv（含 0.81514 复现验收点）
#   8      单图 batch=1 延迟实测
#
# 预计：训练约 95 分钟 + 收集 5 + 决策 2 + 延迟 3 ≈ 105 分钟（A100）
set -euo pipefail

trap 'rc=$?; echo "" >&2; echo "[FAIL] submit.sh 在第 $LINENO 行异常退出（RC=${rc}）—— **一个作业都没有提交**" >&2; echo "       把上面这段完整贴回给林子航，不要手工 sbatch 绕过。" >&2' ERR

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BATCH_ID="$(basename "$HERE")"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

# pad 缓存的根：叶目录名仍叫 v1_320，只是换个根（这样 CXRCache 一行都不用改）
export CXR_CACHE_PAD320="${CXR_CACHE_PAD320:-$(dirname "$CXR_CACHE_320")/pad_aspect/v1_320}"
export BATCH_DIR="$HERE"
export BATCH_ID

mkdir -p "$HERE/logs" "$REPO/results/$BATCH_ID"

FAIL=0

echo "======================================================================"
echo " 提交 $BATCH_ID · 容量加深 + 保长宽比 + 两阶段 SupCon + 延迟实测"
echo ""
echo "  三条线各改一个变量，都有明确对照："
echo "   容量   w01/w02  convnext_base e10   vs v01 e6 = 0.80540（上批唯一超判据）"
echo "   方向3  p01/p02  pad 保长宽比缓存    vs i01 0.7987 / i05 0.8039"
echo "   方向1  c01→c02  两阶段 SupCon       vs i01 0.7987（上批做法是错的，重做）"
echo ""
echo "  任务 0..5  6 个训练 | 6 收集 | 7 决策出 CSV | 8 延迟实测"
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
  echo "  ✅ 所有 grep 都加了 -- 保护（模式串以 - 开头也不会被当成选项）"
fi

echo ""
echo "【1】代码前置检查"
for pat_file in \
  "supcon_ce_off|src/train.py" \
  "save_final_encoder|src/train.py" \
  "def supcon_loss|src/train.py" \
  "--pad|scripts/make_cache.py" \
  "def _fit_pad|scripts/make_cache.py" \
  "def resolve_cache|scripts/collect_member_probs.py" \
  "def _resolve_cache|ops/measure_latency.py" \
  "def perclass_on_set|scripts/pick_final_ensemble.py" \
  "sys.path.insert|scripts/pick_final_ensemble.py" \
  "GATE_EXPECT|scripts/pick_final_ensemble.py"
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
echo "【2b】新脚本冒烟（这批新增了建缓存与延迟实测，必须能跑）"
"${CXR_PYTHON:-python3}" -u - <<'PY' || FAIL=1
import os, subprocess, sys, tempfile
from pathlib import Path

PY = sys.executable
ok = True


def run(args, **kw):
    return subprocess.run([PY] + args, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", **kw)


# 1) 三个脚本都能 --help
for s in ("scripts/make_cache.py", "scripts/collect_member_probs.py",
          "scripts/pick_final_ensemble.py", "ops/measure_latency.py"):
    r = run([s, "--help"])
    good = r.returncode == 0
    print(f"  {'✅' if good else '❌'} {s} --help", flush=True)
    ok &= good

# 2) make_cache 必须认识 --pad，collect 必须认识 --tta-out / 多缓存根
r = run(["scripts/make_cache.py", "--help"])
good = "--pad" in (r.stdout or "")
print(f"  {'✅' if good else '❌'} make_cache 认识 --pad（方向 3 的开关）", flush=True)
ok &= good
r = run(["scripts/collect_member_probs.py", "--help"])
good = "--tta-out" in (r.stdout or "") and "--limit-studies" in (r.stdout or "")
print(f"  {'✅' if good else '❌'} collect 认识 --tta-out / --limit-studies", flush=True)
ok &= good

# 3) 决策脚本：没有概率时 RC=2
d = Path(tempfile.mkdtemp())
(d / "m.txt").write_text("a_1\nb_2\n", encoding="utf-8")
r = run(["scripts/pick_final_ensemble.py", "--run-ids-file", str(d / "m.txt"),
         "--valid-npz", str(d / "nope.npz"), "--test-npz", str(d / "nope2.npz"),
         "--data-dir", str(d), "--out-dir", str(d / "o")])
msg = (r.stdout or "") + (r.stderr or "")
good = r.returncode == 2 and ("一个成员都没有" in msg)
print(f"  {'✅' if good else '❌'} 没有概率时 RC={r.returncode} 且明确报错", flush=True)
ok &= good

# 4) 陌生 cwd + 绝对路径 + 无 PYTHONPATH 调 --help（2026-10-24 那次任务 3 的死法）
d2 = Path(tempfile.mkdtemp())
env2 = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
r = run([str(Path.cwd() / "scripts" / "pick_final_ensemble.py"), "--help"],
        cwd=str(d2), env=env2)
msg = (r.stdout or "") + (r.stderr or "")
good = r.returncode == 0 and "ModuleNotFoundError" not in msg
print(f"  {'✅' if good else '❌'} 陌生 cwd + 绝对路径调用 --help（src 能 import）", flush=True)
if not good:
    print("\n".join(msg.strip().splitlines()[-6:]), flush=True)
ok &= good

# 5) 延迟实测工具：没有 GPU 时必须说「不算数」，不能假装 PASS
d3 = Path(tempfile.mkdtemp())
r = run(["ops/measure_latency.py", "--run-ids", "no_such_member",
         "--results-root", str(d3), "--data-dir", os.environ["CXR_DATA"],
         "--cache-root", os.environ["CXR_CACHE_320"],
         "--n-images", "2", "--warmup", "0", "--out", str(d3 / "l.json")])
msg = (r.stdout or "") + (r.stderr or "")
good = r.returncode == 2 and ("一个成员都没量成" in msg)
print(f"  {'✅' if good else '❌'} 延迟工具：找不到成员时 RC=2（不静默）", flush=True)
ok &= good
if not ok:
    raise SystemExit("[FAIL] 新脚本冒烟没通过")
print("  ✅ 四个脚本都能跑，护栏也在", flush=True)
PY

echo ""
echo "【3】config 合法性（6 个，三组各自的唯一变量必须对）"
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
  for k in model pretrained size epochs seed fold agg valid_official; do
    awk -v k="^$k:" '$0 ~ k {found=1} END{exit !found}' "$f" \
      || { echo "  [FAIL] $base: 缺 $k" >&2; FAIL=1; }
  done
  if awk '/^[[:space:]]*#/{next} /biovil|xrv|mocoxr|test_matched/{print; found=1} END{exit !found}' "$f"; then
    echo "  [FAIL] $base: 含禁用的权重或 resample（非注释行）" >&2; FAIL=1
  fi
  CD=$(awk -F': *' '/^cache_dir:/{print $2; exit}' "$f")
  case "$base" in
    c01*)
      # 第 1 阶段：只开 SupCon、无 grouped、batch 128、必须存 encoder
      [ "$(awk -F': *' '/^supcon_ce_off:/{print $2; exit}' "$f")" = "true" ] \
        || { echo "  [FAIL] $base: 必须 supcon_ce_off: true" >&2; FAIL=1; }
      [ "$(awk -F': *' '/^grouped_batch:/{print $2; exit}' "$f")" = "false" ] \
        || { echo "  [FAIL] $base: 第 1 阶段必须 grouped_batch: false（要跨 study 正对）" >&2; FAIL=1; }
      [ "$(awk -F': *' '/^batch_size:/{print $2; exit}' "$f")" = "128" ] \
        || { echo "  [FAIL] $base: 第 1 阶段必须 batch_size: 128" >&2; FAIL=1; }
      grep -qE '^save_final_encoder:' "$f" \
        || { echo "  [FAIL] $base: 缺 save_final_encoder（第 2 阶段没东西可用）" >&2; FAIL=1; }
      ;;
    c02*)
      grep -qE '^init_from:.*c01_' "$f" \
        || { echo "  [FAIL] $base: init_from 必须指向 c01 的 encoder" >&2; FAIL=1; }
      # 注意用 if，不能写成 `awk ... && { ... }`：awk 没匹配时返回 1，
      # 那条 && 列表整体非 0，在 set -e 下会把脚本直接干掉。
      if awk '/^[[:space:]]*#/{next} /^supcon_weight:/{found=1} END{exit !found}' "$f"; then
        echo "  [FAIL] $base: 第 2 阶段不该再开 supcon_weight" >&2; FAIL=1
      fi
      ;;
    p0*)
      [ "$CD" = '${CXR_CACHE_PAD320}' ] \
        || { echo "  [FAIL] $base: cache_dir 必须指向 pad 缓存（现在是 $CD）" >&2; FAIL=1; }
      ;;
    w0*)
      [ "$(awk -F': *' '/^model:/{print $2; exit}' "$f")" = "convnext_base" ] \
        || { echo "  [FAIL] $base: 容量线必须是 convnext_base" >&2; FAIL=1; }
      [ "$(awk -F': *' '/^epochs:/{print $2; exit}' "$f")" = "10" ] \
        || { echo "  [FAIL] $base: 容量线必须 epochs: 10（e6 是 v01，已训过）" >&2; FAIL=1; }
      ;;
    *) echo "  [FAIL] $base: run_id 必须以 c01/c02/p0/w0 开头" >&2; FAIL=1 ;;
  esac
done
echo "  ✅ config 全部合法：c01 只开 SupCon / c02 从它初始化 / p 组用 pad 缓存 / w 组 base e10"

echo ""
echo "【4】成员清单"
MEM="$HERE/ensemble_members.txt"
if [ ! -f "$MEM" ]; then
  echo "  [FAIL] 缺 ensemble_members.txt" >&2; FAIL=1
else
  IDS_ONLY=$(awk '/^[[:space:]]*#/{next} /^[[:space:]]*$/{next} {print $1}' "$MEM")
  CNT_MEM=$(printf '%s\n' "$IDS_ONLY" | awk 'NF{n++} END{print n+0}')
  echo "  候选成员 $CNT_MEM 个（应为 13 = 上批并集 8 + 容量 2 + 方向3 2 + 方向1 1）"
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
    # c01 是预训练阶段（没有分类头），不进集成
    # 用 if 而不是 `[ ... ] && continue`：后者在条件不成立时返回 1，set -e 会直接退出
    if [ "$rid" = "c01_convnexttiny_ssl_pre_e3" ]; then
      continue
    fi
    printf '%s\n' "$IDS_ONLY" | grep -qx -- "$rid" \
      || { echo "  [FAIL] config 里的 $rid 不在清单里" >&2; FAIL=1; }
  done
  echo "  ✅ 5 个新 config 都在清单里（c01 是预训练阶段，不进集成）"
fi

echo ""
echo "【5】数据与缓存"
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }
PAD_ROOT="$(dirname "$CXR_CACHE_PAD320")"
if [ -f "$CXR_CACHE_PAD320/meta.json" ]; then
  echo "  ✅ pad 缓存在：$CXR_CACHE_PAD320"
else
  echo "  [FAIL] pad 缓存不存在：$CXR_CACHE_PAD320" >&2
  echo "         先跑：bash experiments/batch_20261108_a/build_pad_cache.sh" >&2
  FAIL=1
fi

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

N=$(ls "$HERE"/configs/*.yaml | wc -l)
if [ "$N" -ne 6 ]; then
  echo "[FAIL] 配置数应为 6，实际 $N —— 目录被污染" >&2; exit 2
fi

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"
echo "6 个训练 run："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  echo "  [$i] $(basename "$f" .yaml)"
  awk -F': *' '
    /^(model|epochs|seed|batch_size|grouped_batch|supcon_ce_off|cache_dir):/ { v[$1]=$2 }
    END {
      printf "       %s e%s seed%s bs%s grouped=%s supcon_only=%s cache=%s\n",
        v["model"], v["epochs"], v["seed"], v["batch_size"],
        (v["grouped_batch"] == "" ? "false" : v["grouped_batch"]),
        (v["supcon_ce_off"] == "" ? "false" : v["supcon_ce_off"]),
        (v["cache_dir"] ~ /PAD/ ? "pad" : "v1")
    }' "$f"
  i=$((i + 1))
done
[ "$i" -eq "$N" ] || { echo "[FAIL] 配置清单只打印了 $i / $N 行" >&2; exit 2; }

echo ""
echo "提交作业（数组 0-$((N+2))%1，共 $((N + 3)) 个任务）…"
J=$(sbatch \
  --job-name="cxrW" \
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
echo "   任务 0-5  6 个训练（约 95 分钟）"
echo "   任务 6    收集 13 个成员概率（约 5 分钟）"
echo "   任务 7    决策 + 出 CSV（约 2 分钟）"
echo "   任务 8    延迟实测（约 3 分钟）"
echo "=============================================================="

cat <<EOF

监控：squeue -u \$USER
LOGDIR=$HERE/logs

============ 起来后 5 分钟自查 ============
grep -h "SupCon 已开启"      \$LOGDIR/cxrW*.log   # c01 应有；c02 不应有
grep -h "supcon-only"        \$LOGDIR/cxrW*.log   # c01 应有（CE 关掉了）
grep -h "pad-aspect"         \$LOGDIR/cxrW*.log   # p01/p02 的建缓存日志里应有
grep -h "Traceback\|RuntimeError\|FileNotFoundError" \$LOGDIR/cxrW*.log   # 必须无输出

============ c01 必须先成功，c02 才有东西可初始化 ============
grep -h "已写 encoder" -A 1 \$LOGDIR/cxrW*_0.log
ls -lh results/$BATCH_ID/c01_convnexttiny_ssl_pre_e3/encoder.pth

============ 决策（任务 7）============
grep -h "复现验收点" -A 3 \$LOGDIR/cxrW*_7.log     # 必须 0.81514 / 0.76812 / 273.56
grep -h "最终方案"   -A 20 \$LOGDIR/cxrW*_7.log

============ 延迟（任务 8）============
grep -h "判定 =" -B 3 \$LOGDIR/cxrW*_8.log

============ 回传 ============
for r in results/$BATCH_ID/[cpw]0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/packW/"\$n"
  cp "\$r"metrics.json "\$r"provenance.json "\$r"checkpoints.jsonl \\
     "\$r"val_pred.npz "\$r"train.log /tmp/packW/"\$n"/ 2>/dev/null
done
mkdir -p /tmp/packW/_final /tmp/packW/_infer /tmp/packW/_latency
cp results/$BATCH_ID/_final/* /tmp/packW/_final/ 2>/dev/null
cp results/$BATCH_ID/_final/submission_best.csv /tmp/packW/ 2>/dev/null
cp results/$BATCH_ID/_infer/*/collect_meta.json /tmp/packW/_infer/ 2>/dev/null
cp results/$BATCH_ID/_latency/* /tmp/packW/_latency/ 2>/dev/null
tar czf /tmp/batchW_results.tar.gz -C /tmp/packW .

============ 判据 ============
  0) 复现验收点必须过：{i05,g04,k01,k04,m02} = 0.81514 / 无PA 0.76812 / 273.56MB
  1) 容量：w01/w02 vs v01 e6 = 0.80540
     · 两个种子都 ≥ +0.005 → 容量是硬缺口，继续加深
     · 只有一个涨 → 种子运气，别当真
  2) 方向 3（pad）：p01 vs i01 = 0.7987；p02 vs i05 = 0.8039
     · 重点看**无PA 子组**（pad 就是为了修 AP 便携片的形变）
  3) 方向 1（两阶段 SupCon）：c02 vs i01 = 0.7987
     · 重点看 **c1 / c4 / c8** 三类，不看宏观
  4) 集成：最终 valid 全体 ≥ 0.82208（上一批逐类方案）才算前进
  5) 延迟：A100 均值 ≤ 25 ms 才算过；WARN 就要到 T4 复核；FAIL 必须砍成员

  ⚠️ 官方 valid 口径，别跟 fold-0 比。
  ⚠️ 线上换算：本地×100 − 4.70（用 0.82208 → 77.51 这一个干净点校准的）。
  ⚠️ 提交前跑 tmp/validate_submission.py 过一遍。
EOF
