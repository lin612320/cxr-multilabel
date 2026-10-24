#!/bin/bash
# submit.sh — 批次 batch_20261106_a：SupCon（老师方向 1）+ e8 补训 + **出提交文件**（**一个作业**）
#
#   cd <仓库根>
#   bash experiments/batch_20261106_a/submit.sh
#
# 只提交 **1 个 sbatch**，--array="0-7%1" 串行：
#   任务 0..5 → 6 个训练 run（4 个 SupCon + 2 个 e8）
#   任务 6    → 14 个候选成员的 **test 推理**，缓存概率（出 CSV 的前提）
#   任务 7    → 合规集成搜索 + 出 submission.csv
#
# 预计：6 个 run 约 55 分钟 + 收集约 15 分钟 + 集成约 10 分钟 ≈ 80 分钟（A100）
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
echo " 提交 $BATCH_ID · SupCon + e8 + 出提交文件（一个作业）"
echo ""
echo "  两条线各自对应一个方向，都只改**一个**数："
echo "   SupCon（老师方向 1）：基线 = i01，只差 supcon_* 三个超参"
echo "     s01 λ=0.1        s03 λ=0.5 + 错样本加权"
echo "     s02 λ=0.5        s04 λ=0.5 + 严格正对 Jaccard≥0.5"
echo "   e8 补训：基线 = i01 / i05，只差 epochs 6→8"
echo "     t01 convnext_tiny s42 e8    t02 effv2s s7 e8"
echo ""
echo "  任务 0..5  6 个训练 run"
echo "  任务 6     14 个成员的 test 推理（缓存概率）"
echo "  任务 7     集成搜索 + **出 submission.csv**（14 候选，2^14 子集）"
echo ""
echo "  池子是按上一批真实结果重排的：g04/k01/k04/m02 是上一批每个 Top 子集都有的锚点，"
echo "  i 组只留最强三个 + SupCon 的对照基线 i01。上一批最优子集"
echo "  {i05,g04,k01,k04,m02}=0.8151 完整地在池子里 → 本次**必须复现**，复现不出就是有 bug。"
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
echo "【1】代码前置检查（SupCon 相关的一条都不能少）"
for pat_file in \
  "def supcon_loss|src/train.py" \
  "def attach_supcon|src/train.py" \
  "def _sd_for_save|src/train.py" \
  "def _load_ckpt|src/train.py" \
  "supcon_weight|src/train.py" \
  "grouped_batch|src/train.py" \
  "class GroupedStudyBatchSampler|src/train.py" \
  "AUG_KEYS|src/train.py" \
  "provenance|src/train.py" \
  "rrc_min|src/dataset.py" \
  "search_ensemble_clean|scripts/search_ensemble_clean.py" \
  "collect_member_probs|scripts/collect_member_probs.py"
do
  pat="${pat_file%%|*}"; f="${pat_file##*|}"
  if grep -qF "$pat" "$REPO/$f" 2>/dev/null; then
    echo "  ✅ $f 含 '$pat'"
  else
    echo "  [FAIL] $f 不含 '$pat'" >&2; FAIL=1
  fi
done

echo ""
echo "【2】合规硬闸必须真的会拦"
echo "      ⚠️ 这一步会**真跑 5 次迷你训练**（并行，约 1.5~2 分钟）。"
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
         # SupCon 与 mixup 互锁：混过之后标签是插值，正对定义不成立，必须拦住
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
        print(f"  {'✅' if good else '❌'} {tag:<16} 被拦={blocked} 跑完={completed}",
              flush=True)
        ok &= good
if not ok:
    raise SystemExit("[FAIL] 合规硬闸没按预期工作")
print("  ✅ 该拦的全拦住，干净配置没被误拦", flush=True)
PY

echo ""
echo "【2b】SupCon 端到端冒烟 + **权重键名**校验"
echo "      ⚠️ 这一步是整个批次最关键的闸门："
echo "         它保证带 SupCon 训出来的 best.pth **能**被推理脚本 strict=True 加载。"
echo "         检查错报过一次（2026-10-24 扫到了自己的注释），所以这里不扫文本，真跑一次再验文件。"
"${CXR_PYTHON:-python3}" -u - <<'PY' || FAIL=1
import os, subprocess, sys, tempfile
from pathlib import Path

BASE = """data_dir: {D}
cache_dir: {C}
model: densenet121
pretrained: false
size: 320
epochs: 1
batch_size: 8
lr: 1.0e-4
loss: bce
pos_weight: auto
warmup_epochs: 0
amp: false
seed: 42
fold: 0
agg: mean
workers: 0
max_train_images: 16
max_val_images: 16
grouped_batch: true
supcon_weight: 0.5
supcon_temp: 0.07
supcon_min_overlap: 0.0
supcon_dim: 128
supcon_hard: true
amp: true
"""
DATA = os.environ["CXR_DATA"]; CACHE = os.environ["CXR_CACHE_320"]; SPLIT = os.environ["CXR_SPLIT"]
d = Path(tempfile.mkdtemp()); cfg = d / "c.yaml"; out = d / "o"
cfg.write_text(BASE.format(D=DATA, C=CACHE) + "\n", encoding="utf-8")
r = subprocess.run([sys.executable, "-m", "src.train", "--config", str(cfg),
                    "--out", str(out), "--run-id", "smoke_supcon",
                    "--data-split", SPLIT],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
out_txt = (r.stdout or "") + (r.stderr or "")
ok = True
if "完成，用时" not in out_txt:
    print("  ❌ SupCon 冒烟没跑完：", flush=True)
    print("\n".join(out_txt.splitlines()[-25:]), flush=True)
    raise SystemExit("[FAIL] SupCon 冒烟失败")
print("  ✅ 冒烟跑完（含 supcon_hard 分支）", flush=True)
if "[supcon] term=" not in out_txt:
    print("  ❌ 日志里没有 [supcon] term= —— 损失没真的接进训练", flush=True)
    ok = False
else:
    print("  ✅ 日志里有 [supcon] term=（损失真的在算，不是开关摆着）", flush=True)

import torch
sys.path.insert(0, os.getcwd())
from src.train import build_model, NUM_CLASSES

ck = out / "best.pth"
sd = torch.load(ck, map_location="cpu", weights_only=False)["model"]
bad = [k for k in sd if k.startswith("proj.")]
if bad:
    print(f"  ❌ best.pth 里还有 proj.*：{bad[:4]} → 推理侧 strict=True 会直接崩", flush=True)
    ok = False
else:
    print("  ✅ best.pth 不含 proj.*（推理路径不会被污染）", flush=True)

# 这就是 collect_member_probs.py / make_submission.py 走的那条路
m = build_model("densenet121", NUM_CLASSES, pretrained=False, size=320)
try:
    m.load_state_dict(sd)          # strict=True
    print("  ✅ 用推理侧的方式 strict=True 加载成功", flush=True)
except Exception as exc:
    print(f"  ❌ strict=True 加载失败：{type(exc).__name__}: {exc}", flush=True)
    ok = False
if not ok:
    raise SystemExit("[FAIL] SupCon 权重键名/加载校验未通过")
PY

echo ""
echo "【3】config 合法性（剔注释后检查禁用项 + 必填键 + 本批结构）"
BADCFG=$(grep -l '\${{' "$HERE"/configs/*.yaml 2>/dev/null || true)
if [ -n "$BADCFG" ]; then
  echo "  [FAIL] 有双层花括号：" >&2; echo "$BADCFG" | sed 's/^/    /' >&2; FAIL=1
else
  echo "  ✅ 没有双层花括号"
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
  # 禁用项：只匹配非注释行（2026-10-24 的教训）
  if awk '/^[[:space:]]*#/{next} /biovil|xrv|mocoxr|test_matched/{print; found=1} END{exit !found}' "$f"; then
    echo "  [FAIL] $base: 含禁用的权重或 resample（非注释行）" >&2; FAIL=1
  fi
  # 本批共同项
  E=$(awk -F': *' '/^epochs:/{print $2; exit}' "$f")
  GB=$(awk -F': *' '/^grouped_batch:/{print $2; exit}' "$f")
  HF=$(awk -F': *' '/^hflip:/{print $2; exit}' "$f")
  VO=$(awk -F': *' '/^valid_official:/{print $2; exit}' "$f")
  SW=$(awk -F': *' '/^supcon_weight:/{print $2; exit}' "$f")
  [ "$GB" = "true" ]  || { echo "  [FAIL] $base: grouped_batch=$GB，本批必须是 true" >&2; FAIL=1; }
  [ "$HF" = "0.5" ]   || { echo "  [FAIL] $base: hflip=$HF，本批必须是 0.5" >&2; FAIL=1; }
  [ "$VO" = "true" ]  || { echo "  [FAIL] $base: valid_official=$VO，本批必须是 true" >&2; FAIL=1; }
  # 本批结构：s* = SupCon（e6），t* = 补训（e8、无 SupCon）
  case "$base" in
    s0*)
      [ "$E" = "6" ] || { echo "  [FAIL] $base: SupCon 组 epochs=$E，必须 6（与 i01 对齐）" >&2; FAIL=1; }
      [ -n "$SW" ] && [ "$SW" != "0.0" ] \
        || { echo "  [FAIL] $base: s 组必须写 supcon_weight>0（现在是 '$SW'）" >&2; FAIL=1; }
      ;;
    t0*)
      [ "$E" = "8" ] || { echo "  [FAIL] $base: 补训组 epochs=$E，必须 8" >&2; FAIL=1; }
      [ -z "$SW" ] || { echo "  [FAIL] $base: t 组不该有 supcon_weight" >&2; FAIL=1; }
      ;;
    *)
      echo "  [FAIL] $base: run_id 必须以 s0/t0 开头（本批只有这两组）" >&2; FAIL=1 ;;
  esac
done
echo "  ✅ config 全部合法（s 组 SupCon e6 / t 组补训 e8，共同项一致）"

echo ""
echo "【4】集成候选清单"
MEM="$HERE/ensemble_members.txt"
if [ ! -f "$MEM" ]; then
  echo "  [FAIL] 缺 ensemble_members.txt" >&2; FAIL=1
else
  IDS_ONLY=$(awk '/^[[:space:]]*#/{next} /^[[:space:]]*$/{next} {print $1}' "$MEM")
  CNT_MEM=$(printf '%s\n' "$IDS_ONLY" | awk 'NF{n++} END{print n+0}')
  echo "  候选成员 $CNT_MEM 个（应为 14 = 4 锚点 + 4 个 i 组 + 4 个 SupCon + 2 个补训）"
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
  # 4 个锚点必须在池子里：上一批每个 Top 子集都有它们，少了就等于把已知最好的组合扔掉
  for anchor in g04_densenet201_320_e10_s42_full k01_convnext_t_320_e25_s7_full \
                k04_convnext_s_320_e25_s42_full m02_convnext_t_ssl_320_e10_s42_full \
                i05_efficientnetv2s_full_e6_grouped_hflip_s7; do
    printf '%s\n' "$IDS_ONLY" | grep -qx "$anchor" \
      || { echo "  [FAIL] 池子里缺锚点 $anchor（上一批 Top-1 子集的成员）" >&2; FAIL=1; }
  done
  echo "  ✅ 上一批 Top-1 子集的 5 个成员全在池子里（可复现 0.8151 这个验收点）"
  # 本批新 config 必须都在清单里（防清单和 config 不一致 → 白训）
  for f in $(ls "$HERE"/configs/*.yaml | sort); do
    rid=$(basename "$f" .yaml)
    printf '%s\n' "$IDS_ONLY" | grep -qx "$rid" \
      || { echo "  [FAIL] config 里的 $rid 不在集成候选清单里" >&2; FAIL=1; }
  done
  echo "  ✅ 6 个新 config 全部在集成候选清单里"
fi

echo ""
echo "【5】数据与缓存"
: "${CXR_CACHE_320:?CXR_CACHE_320 未定义}"
[ -d "$CXR_CACHE_320" ] || { echo "[FAIL] 320 缓存不存在" >&2; FAIL=1; }
CACHE_ROOT="$(dirname "$CXR_CACHE_320")"
[ -f "$CXR_SPLIT" ] || { echo "[FAIL] 切分文件不存在" >&2; FAIL=1; }
echo "  ✅ 320 缓存与切分都在（本批只用 320，不再碰 384）"

[ "$FAIL" -eq 0 ] || { echo ""; echo "[FAIL] 前置检查未通过，未提交" >&2; exit 2; }

N=$(ls "$HERE"/configs/*.yaml | wc -l)
if [ "$N" -ne 6 ]; then
  echo "[FAIL] 配置数应为 6，实际 $N —— 目录被污染" >&2; exit 2
fi

echo ""
echo "切分 md5: $(md5sum "$CXR_SPLIT" | cut -d' ' -f1)（期望 bb6f3d283154c2aee6cf898dd9db33cd）"
echo "将执行的 $N 个训练 run："
i=0
for f in $(ls "$HERE"/configs/*.yaml | sort); do
  echo "  [$i] $(basename "$f" .yaml)"
  awk -F': *' '
    /^(model|size|epochs|seed|grouped_batch|hflip|supcon_weight|supcon_hard|supcon_min_overlap):/ { v[$1]=$2 }
    END {
      printf "       %s@%s e%s seed%s  grouped=%s hflip=%s  supcon=%s",
        v["model"], v["size"], v["epochs"], v["seed"],
        (v["grouped_batch"] == "" ? "false" : v["grouped_batch"]),
        (v["hflip"]         == "" ? "0"     : v["hflip"]),
        (v["supcon_weight"] == "" ? "off"   : v["supcon_weight"])
      if (v["supcon_weight"] != "") {
        printf "  hard=%s jac=%s",
          (v["supcon_hard"] == "" ? "false" : v["supcon_hard"]),
          (v["supcon_min_overlap"] == "" ? "0.0" : v["supcon_min_overlap"])
      }
      printf "\n"
    }' "$f"
  i=$((i + 1))
done
[ "$i" -eq "$N" ] || { echo "[FAIL] 配置清单只打印了 $i / $N 行，循环异常" >&2; exit 2; }

echo ""
echo "提交作业（数组 0-$((N+1))%1，共 $((N + 2)) 个任务：$N 训练 + 1 收集 + 1 集成）…"
J=$(sbatch \
  --job-name="cxrS" \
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
echo "   任务 0-$((N - 1))  6 个训练 run（串行，约 55 分钟）"
echo "   任务 $N        收集 14 个成员的 test 概率（约 15 分钟）"
echo "   任务 $((N + 1))       集成搜索 + 出 CSV（约 10 分钟）"
echo "=============================================================="

cat <<EOF

监控：squeue -u \$USER

============ 起来后 5 分钟内确认 ============
LOGDIR=$HERE/logs

grep -h "SupCon 已开启"   \$LOGDIR/cxrS*.log   # s01-s04 应有，t01/t02 不应有
grep -h "\[supcon\] term=" \$LOGDIR/cxrS*.log   # s 组应有（几个 batch 一次）
grep -h "grouped_batch"   \$LOGDIR/cxrS*.log   # 6 个都应有
grep -h "Traceback\|RuntimeError\|FileNotFoundError" \$LOGDIR/cxrS*.log   # 必须无输出

============ 收集任务（任务 6）============
grep -h "collect" \$LOGDIR/cxrS*_6.log | tail -30
ls -lh results/$BATCH_ID/_infer/test_probs_clean.npz

============ 集成任务（任务 7）============
ls -lh results/$BATCH_ID/_ensemble/
grep -h "候选成员" \$LOGDIR/cxrS*_7.log
grep -h "生成的提交文件" -A 4 \$LOGDIR/cxrS*_7.log

============ 回传 ============
for r in results/$BATCH_ID/[st]0*/; do
  n=\$(basename "\$r"); mkdir -p /tmp/packS/"\$n"
  cp "\$r"metrics.json "\$r"provenance.json "\$r"checkpoints.jsonl \\
     "\$r"val_pred.npz "\$r"train.log /tmp/packS/"\$n"/ 2>/dev/null
done
mkdir -p /tmp/packS/_ensemble /tmp/packS/_infer
cp results/$BATCH_ID/_ensemble/* /tmp/packS/_ensemble/ 2>/dev/null
cp results/$BATCH_ID/_ensemble/submission_*.csv /tmp/packS/ 2>/dev/null
cp results/$BATCH_ID/_infer/collect_meta.json /tmp/packS/_infer/ 2>/dev/null
tar czf /tmp/batchS_results.tar.gz -C /tmp/packS .
# epoch_*.pth / best.pth 走网盘，禁止 git add

============ 判据（按顺序看）============
  0) 白送的验收点：上一批最优子集 {i05,g04,k01,k04,m02} 就在这个池子里
     搜索结果**必须复现** 全体 0.8151 / 无PA 0.7681 / 273.6 MB。
     复现不出来 → 先查错（加载口径/成员顺序），别谈收获。
     上一批实测（官方 valid，全部来自 FEEDBACK_batch1105a）：
       i01 0.7987 / i03 0.7999 / i04 0.8010 / i05 0.8039
       g04 0.7981 / k01 0.7950 / k04 0.8016 / m02 0.8020

  1) SupCon 有没有用（老师方向 1）
     s01/s02/s03/s04 各自对照 **i01 = 0.7987**（同架构同种子，唯一变量是 supcon_*）
     · 有一个 ≥ 0.804 → 这条线成立，下一批只调那一支
     · 四个全在 0.794~0.804 → 和之前所有"表示侧"改动一样，收工，别再调
  2) e8 补训有没有用
     t01 对照 i01 = 0.7987（e6）；t02 对照 i05 = 0.8039（e6）
     依据：上一批 8 个 run 的最佳 epoch 全落在第 5–6 轮（i05/i07 是最后一个 epoch）
     · 都涨 → 全量数据 6 轮确实欠训，下一批统一 e8
     · 只涨一个 → 架构特性，别推广
  3) 集成有没有往前走
     全体 ≥ **0.8151**、无PA ≥ **0.7681** 才算真的前进（上一批搜到的最好，只是没出 CSV）
     只要过线就出 CSV，这就是这批的交付物

  ⚠️ 本批是官方 valid 口径，**不能**跟 fold-0 的数字比。
  ⚠️ 体积按 fp16 算（500MB 上限，最好的子集只用了 273.6MB，空间很宽）。
  ⚠️ 延迟必须实测 —— A100 上先按 mean ≤25ms 自检（×3.5 ≈ 88ms T4），再到 T4 复核。
  ⚠️ 提交前跑 tmp/validate_submission.py 过一遍（15 项）。
EOF
