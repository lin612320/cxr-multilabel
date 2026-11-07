#!/usr/bin/env bash
# 无人值守夜间批 —— 每个 run 相互独立，任何一个失败都只记一笔然后进下一个
#
# 用法：
#   bash ops/run_overnight.sh              # 按默认顺序全跑
#   bash ops/run_overnight.sh A B          # 只跑指定 tag
#   bash ops/run_overnight.sh --list       # 只列清单不跑
#
# 设计纪律（为什么这么写）：
#   1. **绝不 set -e**。任何一个 run 报错都必须继续，否则一整夜只买到一条 traceback。
#   2. 每个 run 前面做前置检查（config / cache 是否存在），缺了记 FAIL 就跳过，不进训练。
#   3. 每个 run 套 timeout，防止某个 run 卡死吃掉整夜。
#   4. 结果统一追加到 results/overnight_summary.txt，一行一个数，天亮了直接看这个文件。
#   5. 不提交任何东西、不改权重、不动成员表 —— 本批只产训练产物。
set -u

# ---------------- 环境（按 l2_paths.env 来，不硬编码 python 路径）----------------
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
if [ ! -f "$ENV_FILE" ]; then
  echo "[FATAL] 找不到 $ENV_FILE，无法取 CXR_PYTHON / CXR_DATA / CXR_SPLIT / CXR_CACHE_*" >&2
  exit 2
fi
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}" "${CXR_SPLIT:?}"

CACHE320="${CXR_CACHE_320:-$HOME/projects/cxr-cache/v1_320}"
CACHE384="${CXR_CACHE_384:-$HOME/projects/cxr-cache/v1_384}"

OUT_ROOT="$REPO/results"
SUMMARY="$OUT_ROOT/overnight_summary.txt"
mkdir -p "$OUT_ROOT"

# ---------------- 任务清单：tag|config|cache|超时(分钟)|说明 ----------------
TASKS=(
  "A|configs/aug_s_320_40ep.yaml|$CACHE320|200|强增强基线 ConvNeXt-S @320 40ep"
  "B|configs/aug_s_384_40ep.yaml|$CACHE384|240|强增强+分辨率 ConvNeXt-S @384 40ep"
  "C|configs/aug_b_320_40ep.yaml|$CACHE320|280|强增强+容量 ConvNeXt-Base @320 40ep"
  "D|configs/aug_s_320_40ep_supcon.yaml|$CACHE320|240|强增强+对比学习 SupCon"
  "E|configs/kd_student_convnext_t.yaml|$CACHE320|340|蒸馏学生 ConvNeXt-T @320 30ep"
)

list_tasks() {
  echo "tag  config                                      cache                         超时  说明"
  for t in "${TASKS[@]}"; do
    IFS='|' read -r tag cfg cache to desc <<< "$t"
    printf "%-4s %-43s %-28s %-5s %s\n" "$tag" "$cfg" "${cache##*/}" "${to}m" "$desc"
  done
}

if [ "${1:-}" = "--list" ]; then list_tasks; exit 0; fi

WANT=("$@")
wanted() {
  [ ${#WANT[@]} -eq 0 ] && return 0
  for w in "${WANT[@]}"; do [ "$w" = "$1" ] && return 0; done
  return 1
}

# ---------------- 单 run 执行器 ----------------
run_one() {
  local tag="$1" cfg="$2" cache="$3" tmo="$4" desc="$5"
  local cfgp="$REPO/$cfg"
  local out="$OUT_ROOT/$tag"
  local log="$OUT_ROOT/${tag}.log"

  echo "==================================================================" | tee -a "$SUMMARY"
  echo "[$tag] START $(date '+%F %T')  $desc" | tee -a "$SUMMARY"
  echo "        cfg=$cfg  cache=$cache" | tee -a "$SUMMARY"

  if [ ! -f "$cfgp" ]; then
    echo "[$tag] FAIL config 不存在：$cfgp（跳过，进入下一个）" | tee -a "$SUMMARY"
    return 0
  fi
  if [ ! -d "$cache" ]; then
    echo "[$tag] FAIL cache 不存在：$cache（跳过，进入下一个）" | tee -a "$SUMMARY"
    return 0
  fi

  mkdir -p "$out"
  local t0=$(date +%s)
  timeout "${tmo}m" "$CXR_PYTHON" "$REPO/src/train.py" \
      --config "$cfgp" --out "$out" --run-id "$tag" \
      --data-split "$CXR_SPLIT" --data-dir "$CXR_DATA" --cache-dir "$cache" \
      > "$log" 2>&1
  local rc=$?
  local dt=$(( $(date +%s) - t0 ))

  if [ $rc -ne 0 ]; then
    if [ $rc -eq 124 ]; then
      echo "[$tag] FAIL 超时 ${tmo}m（timeout 杀掉），进入下一个" | tee -a "$SUMMARY"
    else
      echo "[$tag] FAIL rc=$rc  墙钟=$((dt/60))m  进入下一个" | tee -a "$SUMMARY"
    fi
    echo "        --- 日志尾部 8 行 ---" | tee -a "$SUMMARY"
    tail -8 "$log" 2>/dev/null | sed 's/^/        /' | tee -a "$SUMMARY"
    return 0
  fi

  # 解析 metrics.json（字段名做容错）
  "$CXR_PYTHON" - "$out/metrics.json" "$tag" "$SUMMARY" "$((dt/60))" <<'PY'
import json, sys, math
mp, tag, summ, mins = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
try:
    d = json.load(open(mp, encoding="utf-8"))
except Exception as e:
    line = f"[{tag}] OK 但 metrics.json 读不出（{type(e).__name__}），去看 {mp}"
    print(line); open(summ, "a", encoding="utf-8").write(line + "\n"); sys.exit(0)

per = d.get("per_class_auc") or d.get("per_class") or d.get("per_class_aucs")
vals = []
if isinstance(per, dict):
    for i in range(1, 11):
        for k in (f"c{i}", f"C{i}", i, str(i)):
            if k in per:
                vals.append(float(per[k])); break
elif isinstance(per, list):
    vals = [float(x) for x in per]
macro9 = sum(vals[:9]) / 9 if len(vals) >= 9 else float("nan")
c6 = vals[5] if len(vals) > 5 else float("nan")
best = next((d[k] for k in ("best_epoch", "best_ep", "bestEpoch") if k in d), "?")
macr = next((d[k] for k in ("macro_auc", "macro", "valid_macro_auc") if k in d), float("nan"))
line = (f"[{tag}] OK  best_epoch={best}  墙钟={mins}m  "
        f"macro9={macro9:.6f}  c6={c6:.4f}  macro10={macr}  "
        f"per_class={[round(v, 4) for v in vals]}")
print(line)
open(summ, "a", encoding="utf-8").write(line + "\n")
PY
  echo "[$tag] END $(date '+%F %T')" | tee -a "$SUMMARY"
  return 0
}

# ---------------- 主循环 ----------------
{
  echo "########## 无人值守夜间批  $(date '+%F %T') ##########"
  echo "REPO=$REPO"
  echo "PY=$CXR_PYTHON"
  echo "DATA=$CXR_DATA"
  echo "SPLIT=$CXR_SPLIT"
  echo "CACHE320=$CACHE320"
  echo "CACHE384=$CACHE384"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "任务清单："; list_tasks
} >> "$SUMMARY" 2>&1

for t in "${TASKS[@]}"; do
  IFS='|' read -r tag cfg cache tmo desc <<< "$t"
  if wanted "$tag"; then
    run_one "$tag" "$cfg" "$cache" "$tmo" "$desc"
  fi
done

{
  echo "=================================================================="
  echo "########## 全部结束 $(date '+%F %T') ##########"
  echo "汇总（只列 OK / FAIL 行）："
  grep -E "^\[[A-Z]\] (OK|FAIL)" "$SUMMARY" | sed 's/^/  /'
} >> "$SUMMARY" 2>&1

echo "汇总文件：$SUMMARY"
