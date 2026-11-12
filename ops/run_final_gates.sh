#!/usr/bin/env bash
# 定稿三关：78.06 那件在**默认命令**下必须 ≤100 ms、9 位一致、体积达标
#
# 背景（2026-11-12 深夜实测）：
#   朴素 eager      143.42 ms
#   手工 CUDA Graph  72.04 ms   max|Δp|=1.192e-07  超1e-3=0  逐类排序不同 0/10
#   torch.compile    77.83 ms   但 max|Δp|=1.483e-03、8/10 类排序变 ⇒ 复测条款不允许
# ⇒ 已经把 predict.py / cost.py 的 --accel 默认值改成 graph。
#   这一轮就是验证「主办方按附录 A 的默认命令跑，拿到的是 72 ms 且逐值一致」。
#
# 三关（全部用默认命令，不带任何后处理/加速参数）：
#   ① 体积：7 员并集 fp16 折算 ≤500 MiB（双口径打印）
#   ② 耗时：cost.py 官方口径 ≤100 ms
#   ③ 复现：cost.py 自动升级的全量复算，与 78.06 那件 csv 逐值比对，超 1e-6 元素必须为 0
#   ④ 附加：用默认命令重出一份，看它与线上那件的 4 位/6 位小数一致性
#
# 本轮不训练、不改权重、不提交任何东西。
# 用法：bash ops/run_final_gates.sh
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}"

TABLE="$REPO/ops/perclass_s04.json"
MO="$REPO/submit/model"
MO7="$REPO/submit/model_m7"
PICROOT="$HOME/zwork/pics100"
OUT="$HOME/zwork/final"
SUMMARY="$REPO/results/final_gates_summary.txt"
SHA_7806="2259c9e6e793ca56a594023f00588d925742eb938065234bbe6cb62a53c9a4fc"
mkdir -p "$OUT" "$REPO/results"
log() { echo "$*" | tee -a "$SUMMARY"; }

: > "$SUMMARY"
ACCEL_DEF=$(awk "/--accel/{print; exit}" "$REPO/submit/code/cost.py")
{
  echo "########## 定稿三关（默认命令）$(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "git HEAD: $(cd "$REPO" && git rev-parse HEAD 2>/dev/null)"
  echo "默认 accel：$ACCEL_DEF"
} >> "$SUMMARY"

# ---------- ① 建 7 员目录 + 放默认逐类表 ----------
log "===== ① 7 员目录 + 默认逐类表 ====="
CANDIRS=("$MO" "$REPO/submit/model_s04" "$REPO/submit/model_x4"
         "$REPO/submit/model_x5c" "$REPO/submit/model_m7" "$HOME/zwork/m8")
find_weight() {
  local rid="$1" d hit
  for d in "${CANDIRS[@]}"; do
    if [ -s "$d/$rid.pth" ]; then echo "$d/$rid.pth"; return 0; fi
  done
  hit=$(find "$REPO/submit" "$HOME/zwork" -maxdepth 3 -name "$rid.pth" -size +1M 2>/dev/null | head -1)
  if [ -n "$hit" ]; then echo "$hit"; return 0; fi
  return 1
}
"$CXR_PYTHON" - "$TABLE" > "$OUT/members7.txt" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
p = d.get("per_class_members") or d
for m in sorted({m for v in p.values() for m in v}):
    print(m)
PY
rm -rf "$MO7"; mkdir -p "$MO7"
while read -r rid; do
  src=$(find_weight "$rid") || src=""
  if [ -z "$src" ]; then log "  ❌ 找不到 $rid.pth"; exit 3; fi
  ln -sf "$src" "$MO7/$rid.pth"
done < "$OUT/members7.txt"
cp -f "$MO/norm_stats.json" "$MO7/" 2>/dev/null
# 关键：默认命令不带 --per-class-json 时会读 model/per_class_members.json
cp -f "$TABLE" "$MO7/per_class_members.json"
log "  ✅ $MO7 成员 $(ls -1 "$MO7"/*.pth 2>/dev/null | wc -l) 个 + per_class_members.json"

# ---------- ② 找 78.06 那件 ----------
log ""
log "===== ② 参照件 ====="
CSV=""
for c in $(find "$HOME/zwork" "$REPO/results" -name '*.csv' -size +400k 2>/dev/null | head -400); do
  [ -f "$c" ] || continue
  if [ "$(sha256sum "$c" | awk '{print $1}')" = "$SHA_7806" ]; then CSV="$c"; break; fi
done
if [ -n "$CSV" ]; then
  log "  ✅ $CSV"
else
  log "  ⚠️ 没找到 sha=$SHA_7806 的件，退出（这一轮必须以线上那件为参照）"
  exit 4
fi

# ---------- ③ 体积 ----------
log ""
log "===== ③ 关 1：体积（双口径）====="
"$CXR_PYTHON" - "$MO7" "$TABLE" > "$REPO/results/final_vol.log" 2>&1 <<'PY'
import json, sys
from pathlib import Path
import torch
mo, tj = Path(sys.argv[1]), sys.argv[2]
d = json.load(open(tj, encoding="utf-8"))
p = d.get("per_class_members") or d
tot = 0.0
for rid in sorted({m for v in p.values() for m in v}):
    st = torch.load(mo / f"{rid}.pth", map_location="cpu", weights_only=False)
    sd = st.get("model", st)
    n = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
    mb = n * 2 / 1e6
    tot += mb
    print(f"  {rid:<50} {mb:8.2f} MB / {mb*1e6/1024/1024:7.2f} MiB")
mib = tot * 1e6 / 1024 / 1024
print(f"  合计 {tot:.2f} MB（十进制） = {mib:.2f} MiB（1024 进制）")
print(f"VERDICT={'OK' if mib <= 500 else 'OVER'} MB={tot:.2f} MiB={mib:.2f}")
PY
sed 's/^/    /' "$REPO/results/final_vol.log" | tee -a "$SUMMARY"
grep -q "VERDICT=OK" "$REPO/results/final_vol.log" || { log "  ❌ 体积超 500 MiB"; exit 7; }
log "  ✅ 关 1 通过"

# ---------- ④ 关 2+3：默认命令跑耗时 + 全量复算 ----------
log ""
log "===== ④ 关 2+3：默认命令（不带任何参数）====="
log "  cost.py <78.06.csv> <data> pictures_100 pictures_5 --model-dir model_m7"
"$CXR_PYTHON" "$REPO/submit/code/cost.py" "$CSV" "$CXR_DATA" \
    "$PICROOT/pictures_100" "$PICROOT/pictures_5" \
    --model-dir "$MO7" > "$REPO/results/final_cost.log" 2>&1
RC=$?
log "  cost rc=$RC"
grep -E "精度|逐类成员表|accel|已捕获|第 [0-9] 轮|每图 3 轮|上限|\[PASS\]|\[OVER\]|最大绝对差|\[OK\]|\[FAIL\]|COST SUMMARY|自动改为全量" \
  "$REPO/results/final_cost.log" | tail -22 | sed 's/^/    /' | tee -a "$SUMMARY"
MEAN=$(grep -oE "每图 3 轮均值后再对 100 张平均 = [0-9]+\.[0-9]+" "$REPO/results/final_cost.log" \
       | tail -1 | grep -oE "[0-9]+\.[0-9]+")
if [ -z "${MEAN:-}" ]; then log "  ❌ 解析不出耗时"; exit 6; fi
if awk -v x="$MEAN" 'BEGIN{exit !(x <= 100)}'; then
  log "  ✅ 关 2 通过：默认命令 ${MEAN} ms ≤ 100 ms"
else
  log "  ❌ 关 2 失败：默认命令 ${MEAN} ms > 100 ms"; exit 6
fi
if grep -q "\[OK\] 与参考提交逐值一致" "$REPO/results/final_cost.log"; then
  log "  ✅ 关 3 通过：全量复算与 78.06 那件逐值一致"
else
  log "  ❌ 关 3 失败：复算与 78.06 不一致，见 results/final_cost.log"; exit 8
fi

# ---------- ⑤ 附加：默认命令重出件，比对 4 位/6 位小数 ----------
log ""
log "===== ⑤ 附加：默认命令重出件，与线上那件比小数位 ====="
NEW="$OUT/emit_default.csv"
"$CXR_PYTHON" "$REPO/submit/code/predict.py" --data-root "$CXR_DATA" \
    --model-dir "$MO7" --out "$NEW" > "$REPO/results/final_emit.log" 2>&1
if [ $? -ne 0 ]; then
  log "  ⚠️ 重出件失败（不影响前三关），见 results/final_emit.log"
else
  log "  重出件 sha256=$(sha256sum "$NEW" | awk '{print $1}')"
  "$CXR_PYTHON" - "$CSV" "$NEW" <<'PY' 2>&1 | tee -a "$SUMMARY"
import csv, sys
def load(p):
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
    return [(r["Study_id"], r["Predict_class"]) for r in rows], [float(r["Probability"]) for r in rows]
ka, va = load(sys.argv[1]); kb, vb = load(sys.argv[2])
print(f"  行数 {len(va)} vs {len(vb)}   键一致={ka == kb}")
if ka == kb:
    import numpy as np
    a = np.array(va); b = np.array(vb)
    d = np.abs(a - b)
    print(f"  最大绝对差 {d.max():.3e}")
    print(f"  4 位小数不一致 {int((np.round(a,4) != np.round(b,4)).sum())} / {len(a)}  ← 门槛3 看这个")
    print(f"  6 位小数不一致 {int((np.round(a,6) != np.round(b,6)).sum())} / {len(a)}  ← 仅供参考")
PY
fi

# ---------- ⑥ 结论 ----------
log ""
log "===== ⑥ 结论 ====="
log "  78.06 那件：默认命令 ${MEAN} ms，逐值一致，体积 485 MiB 级 ⇒ **认定得住的 78.06**"
log "  材料包挂这份 csv（不是 78.08，那份复算不出来）"
log ""
log "回传：results/final_gates_summary.txt + results/final_cost.log + final_vol.log + final_emit.log"
echo "汇总：$SUMMARY"
