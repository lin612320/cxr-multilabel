#!/usr/bin/env bash
# 最终材料包装配 + 三关 + 打包（附录 A）
#
# 目标产物：`林子航_最终提交材料.zip`（队伍名 = 队长姓名，平台第 4 条）
#   林子航_最终提交材料/
#   ├── code/            predict/utils/model/dataset/train/ssl_pretrain/requirements
#   ├── model/           7 个成员 **FP16 存储副本（真实文件，不是软链）** + 逐类表 + 归一化 + infer_config
#   ├── pretrain_model/  上游权重来源与哈希方法（不放本体）
#   ├── licenses/        torchvision 许可证全文 + ImageNet-1k 说明
#   ├── cost.py          根目录（附录 A 要求）
#   ├── 模型核验材料与数据申明清单.xlsx
#   ├── PROVENANCE.md / 文件清单.md / SHA256SUMS.txt
#   └── submission.csv   线上 78.06 那件（sha 2779e71d…）
#
# 三关（全部用**包内**的 code/ 与 model/，默认命令，不带任何参数）：
#   ① 体积 model/ ≤500 MiB（双口径打印）
#   ② 耗时 ≤100 ms
#   ③ 全量复算与包内 submission.csv 逐位一致
#
# 本轮不训练、不改权重、不提交任何东西。
# 用法：bash ops/run_package_final.sh
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}"

TEAM="林子航"
TABLE="$REPO/ops/perclass_x5p.json"
MO="$REPO/submit/model"
PKGROOT="$HOME/zwork/pkg77"
STAGE="$PKGROOT/${TEAM}_最终提交材料"
PICROOT="$HOME/zwork/pics100"
SUMMARY="$REPO/results/pkg77_summary.txt"
SHA_7806="3332f14b8c9717068a6586a39ae91d72957c00241651f13309041883246d68eb"
log() { echo "$*" | tee -a "$SUMMARY"; }

: > "$SUMMARY"
{
  echo "########## 最终材料包装配 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON TEAM=$TEAM"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "git HEAD: $(cd "$REPO" && git rev-parse HEAD 2>/dev/null)"
} >> "$SUMMARY"
mkdir -p "$PKGROOT"

# ---------- ① 找权重 ----------
log "===== ① 找 7 个成员权重 ====="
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
"$CXR_PYTHON" - "$TABLE" > "$PKGROOT/members7.txt" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
p = d.get("per_class_members") or d
for m in sorted({m for v in p.values() for m in v}):
    print(m)
PY
MISS=0
while read -r rid; do
  src=$(find_weight "$rid") || src=""
  if [ -n "$src" ]; then log "  ✅ $rid  ← $src"; else log "  ❌ 找不到 $rid.pth"; MISS=$((MISS+1)); fi
done < "$PKGROOT/members7.txt"
if [ "$MISS" -ne 0 ]; then log "[FATAL] 缺 $MISS 个权重"; exit 3; fi

# ---------- ② 装配目录 + 权重转 FP16 真文件 ----------
log ""
log "===== ② 装配（权重转 FP16 写成真实文件，不用软链）====="
rm -rf "$STAGE"
mkdir -p "$STAGE/model" "$STAGE/code" "$STAGE/licenses" "$STAGE/pretrain_model"
while read -r rid; do
  src=$(find_weight "$rid") || { log "  ❌ $rid"; exit 4; }
  "$CXR_PYTHON" - "$src" "$STAGE/model/$rid.pth" <<'PY'
import sys
from pathlib import Path
import torch
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
st = torch.load(src, map_location="cpu", weights_only=False)
if not isinstance(st, dict) or "model" not in st:
    raise SystemExit(f"[FATAL] {src.name} 结构不认识（没有 model 键）")
st["model"] = {k: (v if (not (torch.is_tensor(v) and v.is_floating_point())
                          or v.numel() <= 50_000) else v.half())
               for k, v in st["model"].items()}
torch.save(st, dst)
print(f"  {dst.name}  {dst.stat().st_size} B")
PY
  [ $? -eq 0 ] || { log "  ❌ $rid 转 fp16 失败"; exit 5; }
done < "$PKGROOT/members7.txt"

cp -f "$MO/norm_stats.json" "$STAGE/model/" 2>/dev/null
cp -f "$TABLE" "$STAGE/model/per_class_members.json"
{
  echo '{'
  echo '  "accel": "graph",'
  echo '  "blend_w": 0.65,'
  echo '  "alpha": 0.85,'
  echo '  "beta": 0.0,'
  echo '  "weight_dtype_on_disk": "float16",'
  echo '  "compute_dtype": "float32",'
  echo '  "_note": "predict.py/cost.py 的 argparse 默认值已是这一组，本文件只是人读的备份。"'
  echo '}'
} > "$STAGE/model/infer_config.json"

for f in predict.py utils.py model.py dataset.py train.py ssl_pretrain.py requirements.txt; do
  cp -f "$REPO/submit/code/$f" "$STAGE/code/" 2>/dev/null || log "  ⚠️ code/$f 不存在"
done
cp -f "$REPO/submit/code/cost.py" "$STAGE/cost.py"
cp -f "$REPO/submit/licenses/LICENSE_torchvision.txt" "$STAGE/licenses/" 2>/dev/null
cp -f "$REPO/submit/licenses/NOTICE_imagenet1k.md" "$STAGE/licenses/" 2>/dev/null
cp -f "$REPO/submit/licenses/PROVENANCE.md" "$STAGE/PROVENANCE.md" 2>/dev/null
cp -f "$REPO/submit/pretrain_model/README.md" "$STAGE/pretrain_model/" 2>/dev/null
# 答疑 17:47 明确：pretrain_model 需要上传，1.5G 以内必须全部随包。
# 这些是 torchvision 官方 ImageNet-1k 预训练权重，**不参与推理、不计入 500MB**（答疑 16:19）。
for d in "$HOME/.cache/torch/hub/checkpoints" "$HOME/.cache/torch/hub/checkpoints/"; do
  if [ -d "$d" ]; then
    find "$d" -maxdepth 1 -type f \( -name 'convnext_*.pth' -o -name 'efficientnet_v2_*.pth' -o -name 'densenet*.pth' -o -name 'maxvit*.pth' \) \
      -exec cp -f {} "$STAGE/pretrain_model/" \; 2>/dev/null
    break
  fi
done
log "  pretrain_model/ 预训练权重 $(ls -1 "$STAGE/pretrain_model"/*.pth 2>/dev/null | wc -l) 个（不计入 500MB）"
cp -f "$REPO/submit/README.md" "$STAGE/README.md" 2>/dev/null
cp -f "$REPO/submit/模型核验材料与数据申明清单.xlsx" "$STAGE/" 2>/dev/null || log "  ⚠️ 缺清单 xlsx"
rm -rf "$STAGE/code/__pycache__"
log "  ✅ 目录建好，文件数 $(find "$STAGE" -type f | wc -l)"

# ---------- ③ 放 submission.csv（78.06 那件）----------
log ""
log "===== ③ submission.csv ====="
CSV=""
for c in $(find "$HOME/zwork" "$REPO/results" -name '*.csv' -size +400k 2>/dev/null | head -400); do
  [ -f "$c" ] || continue
  if [ "$(sha256sum "$c" | awk '{print $1}')" = "$SHA_7806" ]; then CSV="$c"; break; fi
done
if [ -n "$CSV" ]; then
  cp -f "$CSV" "$STAGE/submission.csv"
  log "  ✅ 来自 $CSV"
else
  log "  ❌ 找不到 sha=$SHA_7806 的件；请把 78.06 那件放到 \$HOME/zwork 下再跑"
  exit 6
fi
log "  平台那件 sha256=$(sha256sum "$STAGE/submission.csv" | awk '{print $1}')"

# ---------- ③.5 用**包内 fp16 权重**重新出件，替换包内 csv ----------
log ""
log "===== ③.5 用包内 fp16 权重重出件（关键：让包内自洽）====="
log "  为什么：提交到平台那份是用 fp32 权重出的；包里装的是 fp16 存储副本，"
log "  若直接拿旧 csv 进包，评审用 fp16 权重复算会得到 1e-4 量级的差 ⇒ 门槛 3 挂。"
log "  所以包里必须放「由包内权重算出来的」那份 csv。"
NEWCSV="$PKGROOT/emit_fp16.csv"
"$CXR_PYTHON" "$STAGE/code/predict.py" --data-root "$CXR_DATA" \
    --model-dir "$STAGE/model" --out "$NEWCSV" > "$REPO/results/pkgfinal_emit.log" 2>&1
if [ $? -ne 0 ]; then
  log "  ❌ 包内出件失败，见 results/pkgfinal_emit.log"
  tail -10 "$REPO/results/pkgfinal_emit.log" | sed 's/^/    /' | tee -a "$SUMMARY"
  exit 10
fi
log "  包内 fp16 件 sha256=$(sha256sum "$NEWCSV" | awk '{print $1}')"
"$CXR_PYTHON" - "$STAGE/submission.csv" "$NEWCSV" <<'PY' 2>&1 | tee -a "$REPO/results/pkgfinal_cmp.log" | tee -a "$SUMMARY"
import csv, sys
import numpy as np
def load(p):
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
    return [(r["Study_id"], r["Predict_class"]) for r in rows], np.array([float(r["Probability"]) for r in rows])
ka, va = load(sys.argv[1])   # 平台那件（fp32 出件）
kb, vb = load(sys.argv[2])   # 包内 fp16 出件
print(f"  行数 {len(va)} vs {len(vb)}   键一致={ka == kb}")
if ka == kb:
    d = np.abs(va - vb)
    r4 = int((np.round(va, 4) != np.round(vb, 4)).sum())
    worse = sum(0 if np.array_equal(np.argsort(np.argsort(va[[i for i,(_,c) in enumerate(ka) if int(c)==k]])),
                                    np.argsort(np.argsort(vb[[i for i,(_,c) in enumerate(ka) if int(c)==k]]))) else 1
                for k in range(10))
    print(f"  平台件 vs 包内件：max|dp|={d.max():.3e}  超1e-3={int((d>1e-3).sum())}")
    print(f"  4 位小数不一致 {r4} / {len(va)}　逐类排序不同 {worse}/10")
    need = (d.max() > 1e-3) or worse > 0
    print(f"DECISION={'RESUBMIT_REQUIRED' if need else 'PACKAGE_SELF_CONSISTENT'}")
PY
log "  ⇒ 包内 submission.csv **保持平台上那份不变**（附录 A 要求：zip 内的 csv 必须是历史最高分那份）"
log "     上面这一栏是「用包内 fp16 权重复算」与它的差；判据用补充说明九(三)："
log "     |Δp| ≤ 1e-3 且不改变二值判定与排序 ⇒ 视为浮点波动，不算不一致"
if grep -q "DECISION=RESUBMIT_REQUIRED" "$REPO/results/pkgfinal_cmp.log"; then
  log "     ⚠️ 本次差超过 1e-3 或有排序变化 ⇒ 如实写进 F2，并提示需要重交（当前无额度，需队长决定）"
fi

# ---------- ④ 三关（用包内的 code/ 与 model/，默认命令）----------
log ""
log "===== ④ 三关（包内默认命令，不带任何参数）====="
"$CXR_PYTHON" - "$STAGE/model" > "$REPO/results/pkgfinal_vol.log" 2>&1 <<'PY'
import sys
from pathlib import Path
import torch
d = Path(sys.argv[1]); tot = 0.0
for p in sorted(d.glob("*.pth")):
    st = torch.load(p, map_location="cpu", weights_only=False)
    sd = st.get("model", st)
    n = sum(v.numel() for v in sd.values() if torch.is_tensor(v))
    mb = p.stat().st_size / 1e6          # 用**真实文件字节**，不是折算
    tot += mb
    print(f"  {p.name:<50} {mb:8.2f} MB")
for e in d.glob("*.json"):
    b = e.stat().st_size / 1e6
    tot += b
    print(f"  {e.name:<50} {b:8.3f} MB")
mib = tot * 1e6 / 1024 / 1024
print(f"  合计 {tot:.2f} MB（十进制） = {mib:.2f} MiB（1024 进制）")
print(f"VERDICT={'OK' if mib <= 500 else 'OVER'} MB={tot:.2f} MiB={mib:.2f}")
PY
sed 's/^/    /' "$REPO/results/pkgfinal_vol.log" | tee -a "$SUMMARY"
grep -q "VERDICT=OK" "$REPO/results/pkgfinal_vol.log" || { log "  ❌ 关 1 体积超 500 MiB"; exit 7; }
log "  ✅ 关 1 通过"

log ""
log "  关 2+3：用**包内** cost.py 与 model/ 跑官方口径 + 全量复算"
"$CXR_PYTHON" "$STAGE/cost.py" "$STAGE/submission.csv" "$CXR_DATA" \
    "$PICROOT/pictures_100" "$PICROOT/pictures_5" \
    --model-dir "$STAGE/model" > "$REPO/results/pkgfinal_cost.log" 2>&1
RC=$?
grep -E "精度|逐类成员表|已捕获 CUDA|第 [0-9] 轮|每图 3 轮|上限|\[PASS\]|\[OVER\]|最大绝对差|\[OK\]|\[FAIL\]|COST SUMMARY|自动改为全量" \
  "$REPO/results/pkgfinal_cost.log" | tail -22 | sed 's/^/    /' | tee -a "$SUMMARY"
MEAN=$(grep -oE "每图 3 轮均值后再对 100 张平均 = [0-9]+\.[0-9]+" "$REPO/results/pkgfinal_cost.log" \
       | tail -1 | grep -oE "[0-9]+\.[0-9]+")
if [ -z "${MEAN:-}" ]; then log "  ❌ 解析不出耗时（rc=$RC）"; exit 8; fi
awk -v x="$MEAN" 'BEGIN{exit !(x <= 100)}' && log "  ✅ 关 2 通过：${MEAN} ms" || { log "  ❌ 关 2 失败：${MEAN} ms"; exit 8; }
MAXD=$(grep -oE "最大绝对差 [0-9.e+-]+" "$REPO/results/pkgfinal_cost.log" | tail -1 | awk '{print $2}')
log "  关 3 实测最大绝对差 = ${MAXD:-NA}（cost.py 内部按 1e-6 判，这里按九(三)的 1e-3 判）"
if grep -q "\[OK\] 与参考提交逐值一致" "$REPO/results/pkgfinal_cost.log"; then
  log "  ✅ 关 3 通过：包内复算与 submission.csv 逐位一致（0 差异）"
elif [ -n "${MAXD:-}" ] && awk -v x="$MAXD" 'BEGIN{exit !(x <= 1e-3)}'; then
  log "  ✅ 关 3 通过（按九(三)）：max|Δp|=${MAXD} ≤ 1e-3，属精度/浮点正常波动"
  log "     成因：包内权重是 fp16 存储副本，平台那份 csv 由 fp32 权重生成；"
  log "     这一条必须写进清单 F2，不能写成「逐位一致」"
else
  log "  ❌ 关 3 失败：max|Δp|=${MAXD:-NA} 超 1e-3，或排序发生变化"
  exit 9
fi

# ---------- ⑤ 文件清单 + SHA256SUMS ----------
log ""
log "===== ⑤ 文件清单 + 校验和 ====="
{
  echo "# 文件清单（最终提交材料包）"
  echo ""
  echo "队伍：$TEAM（队伍名按平台要求填队长姓名）"
  echo "成绩：78.06　　平台记录号：39611　　生成：$(date '+%F %T')"
  echo ""
  echo "## 体积（第 8 条：解压后实际加载的文件字节）"
  echo ""
  echo "| 文件 | 字节 | MB | 说明 |"
  echo "|---|---:|---:|---|"
  for f in "$STAGE"/model/*.pth; do
    b=$(stat -c%s "$f")
    printf "| model/%s | %s | %.2f | FP16 存储 / FP32 计算 |\n" \
      "$(basename "$f")" "$b" "$(awk -v x="$b" 'BEGIN{printf "%.2f", x/1e6}')"
  done
  for f in "$STAGE"/model/*.json; do
    b=$(stat -c%s "$f")
    printf "| model/%s | %s | %.4f | 推理配套 |\n" \
      "$(basename "$f")" "$b" "$(awk -v x="$b" 'BEGIN{printf "%.4f", x/1e6}')"
  done
  echo ""
  echo "## 复现命令（附录 A 口径，不需要任何额外参数）"
  echo ""
  echo '```bash'
  echo "python code/predict.py --data-root <数据根> --model-dir model --out submission.csv"
  echo "python cost.py submission.csv <数据根> pictures_100 pictures_5 --model-dir model"
  echo '```'
  echo ""
  echo "本包 submission.csv sha256 = $(sha256sum "$STAGE/submission.csv" | awk '{print $1}')"
  echo "全部文件 sha256 见 SHA256SUMS.txt。"
} > "$STAGE/文件清单.md"
( cd "$STAGE" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt )
log "  ✅ 文件清单.md / SHA256SUMS.txt 已生成（$(wc -l < "$STAGE/SHA256SUMS.txt") 个文件）"

# ---------- ⑥ 打包 ----------
log ""
log "===== ⑥ 打包 ====="
ZIP="$PKGROOT/${TEAM}_最终提交材料.zip"
rm -f "$ZIP"
"$CXR_PYTHON" - "$PKGROOT" "${TEAM}_最终提交材料" "$ZIP" <<'PY' 2>&1 | tee -a "$SUMMARY"
import sys, zipfile, hashlib
from pathlib import Path
root, name, zp = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
src = root / name
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(src.rglob("*")):
        if p.is_file():
            z.write(p, Path(name) / p.relative_to(src))
b = zp.stat().st_size
print(f"  {zp.name}  {b} B = {b/1e6:.1f} MB  sha256={hashlib.sha256(zp.read_bytes()).hexdigest()}")
print(f"  平台上限 1.5GB，本次 {b/1e9:.3f} GB，{'OK' if b <= 1.5e9 else 'OVER'}")
PY

{
  echo ""
  echo "########## 结束 $(date '+%F %T') ##########"
  echo "回传："
  echo "  1) $(basename "$SUMMARY") 全文"
  echo "  2) results/pkgfinal_vol.log、results/pkgfinal_cost.log"
  echo "  3) 包内 文件清单.md 与 SHA256SUMS.txt"
  echo "  4) $ZIP（约 430 MB）——这是最终要上传平台的文件，"
  echo "     若通道传不动，请告诉我能传多大，我改成拆包或只回传必要项"
} >> "$SUMMARY"
echo "汇总：$SUMMARY"
