#!/usr/bin/env bash
# 材料包装配 + 三关复验（官方附录 A 版）—— 2026-11-12
#
# 这一轮**不训练、不出新候选件、不提交任何 csv**，只做两件事：
#   ① 把交付件 X5P（线上 77.32，提交记录 37766）装配成附录 A 要求的目录结构；
#   ② 用装配后的目录本身跑一遍三关（体积 / 官方口径耗时 / 全量复现），拿到可核验证据。
#
# 为什么必须重做一遍体积：
#   规则第 8 条的口径是「解压后**实际加载的文件字节**」。项目长期用的是
#   「参数量 × 2 折算」的 fp16 估算值（406.34 MiB），而集群上 .pth 是 fp32 存的，
#   5 个成员真实磁盘字节 852.67 MB —— 超 500 MB 一倍。所以交付包里放 **fp16 存储副本**
#   （tensor 转 half 后重存，合计 426.33 MB），加载时 load_state_dict 自动升回 fp32 计算，
#   计算精度仍是 FP32（申报口径见清单 A6）。
#   本脚本自己判定：先量真实字节，再转 fp16，再用 fp16 权重重出一件与线上件逐值比对；
#   差异都在 4 位小数以下就沿用线上那件的 csv（不需要你判断，也不需要重新提交）。
#
# 用法：bash ops/run_package.sh
#       bash ops/run_package.sh --list     只打印计划，不跑
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}" "${CXR_SPLIT:?}"

TEAM="${TEAM_NAME:-队伍名}"
MO="$REPO/submit/model"                       # 集群上现存的 fp32 权重
TABLE="$REPO/ops/perclass_x5p.json"
PKGROOT="$HOME/zwork/pkg"
STAGE="$PKGROOT/${TEAM}_最终提交材料"
OUT="$HOME/zwork/pkgout"
PICROOT="$HOME/zwork/pics100"
SUMMARY="$REPO/results/package_summary.txt"
mkdir -p "$PKGROOT" "$OUT" "$REPO/results"

# 线上 77.32 那一件的字节指纹（提交记录 37766）+ 5 个成员的 fp32 指纹（MANIFEST 记录）
X5P_SHA="3332f14b8c9717068a6586a39ae91d72957c00241651f13309041883246d68eb"
M_K01="k01_convnext_t_320_e25_s7_full"
M_K04="k04_convnext_s_320_e25_s42_full"
M_M02="m02_convnext_t_ssl_320_e10_s42_full"
M_T02="t02_efficientnetv2s_full_e8_grouped_hflip_s7"
M_W02="w02_convnextbase_full_e10_grouped_hflip_s7"
MEMBERS=("$M_K01" "$M_K04" "$M_M02" "$M_T02" "$M_W02")
SHA_K01="31c94bae6887d06f15267ede402eb4e1868ae237027cf50a7855d2aec24a2040"
SHA_K04="c73e626ffc5605841fac35ee4b4967baa1068ef3e06e8c7c42258886b5cfc08f"
SHA_M02="c687f80b0feab25f0566e12c9810a5bbd53c34df97bc12811a5fa868f1d71044"
SHA_T02="320a264c1b86d6045aa6dcf24d77fb5f88e8c60a98baf88e30dffed57dd94597"
SHA_W02="4c5c90f8a8766258d89c5aa07bfdfbe522c38f42f98c08301c20d858733d84b8"
log() { echo "$*" | tee -a "$SUMMARY"; }

[ "${1:-}" = "--list" ] && {
  echo "目标目录：$STAGE"
  echo "成员：k01 k04 m02 t02 w02（fp32 真实字节 852.67 MB → fp16 副本 426.33 MB）"
  echo "顺序：体积门卫 → fp32 基线出件 → fp16 副本 → fp16 出件比对 → 装配 → 三关 → zip"
  echo "预计 40~55 分钟，不训练、不提交任何 csv"
  echo "另有：bash ops/run_package.sh --assemble-only   文档改动后只重装配+重打包（约 12 分钟）"
  exit 0
}

# --assemble-only：文档（README / PROVENANCE / 清单 xlsx）改完后只重做 ⑤⑥⑦，
# 不重新出件（出件结果已落在 $OUT 里）。用于「git pull 完再打一次包」。
ASSEMBLE_ONLY=0
[ "${1:-}" = "--assemble-only" ] && ASSEMBLE_ONLY=1

: > "$SUMMARY"
{
  echo "########## 材料包装配 $(date '+%F %T') ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON TEAM=$TEAM"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
  echo "git HEAD: $(cd "$REPO" && git rev-parse HEAD 2>/dev/null)"
} >> "$SUMMARY"

# ---------- ① 体积门卫：真实字节 ----------
if [ $ASSEMBLE_ONLY -eq 0 ]; then
log "===== ① 体积门卫（真实磁盘字节，不是折算值）====="
TOT_FP32=0
for m in "${MEMBERS[@]}"; do
  p="$MO/$m.pth"
  if [ ! -s "$p" ]; then
    log "  ❌ 缺权重 $p"
    log "[FATAL] 缺权重，停止"
    exit 3
  fi
  b=$(stat -c%s "$p")
  TOT_FP32=$((TOT_FP32 + b))
  log "  $m  ${b} B  $(awk -v x="$b" 'BEGIN{printf "%.2f", x/1e6}') MB  sha256=$(sha256sum "$p" | awk '{print $1}')"
done
log "  fp32 合计 ${TOT_FP32} B = $(awk -v t="$TOT_FP32" 'BEGIN{printf "%.2f", t/1e6}') MB"
log "  ⇒ > 500 MB，所以交付包放 fp16 存储副本（见 ③）"

log ""
log "成员 sha256 与 MANIFEST 记录逐条核对（DIFF 不阻断，但会让 ② 的字节指纹对不上）："
for pair in "$M_K01=$SHA_K01" "$M_K04=$SHA_K04" "$M_M02=$SHA_M02" "$M_T02=$SHA_T02" "$M_W02=$SHA_W02"; do
  m="${pair%%=*}"; want="${pair#*=}"
  got=$(sha256sum "$MO/$m.pth" | awk '{print $1}')
  if [ "$got" = "$want" ]; then
    log "  ✅ $m"
  else
    log "  ⚠️  $m sha256 与 MANIFEST 不同 got=$got want=$want"
  fi
done

# ---------- 计时图 ----------
if [ ! -d "$PICROOT/pictures_100" ] || [ "$(ls -1 "$PICROOT/pictures_100" 2>/dev/null | wc -l)" -lt 100 ]; then
  log ""
  log "===== 准备 100+5 张计时图 ====="
  mkdir -p "$PICROOT/pictures_100" "$PICROOT/pictures_5"
  "$CXR_PYTHON" - "$CXR_DATA" "$PICROOT" <<'PY'
import sys, shutil
from pathlib import Path
data, root = Path(sys.argv[1]), Path(sys.argv[2])
imgs = []
for d in (data / "test", data / "cxr_first", data):
    if d.is_dir():
        imgs = [p for p in sorted(d.rglob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if len(imgs) >= 105:
            break
print(f"找到 {len(imgs)} 张")
for i, p in enumerate(imgs[:105]):
    shutil.copy2(p, root / ("pictures_5" if i < 5 else "pictures_100") / p.name)
PY
fi

# ---------- ② fp32 基线出件（= 线上 77.32 那件）----------
log ""
log "===== ② fp32 基线出件（用集群现有权重，逐字节对标线上 77.32）====="
BASE="$OUT/emit_fp32.csv"
"$CXR_PYTHON" "$REPO/submit/code/predict.py" \
    --data-root "$CXR_DATA" --model-dir "$MO" --per-class-json "$TABLE" \
    --blend-w 0.65 --alpha 0.85 --out "$BASE" > "$REPO/results/pkg_emit_fp32.log" 2>&1
if [ $? -ne 0 ]; then
  log "  ❌ fp32 出件 FAIL，见 results/pkg_emit_fp32.log"
  tail -12 "$REPO/results/pkg_emit_fp32.log" | sed 's/^/    /' | tee -a "$SUMMARY"
  log "[FATAL] 基线出件失败，不装配"
  exit 5
fi
SHA_BASE=$(sha256sum "$BASE" | awk '{print $1}')
if [ "$SHA_BASE" = "$X5P_SHA" ]; then
  log "  ✅ emit_fp32.csv sha256 = $SHA_BASE"
  log "     == 线上 77.32 那件（逐字节一致，这是材料包最硬的复现证据）"
else
  log "  ⚠️ emit_fp32.csv sha256 = $SHA_BASE ≠ 线上件 $X5P_SHA"
  log "     说明集群权重/配置与那次提交不是同一份；以本件为准继续，报告里会标出来"
fi

# ---------- ③ fp16 存储副本 ----------
log ""
log "===== ③ fp16 存储副本（体积口径修正）====="
mkdir -p "$STAGE/model" "$STAGE/code" "$STAGE/licenses" "$STAGE/pretrain_model"
"$CXR_PYTHON" - "$MO" "$STAGE/model" "${MEMBERS[@]}" > "$REPO/results/pkg_fp16conv.log" 2>&1 <<'PY'
import sys
from pathlib import Path
import torch
src, dst, names = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
tot = 0
for n in names:
    st = torch.load(src / f"{n}.pth", map_location="cpu", weights_only=False)
    if not isinstance(st, dict) or "model" not in st:
        raise SystemExit(f"[FATAL] {n}.pth 结构不认识（没有 model 键）")
    st["model"] = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
                   for k, v in st["model"].items()}
    out = dst / f"{n}.pth"
    torch.save(st, out)
    b = out.stat().st_size
    tot += b
    print(f"  {n}  {b} B = {b/1e6:.2f} MB")
print(f"  fp16 合计 {tot} B = {tot/1e6:.2f} MB   {'<=500 OK' if tot/1e6 <= 500 else '>500 OVER'}")
if tot / 1e6 > 500:
    raise SystemExit("[FATAL] fp16 后仍超 500 MB，必须减成员")
PY
RC=$?
sed 's/^/    /' "$REPO/results/pkg_fp16conv.log" | tee -a "$SUMMARY"
if [ $RC -ne 0 ]; then
  log "[FATAL] fp16 化失败（见上）"
  exit 6
fi

cp -f "$MO/norm_stats.json" "$STAGE/model/" 2>/dev/null
cp -f "$TABLE" "$STAGE/model/per_class_members.json"
{
  echo '{'
  echo '  "blend_w": 0.65,'
  echo '  "alpha": 0.85,'
  echo '  "beta": 0.0,'
  echo '  "weight_dtype_on_disk": "float16",'
  echo '  "compute_dtype": "float32",'
  echo '  "_note": "cost.py/predict.py 的 argparse 默认值已是这一组；本文件只是人读的备份。"'
  echo '}'
} > "$STAGE/model/infer_config.json"

# ---------- ④ fp16 出件 + 与 fp32 逐值比对 ----------
log ""
log "===== ④ fp16 权重重出件，并与 fp32 件逐值比对 ====="
FP16CSV="$OUT/emit_fp16.csv"
"$CXR_PYTHON" "$REPO/submit/code/predict.py" \
    --data-root "$CXR_DATA" --model-dir "$STAGE/model" --out "$FP16CSV" \
    > "$REPO/results/pkg_emit_fp16.log" 2>&1
if [ $? -ne 0 ]; then
  log "  ❌ fp16 出件 FAIL，见 results/pkg_emit_fp16.log"
  tail -12 "$REPO/results/pkg_emit_fp16.log" | sed 's/^/    /' | tee -a "$SUMMARY"
  exit 7
fi
"$CXR_PYTHON" - "$BASE" "$FP16CSV" > "$REPO/results/pkg_cmp.log" 2>&1 <<'PY'
import csv, sys, hashlib
from pathlib import Path
import numpy as np
a_p, b_p = sys.argv[1], sys.argv[2]

def load(p):
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))
    key = [(r["Study_id"], r["Predict_class"]) for r in rows]
    v = np.array([float(r["Probability"]) for r in rows], dtype=np.float64)
    return key, v, hashlib.sha256(Path(p).read_bytes()).hexdigest()

ka, va, sha_a = load(a_p)
kb, vb, sha_b = load(b_p)
if ka != kb:
    raise SystemExit(f"[FATAL] 两件行序/键不一致 {len(ka)} vs {len(kb)}")
d = np.abs(va - vb)
r4 = int((np.round(va, 4) != np.round(vb, 4)).sum())
print(f"  行数 {len(va)}")
print(f"  fp32 sha256={sha_a}")
print(f"  fp16 sha256={sha_b}")
print(f"  fp16 vs fp32 最大绝对差 {d.max():.3e}   超 1e-3 元素 {int((d > 1e-3).sum())}")
print(f"  4 位小数不一致元素 {r4} / {len(va)}")
worse = 0
for c in range(10):
    idx = [i for i, (_, pc) in enumerate(ka) if int(pc) == c]
    if len(idx) < 2:
        continue
    if not np.array_equal(np.argsort(np.argsort(va[idx])), np.argsort(np.argsort(vb[idx]))):
        worse += 1
print(f"  逐类排序与 fp32 不同的类数 {worse} / 10")
print("DECISION=" + ("KEEP_FP32_CSV" if (d.max() <= 5e-5 and r4 == 0) else "USE_FP16_CSV"))
PY
RC=$?
sed 's/^/    /' "$REPO/results/pkg_cmp.log" | tee -a "$SUMMARY"
if [ $RC -ne 0 ] || ! grep -q "^DECISION=" "$REPO/results/pkg_cmp.log"; then
  log "[FATAL] 比对未得出判定，停止"
  exit 8
fi
if grep -q "^DECISION=KEEP_FP32_CSV" "$REPO/results/pkg_cmp.log"; then
  SUB_CSV="$BASE"
  log "  ⇒ 差异都在 4 位小数以下 ⇒ 沿用手上那份 csv（sha 不变，**不需要重新提交**）"
else
  SUB_CSV="$FP16CSV"
  log "  ⚠️ 差异超过 4 位小数 ⇒ 交付 csv 用 fp16 版（**需要重新提交一次**）"
fi
cp -f "$SUB_CSV" "$STAGE/submission.csv"
else
  log "===== 跳过 ①–④（--assemble-only：沿用已出件的 csv 与 fp16 权重）====="
  if [ ! -s "$STAGE/submission.csv" ]; then
    log "[FATAL] $STAGE/submission.csv 不存在 —— 先跑一次完整的 bash ops/run_package.sh"
    exit 4
  fi
  log "  沿用 $(sha256sum "$STAGE/submission.csv" | awk '{print $1}')  ($STAGE/submission.csv)"
fi

# ---------- ⑤ 装配 ----------
log ""
log "===== ⑤ 装配目录 ====="
for f in predict.py utils.py model.py dataset.py train.py ssl_pretrain.py requirements.txt; do
  cp -f "$REPO/submit/code/$f" "$STAGE/code/" 2>/dev/null || log "  ⚠️ code/$f 不存在，跳过"
done
cp -f "$REPO/submit/code/cost.py" "$STAGE/cost.py"          # 附录 A：cost.py 在根目录
cp -f "$REPO/submit/licenses/"*.txt "$STAGE/licenses/" 2>/dev/null
cp -f "$REPO/submit/licenses/PROVENANCE.md" "$STAGE/" 2>/dev/null
cp -f "$REPO/submit/licenses/NOTICE_imagenet1k.md" "$STAGE/licenses/" 2>/dev/null
cp -f "$REPO/submit/pretrain_model/README.md" "$STAGE/pretrain_model/" 2>/dev/null
cp -f "$REPO/submit/README.md" "$STAGE/README.md" 2>/dev/null
cp -f "$REPO/submit/模型核验材料与数据申明清单.xlsx" "$STAGE/" 2>/dev/null
rm -rf "$STAGE/code/__pycache__"

{
  echo "# 文件清单（交付材料包）"
  echo ""
  echo "队伍：$TEAM　　生成：$(date '+%F %T')"
  echo ""
  echo "## 体积（规则第 8 条：解压后实际加载的文件字节）"
  echo ""
  echo "| 文件 | 字节 | MB | 精度 |"
  echo "|---|---:|---:|---|"
  for m in "${MEMBERS[@]}"; do
    f="$STAGE/model/$m.pth"
    b=$(stat -c%s "$f")
    printf "| model/%s.pth | %s | %.2f | FP16 存储 / FP32 计算 |\n" \
      "$m" "$b" "$(awk -v x="$b" 'BEGIN{printf "%.2f", x/1e6}')"
  done
  echo ""
  echo "## 复现命令（附录 A 口径，不需要任何额外参数）"
  echo ""
  echo '```bash'
  echo "python code/predict.py --data-root <数据根> --model-dir model --out submission.csv"
  echo "python cost.py submission.csv <数据根> pictures_100 pictures_5 --model-dir model"
  echo '```'
  echo ""
  echo "全部文件的 sha256 见 SHA256SUMS.txt。"
} > "$STAGE/文件清单.md"

( cd "$STAGE" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt )
log "  目录 $STAGE   文件数 $(cd "$STAGE" && find . -type f | wc -l)"
log "  model/ 合计 $(du -sb "$STAGE/model" | awk '{printf "%.2f", $1/1e6}') MB"

# ---------- ⑥ 三关：用装配后的目录跑 ----------
log ""
log "===== ⑥ 三关复验（全部用装配后的目录，不带任何后处理开关）====="
log "[关 1] 体积"
VOLM=$(du -sb "$STAGE/model" | awk '{print $1}')
VOLMB=$(awk -v x="$VOLM" 'BEGIN{printf "%.2f", x/1e6}')
if awk -v x="$VOLMB" 'BEGIN{exit !(x <= 500)}'; then
  log "  ✅ 实际加载的权重+配套 = $VOLMB MB ≤ 500 MB"
else
  log "  ❌ 实际加载的权重+配套 = $VOLMB MB > 500 MB"
  exit 9
fi

log "[关 2+3] 官方口径耗时 + 全量复现"
log "  命令：cost.py submission.csv <data> pictures_100 pictures_5 --model-dir model"
"$CXR_PYTHON" "$STAGE/cost.py" "$STAGE/submission.csv" "$CXR_DATA" \
    "$PICROOT/pictures_100" "$PICROOT/pictures_5" \
    --model-dir "$STAGE/model" > "$REPO/results/pkg_cost.log" 2>&1
RC=$?
log "  cost rc=$RC"
grep -E "精度|逐类成员表|第 [0-9] 轮|每图 3 轮|上限|\[PASS\]|\[OVER\]|最大绝对差|\[OK\]|\[FAIL\]|COST SUMMARY|自动改为全量" \
  "$REPO/results/pkg_cost.log" | tail -18 | sed 's/^/    /' | tee -a "$SUMMARY"

log ""
log "[冒烟] 默认命令（不带 --per-class-json / --blend-w / --alpha）能否复现前 30 个 study"
"$CXR_PYTHON" "$REPO/submit/code/predict.py" --data-root "$CXR_DATA" \
    --model-dir "$STAGE/model" --out "$OUT/emit_default30.csv" --limit-studies 30 \
    > "$REPO/results/pkg_default30.log" 2>&1
if [ $? -ne 0 ]; then
  log "  ❌ 默认命令冒烟 FAIL，见 results/pkg_default30.log"
  tail -10 "$REPO/results/pkg_default30.log" | sed 's/^/    /' | tee -a "$SUMMARY"
else
  "$CXR_PYTHON" - "$OUT/emit_default30.csv" "$STAGE/submission.csv" <<'PY' 2>&1 | tee -a "$SUMMARY"
import csv, sys
a = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8-sig")))
b = list(csv.DictReader(open(sys.argv[2], newline="", encoding="utf-8-sig")))
ks = {r["Study_id"] for r in a}
bb = {(r["Study_id"], r["Predict_class"]): round(float(r["Probability"]), 6) for r in b}
bad = sum(1 for r in a if bb.get((r["Study_id"], r["Predict_class"]))
          != round(float(r["Probability"]), 6))
print(f"  默认命令 {len(a)} 行 / {len(ks)} study，与交付 csv 不同值 {bad} 行 {'OK' if bad == 0 else 'FAIL'}")
PY
fi

# ---------- ⑧ 附录 A5 素材：预训练权重实测 sha256 ----------
log ""
log "===== ⑧ 附录 A5 素材（预训练权重实测哈希与成员内嵌配置）====="
{
  echo "########## 预训练权重实测（A5）##########"
  for d in "$HOME/.cache/torch/hub/checkpoints" /root/.cache/torch/hub/checkpoints; do
    if [ -d "$d" ]; then
      echo "--- $d"
      find "$d" -maxdepth 1 -type f \( -name '*.pth' -o -name '*.pt' -o -name '*.bin' \) \
        -printf '%f\t%s\t' -exec sha256sum {} \; 2>/dev/null \
        | awk '{print $1"\t"$2"\t"$3}'
      break
    fi
  done
  echo ""
  echo "########## 5 个成员 checkpoint 内嵌配置（写清单用）##########"
} > "$REPO/results/pkg_pretrain_hashes.txt" 2>&1
"$CXR_PYTHON" - "$STAGE/model" "${MEMBERS[@]}" >> "$REPO/results/pkg_pretrain_hashes.txt" 2>&1 <<'PY'
import sys, json
from pathlib import Path
import torch
d, names = Path(sys.argv[1]), sys.argv[2:]
for n in names:
    st = torch.load(d / f"{n}.pth", map_location="cpu", weights_only=False)
    cfg = st.get("config") or {}
    keep = {k: cfg.get(k) for k in
            ("model", "size", "init_from", "pretrained", "epochs", "seed",
             "valid_official", "resume", "sched", "lr") if k in cfg}
    print(f"--- {n}")
    print(f"    model_name={st.get('model_name')}  size={st.get('size')}  "
          f"epoch={st.get('epoch')}  val_macro_auc={st.get('macro_auc')}")
    print(f"    config={json.dumps(keep, ensure_ascii=False)}")
PY
grep -E "convnext|efficientnet|maxvit|swin|densenet|resnet" "$REPO/results/pkg_pretrain_hashes.txt" \
  2>/dev/null | head -20 | sed 's/^/    /' | tee -a "$SUMMARY"

# ---------- ⑦ 打包 ----------
log ""
log "===== ⑦ 打包 ====="
ZIP="$OUT/${TEAM}_最终提交材料.zip"
rm -f "$ZIP"
"$CXR_PYTHON" - "$PKGROOT" "${TEAM}_最终提交材料" "$ZIP" <<'PY' 2>&1 | tee -a "$SUMMARY"
import sys, shutil, zipfile, hashlib
from pathlib import Path
root, name, zip_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
src = root / name
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(src.rglob("*")):
        if p.is_file():
            z.write(p, Path(name) / p.relative_to(src))
b = zip_path.stat().st_size
print(f"  {zip_path.name}  {b} B = {b/1e6:.1f} MB  sha256={hashlib.sha256(zip_path.read_bytes()).hexdigest()}")
PY

{
  echo ""
  echo "########## 结束 $(date '+%F %T') ##########"
  echo "回传清单："
  echo "  1) $SUMMARY 全文"
  echo "  2) $OUT/emit_fp32.csv 与 $OUT/emit_fp16.csv（各约 0.5 MB）"
  echo "  3) results/pkg_emit_fp32.log / pkg_fp16conv.log / pkg_emit_fp16.log / pkg_cmp.log / pkg_cost.log / pkg_default30.log"
  echo "  4) $STAGE/SHA256SUMS.txt 与 $STAGE/文件清单.md"
  echo "  5) $ZIP（约 430 MB；传不动就先只回传 1-4，zip 留在集群等下一步指令）"
} >> "$SUMMARY"
echo "汇总：$SUMMARY"
