#!/bin/bash
# batch_20261124_p —— 建 v1_224 缓存 + MaxViT-T @224 全量训练 + 新成员结算
#
# ⏱ **实际 ≥1 小时**：
#    任务 1 建 v1_224 缓存（33,984 张图解码+缩放+落盘）20–40 分钟
#    任务 2 MaxViT-T @224 e6 全量训练 45–70 分钟
#    任务 3/4 采概率 + 逐类结算 10–15 分钟
#    合计 75–125 分钟。sbatch 时限 2:40:00。
#
# ============================ 上一批为什么又崩 ============================
#
# b1124o：缓存门卫**通过了**（说明 CXR_CACHE_320 的路径修对了 ✅），
# 但训练在 MaxViT 内部崩：
#     RuntimeError: shape '[32, 64, 11, 7, 11, 7]' is invalid for input of size 13107200
#     torchvision/models/maxvit.py:246   x.reshape(B, C, H//P, P, W//P, P)
# 根因是**架构硬约束**，不是配置错：
#     MaxViT stem 4× 下采样 + window=7 ⇒ 要求 size/4 能被 7 整除
#     320/4 = 80，80 % 7 = 3 ⇒ 崩
#     224/4 = 56，56 % 7 = 8 ⇒ 整除（这是 torchvision 官方默认尺寸）
# 所以这一批给 MaxViT 单独建一份 **v1_224** 缓存。不改输入尺寸去凑，
# 那会破坏与其它成员的口径一致性。
#
# ============================ 体积与合规 ============================
#   现部署 7 成员合计 420,520,058 B（w02 用 int8）
#   maxvit_t 29.96M 参数：int8 ≈ 30 MB ⇒ 合计 ≈ 450 MB，在 500MB 内 ✅
#   fp32 是 120 MB ⇒ 540 MB，超限 ❌  ⇒ 这一位**必须 int8** 才能进集成
#   torchvision maxvit_t 权重 = ImageNet-1k / BSD，非医学、非 NC、非 gated ✅（第 1 条）
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=2:40:00 \
#     --wrap="bash experiments/batch_20261124_p/run_maxvit224.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_CACHE=$HOME/projects/cxr-cache
export CXR_CACHE_224=$HOME/projects/cxr-cache/v1_224
export CXR_SPLIT=/home/scc/pb24010438/projects/cxr-splits/cv5.json
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_p
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/train" "$OUT/_probs" "$OUT/emit"

PERCLASS=ops/perclass_w02.json
VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
BASE_CSV="11.03作业/提交_20261104/submission.csv"       # 线上 77.90
BASE_SHA_LF=20fb29f4005eb385fbaa4c844fd1001f648966b1a42f85ff3006bcb4d48e023b
CFG=experiments/batch_20261124_p/configs/s03_maxvit224_full_e6_grouped_hflip_s7.yaml
RUN=s03_maxvit224_full_e6_grouped_hflip_s7

ts () { date '+%H:%M:%S'; }

echo "===== b1124p v1_224 CACHE + MaxViT-T@224 TRAIN ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置门卫 ====="
for f in src/train.py scripts/make_cache.py "$CFG" "$PERCLASS" "$VALID_LABELS" "$BASE_CSV"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
grep -qF 'size: 224' "$CFG" || { echo "[FAIL] 配置里没有 size: 224"; exit 4; }
echo "  [OK] 配置 size=224 / model=$(grep -m1 '^model:' "$CFG" | awk '{print $2}')"
[ -f "$CXR_CACHE/v1_320/meta.json" ] || { echo "[FAIL] 连 320 缓存都没有，环境不对"; exit 4; }
echo "  [OK] v1_320 在（本批不动它）"

if [ -f splits/cv5.json ]; then SPLIT=splits/cv5.json; else SPLIT=$CXR_SPLIT; fi
[ -s "$SPLIT" ] || { echo "[FAIL] 找不到 split 文件"; exit 4; }
echo "  [OK] split = $SPLIT"

B_SHA=$("$CXR_PYTHON" - "$BASE_CSV" <<'PY'
import hashlib, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
print(hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest())
PY
)
[ "$B_SHA" = "$BASE_SHA_LF" ] || { echo "[FAIL] 底座 sha 不符：$B_SHA"; exit 4; }
echo "  [OK] 底座 sha(LF)=${B_SHA:0:16}…（线上 77.90）"

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：建 v1_224 缓存（20–40 分钟）====="
echo "  开始 $(ts)"
if [ -f "$CXR_CACHE_224/meta.json" ]; then
  echo "  [OK] v1_224 已存在，跳过建缓存"
else
  "$CXR_PYTHON" scripts/make_cache.py \
    --data "$CXR_DATA" --out "$CXR_CACHE_224" --size 224 2>&1 | tee "$LOGS/make_cache_224.log"
  RC=${PIPESTATUS[0]}
  echo "  make_cache rc=$RC 结束 $(ts)"
  [ "$RC" -eq 0 ] || { echo "[FAIL] 建缓存失败，把上面日志整段回传"; exit 4; }
fi
"$CXR_PYTHON" ops/check_cache.py "$CXR_CACHE_224" --expect-size 224 2>&1 | tee "$LOGS/check_cache_224.log"
RC=${PIPESTATUS[0]}
[ "$RC" -eq 0 ] || { echo "[FAIL] v1_224 校验没过"; exit 4; }
echo "  [OK] v1_224 校验通过 $(ts)"

# ================================================================ 任务 2
echo ""
echo "  ##########  任务 2 是时长主体：MaxViT-T @224 全量训练  ##########"
echo "===== 任务 2：MaxViT-T @224 e6 全量训练（30,344 图）====="
echo "  ⏱ 预计 45–70 分钟。开始 $(ts)"
"$CXR_PYTHON" src/train.py --config "$CFG" --out "$OUT/train/$RUN" \
  --run-id "$RUN" --data-split "$SPLIT" > "$LOGS/train_$RUN.log" 2>&1
RC=$?
echo "  train rc=$RC 结束 $(ts)"
if [ "$RC" -ne 0 ] || [ ! -s "$OUT/train/$RUN/best.pth" ]; then
  echo "  [FAIL] 训练没成功。下面 40 行（回传这段就够）："
  tail -40 "$LOGS/train_$RUN.log"
  echo "===== b1124p ABORTED $(date '+%F %T') ====="
  exit 4
fi
echo "  [OK] best.pth $(du -h "$OUT/train/$RUN/best.pth" | cut -f1)"

"$CXR_PYTHON" - "$OUT/train/$RUN/metrics.json" "$LOGS/epoch_time.log" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception as exc:
    print("读 metrics.json 失败:", exc); raise SystemExit(0)
print("metrics.json 键:", list(d.keys())[:25])
print("macro_auc:", d.get("macro_auc"))
with open(sys.argv[2], "w", encoding="utf-8") as f:
    f.write(f"macro_auc={d.get('macro_auc')}\n")
    for k in ("epoch_seconds", "epoch_times", "seconds_per_epoch"):
        if k in d:
            print(f"{k} = {d[k]}")
            f.write(f"{k}={d[k]}\n")
PY
cat "$LOGS/epoch_time.log" 2>/dev/null

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：采 valid / test 图级概率（新成员）====="
echo "  开始 $(ts)"
for S in valid test; do
  "$CXR_PYTHON" scripts/collect_member_probs.py \
    --run-ids "$RUN" --split "$S" \
    --data-dir "$CXR_DATA" --cache-root "$CXR_CACHE" \
    --results-root "$OUT/train" \
    --batch-size 64 --workers 4 --save-image-level \
    --out "$OUT/_probs/${S}_maxvit224_img.npz" 2>&1 | tee "$LOGS/collect_$S.log"
  echo "  $S rc=${PIPESTATUS[0]} $(ts)"
done

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：新成员能不能进集成（逐类换/加实测）====="
echo "  开始 $(ts)"
if [ -s "$OUT/_probs/valid_maxvit224_img.npz" ]; then
  "$CXR_PYTHON" ops/agg_diagnose.py \
    --npz "$OUT/_probs/valid_maxvit224_img.npz" \
    --labels-csv "$VALID_LABELS" \
    --per-class-json "$PERCLASS" \
    --member-class-table --per-class-sweep --sweep-bootstrap 400 \
    --sweep-min-gain 0.0 \
    --out "$OUT/new_member_report.json" 2>&1 | tee "$LOGS/new_member.log"
  echo "  agg_diagnose rc=${PIPESTATUS[0]} 结束 $(ts)"
else
  echo "  [SKIP] 没采到新成员概率"
fi

# ================================================================ 任务 5
{
  echo "# batch_20261124_p —— v1_224 缓存 + MaxViT-T@224 训练"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 前情"
  echo "  b1124o：缓存门卫通过，但 MaxViT 在 @320 崩 —— size/4 必须被 window=7 整除，"
  echo "  320/4=80 不整除，224/4=56 整除。改为单独建 v1_224 缓存。"
  echo ""
  echo "## 训练"
  tail -25 "$LOGS/train_$RUN.log"
  echo ""
  echo "## 单 epoch 时间"
  cat "$LOGS/epoch_time.log" 2>/dev/null || echo "(未采到)"
  echo ""
  echo "## 新成员评估"
  tail -60 "$LOGS/new_member.log" 2>/dev/null || echo "(未跑)"
} > "$OUT/REPORT_batch20261124p.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/make_cache_224.log     ← 若建缓存挂了贴这个"
echo "  $LOGS/check_cache_224.log"
echo "  $LOGS/train_$RUN.log         ← 训练日志；挂了贴最后 40 行"
echo "  $LOGS/epoch_time.log         ← 单 epoch 实测耗时"
echo "  $LOGS/collect_valid.log"
echo "  $LOGS/new_member.log         ← 新成员逐类结论"
echo "===== b1124p DONE $(date '+%F %T') ====="
