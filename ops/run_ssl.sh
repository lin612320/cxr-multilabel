#!/usr/bin/env bash
# SSL 续训 + 微调：在官方训练集上做 SimCLR（只用图像、不用标签），再造一个下游成员
#
# 为什么这条在合规内（且是唯一还没试过的「新信息源」）：
#   · 答疑 #22 原话：「仅在官方训练数据上做自监督预训练允许」；
#   · 补充说明四也允许官方训练集上的自监督预训练（须申报）；
#   · 我们现在的骨干全部来自 ImageNet（自然图像），与胸片差一个域。22k 是 14M 张自然图，
#     而在**我们自己的 30,344 张胸片**上做 SSL 续训，是我们能造出的唯一「新信息」。
#   · 已有实证：m02（convnext_t_ssl）单模 0.8003，同架构非 SSL 的 k01 只有 0.7916 —— SSL +0.0087。
#
# 两步，装在一个 4 小时作业里：
#   A) SSL 预训练：SimCLR，100 epoch，crop 224，从 **22k 转换件** 续训（不是从 ImageNet-1k）
#   B) 微调：用 A 的骨干，320 分辨率，25 epoch（k04 的配方）
# 续训友好：SSL 每 1 epoch 存 .resume.pth，被墙杀掉下次 `bash ops/run_ssl.sh ssl` 续跑。
#
# 用法：bash ops/run_ssl.sh all      A + B（约 210 min）
#       bash ops/run_ssl.sh ssl      只做 A（可反复续训）
#       bash ops/run_ssl.sh ft       只做 B（要求 A 的产物存在）
#       bash ops/run_ssl.sh --list
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}" "${CXR_SPLIT:?}"

WK="${CXR_CACHE_ROOT:-$HOME/projects/cxr-cache}"
C320="$WK/v1_320"
INIT22K="$HOME/weights/tv/convnext_small_fb_in22k_ft_in1k_tv.pth"
SSLDIR="$REPO/results/ssl"
SSL_OUT="$SSLDIR/convnext_small_22k_ssl.pth"
SUMMARY="$REPO/results/ssl_summary.txt"
mkdir -p "$REPO/results" "$SSLDIR"

SSL_EPOCHS=100
SSL_CROP=224
SSL_BS=96
log() { echo "$*" | tee -a "$SUMMARY"; }

[ "${1:-}" = "--list" ] && {
  echo "A ssl : SimCLR convnext_small@224，100ep，从 22k 续训，max-hours 1.6（约 95 min，可续训）"
  echo "        输出 $SSL_OUT（只存骨干，无分类头）"
  echo "B ft  : 用 A 的骨干，320 分辨率微调 25ep（约 100 min）→ results/SSLB"
  echo "前置：v1_320 缓存 + 22k convnext_small 转换件"
  exit 0
}

MODE="${1:-all}"
{
  echo "########## SSL 批 $(date '+%F %T') mode=$MODE ##########"
  echo "REPO=$REPO PY=$CXR_PYTHON"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
} >> "$SUMMARY"

# ---------------- 前置 ----------------
log "===== 前置 ====="
[ -s "$C320/images.npy" ] || { log "[BLOCKED] 缺 v1_320 缓存（$C320/images.npy）"; exit 0; }
log "  ✅ 缓存 $C320  $(du -sh "$C320" | cut -f1)"
if [ -s "$INIT22K" ]; then
  log "  ✅ 22k 转换件 $INIT22K  $(stat -c%s "$INIT22K") B  sha256=$(sha256sum "$INIT22K" | awk '{print $1}')"
else
  log "  ❌ 缺 22k 转换件 $INIT22K —— 本轮要的就是「22k + SSL」，缺它就不做"
  log "[BLOCKED] 请先跑 ops/run_night2.sh prep 生成转换件"
  exit 0
fi

# ---------------- A：SSL 预训练 ----------------
if [ "$MODE" = "all" ] || [ "$MODE" = "ssl" ]; then
  log "===== A：SimCLR 续训（100 ep，crop 224，从 22k 起）====="
  [ -s "$SSL_OUT.resume.pth" ] 2>/dev/null || true
  if [ -s "$SSL_OUT.with_suffix.resume.pth" ]; then :; fi
  log "  已有断点：$(ls -1 "$SSLDIR"/*.resume.pth 2>/dev/null | head -1 || echo 无)"
  "$CXR_PYTHON" "$REPO/src/ssl_pretrain.py" \
      --cache-dir "$C320" --model convnext_small --crop "$SSL_CROP" \
      --epochs "$SSL_EPOCHS" --batch-size "$SSL_BS" \
      --init-from "$INIT22K" --max-hours 1.6 \
      --out "$SSL_OUT" > "$REPO/results/ssl_pretrain.log" 2>&1
  rc=$?
  log "  SSL rc=$rc"
  grep -E "^\[ssl\]|epoch" "$REPO/results/ssl_pretrain.log" | tail -12 | sed 's/^/    /' | tee -a "$SUMMARY"
  if [ -s "$SSL_OUT" ]; then
    log "  ✅ 骨干已产出 $(basename "$SSL_OUT")  $(stat -c%s "$SSL_OUT") B  sha256=$(sha256sum "$SSL_OUT" | awk '{print $1}')"
  else
    log "  ⚠️ 没有 $SSL_OUT（可能是到 max-hours 被守卫拦下、只存了断点）→ 本轮到 B 会 BLOCKED"
  fi
fi

# ---------------- B：微调 ----------------
# ⚠️ 2026-11-10 定政策（黄建豪提出，任务书原来写错了）：
#    `ssl_pretrain.py` 到 max-hours 时会**写出 partial 骨干并正常 return**（不是只存断点），
#    所以「B 只看文件存在」确实无法保证 A 跑满 100 轮 —— 任务书那段描述与代码不符，是我的错。
#    现在明确政策：**允许 partial 进 B，但必须 ≥ MIN_SSL_EPOCHS 轮**，并把实际轮次与
#    partial 标记写进汇总，让判据可追溯。（SimCLR 的表示随轮次平滑变好，60 轮起已含
#    大部分信息；但只跑十几轮的骨干拿去微调，这一轮就答不了「22k+SSL 值不值」。）
MIN_SSL_EPOCHS=60

ssl_meta() {   # $1=骨干路径 → 打印 epochs / partial / model_name / crop
  "$CXR_PYTHON" - "$1" <<'PY'
import json, sys, torch
st = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(json.dumps({"epochs": st.get("epochs"), "partial": bool(st.get("partial")),
                  "model_name": st.get("model_name"), "crop": st.get("crop")}))
PY
}

if [ "$MODE" = "all" ] || [ "$MODE" = "ft" ]; then
  if [ ! -s "$SSL_OUT" ]; then
    log "[BLOCKED] 缺 SSL 骨干 $SSL_OUT → 不微调（本轮要答的是 22k+SSL 值不值，缺它没有意义）"
    log "[BLOCKED] 请再跑一次 bash ops/run_ssl.sh ssl 续训"
    exit 0
  fi
  META=$(ssl_meta "$SSL_OUT")
  log "===== B 前置：SSL 骨干元数据 ====="
  log "  $META"
  EP=$("$CXR_PYTHON" -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('epochs') or 0)" "$META")
  log "  实际轮次=$EP  门槛=$MIN_SSL_EPOCHS"
  if [ "$EP" -lt "$MIN_SSL_EPOCHS" ]; then
    log "[BLOCKED] SSL 只跑了 $EP 轮（< $MIN_SSL_EPOCHS），微调它答不了「22k+SSL 值不值」"
    log "[BLOCKED] 请再跑一次 bash ops/run_ssl.sh ssl 续训到 ≥$MIN_SSL_EPOCHS 轮再进 B"
    exit 0
  fi
  if printf '%s' "$META" | grep -q '"partial": true'; then
    log "  ⚠️ 骨干是 partial（A 被 max-hours 截断在 $EP 轮），但已 ≥ 门槛，允许进 B；判据里会标注"
  fi
  log "===== B：微调（320，25ep，init_from=SSL 骨干）====="
  export SSL_CKPT="$SSL_OUT"
  log "  SSL_CKPT=$SSL_CKPT  sha256=$(sha256sum "$SSL_CKPT" | awk '{print $1}')  ssl_epochs=$EP"
  OUT="$REPO/results/SSLB"
  mkdir -p "$OUT"
  t0=$(date +%s)
  timeout 120m "$CXR_PYTHON" "$REPO/src/train.py" \
      --config "$REPO/configs/ssl_s_320_25ep.yaml" --out "$OUT" --run-id SSLB \
      --data-split "$CXR_SPLIT" --data-dir "$CXR_DATA" > "$REPO/results/SSLB.log" 2>&1
  rc=$?; dt=$(( ($(date +%s)-t0)/60 ))
  log "  FT rc=$rc 墙钟=${dt}m"
  if [ $rc -ne 0 ]; then
    if [ -s "$OUT/best.pth" ]; then log "  [PARTIAL] best.pth 仍在，目录不要删"; fi
    grep -iE 'init_from|骨干|未初始化|RuntimeError' "$REPO/results/SSLB.log" | tail -10 | sed 's/^/    /' | tee -a "$SUMMARY"
    tail -8 "$REPO/results/SSLB.log" | sed 's/^/    /' | tee -a "$SUMMARY"
  else
    "$CXR_PYTHON" - "$OUT/metrics.json" "$SUMMARY" "$dt" <<'PY'
import json, sys
mp, summ, mins = sys.argv[1:4]
d = json.load(open(mp, encoding="utf-8"))
per = d.get("per_class_auc") or {}
vals = [float(per[k]) for k in sorted(per, key=lambda x: int(str(x)))] if isinstance(per, dict) else []
m9 = sum(vals[:9]) / 9 if len(vals) >= 9 else float("nan")
weak = {k: round(vals[i], 4) for k, i in (("c1",0),("c4",3),("c6",5),("c8",7)) if len(vals) > 7}
line = (f"[SSLB] OK 墙钟={mins}m macro9={m9:.6f} macro10={d.get('macro_auc')} "
        f"weak={weak} best_sha256={d.get('best_sha256')} init_sha256={d.get('init_weights_sha256')}")
print(line); open(summ, "a", encoding="utf-8").write(line + "\n")
PY
  fi
fi

{
  echo "########## 结束 $(date '+%F %T') ##########"
  grep -E "^\[SSLB\]|✅ 骨干|SSL rc=" "$SUMMARY" | tail -6 | sed 's/^/  /'
  echo "回传：results/ssl_summary.txt, results/ssl_pretrain.log, results/SSLB.log, results/SSLB/{metrics.json,val_pred.npz,best.pth sha256}, results/ssl/*.pth"
} >> "$SUMMARY" 2>&1
echo "汇总：$SUMMARY"
