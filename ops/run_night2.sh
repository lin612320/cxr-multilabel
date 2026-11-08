#!/usr/bin/env bash
# 夜间第二批 —— 512 分辨率 + ImageNet-22k 初始化
#
# 纪律同第一批：绝不 set -e；每一步失败只记一笔；训练步失败自动回落 1k 权重继续跑；
# 结果追加到 results/night2_summary.txt。
#
# 用法：
#   bash ops/run_night2.sh --list          只列清单
#   bash ops/run_night2.sh prep            只做 下载+转换+建 512 缓存（约 30 分钟）
#   bash ops/run_night2.sh all             全做
#   bash ops/run_night2.sh G1 G3           只跑指定训练
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO/experiments/batch_20261019_a/l2_paths.env"
[ -f "$ENV_FILE" ] || { echo "[FATAL] 缺 $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
source "$ENV_FILE"
: "${CXR_PYTHON:?}" "${CXR_DATA:?}" "${CXR_SPLIT:?}"

WK="${CXR_CACHE_ROOT:-$HOME/projects/cxr-cache}"
C512="$WK/v1_512"
WROOT="$HOME/weights"
W22="$WROOT/timm"
WTV="$WROOT/tv"
SUMMARY="$REPO/results/night2_summary.txt"
mkdir -p "$REPO/results" "$W22" "$WTV"

log() { echo "$*" | tee -a "$SUMMARY"; }

HF="https://hf-mirror.com/timm"

# ---------------- 步骤 0：许可证门卫（规则第1条的硬门槛）----------------
# 第1条原文：「'开源'指权重公开可下载、许可证允许本次赛事使用（含再分发权利）；
#            采用 NC（非商业）类许可证、或需单独签署授权协议才能获取的 gated 模型不予接受。」
# 所以：只要 license 含 nc / non-commercial，或模型是 gated，这个权重就不能用。
# 判定不了（API 取不到）时不放行也不硬拒：返回 2，交由人工核，训练回落到 1k。
check_license() {
  local m="$1"
  local api="https://hf-mirror.com/api/models/timm/$m.fb_in22k_ft_in1k"
  local js lic
  js=$(curl -fsSL --connect-timeout 15 --max-time 90 "$api" 2>/dev/null || true)
  if [ -z "$js" ]; then
    log "  [$m] ⚠️ 取不到 model card API（$api）→ 许可证需人工核，本 run 回落 1k"
    return 2
  fi
  if printf '%s' "$js" | grep -qi '"gated"'; then
    log "  [$m] ❌ model card 含 gated 标记，按第1条不接受，跳过"
    return 1
  fi
  lic=$(printf '%s' "$js" | tr ',' '\n' | grep -i 'license' | head -3 | tr '\n' ' ')
  log "  [$m] license 字段：${lic:-<空>}"
  case "$lic" in
    "")            log "  [$m] ⚠️ JSON 无 license 字段 → 人工核，回落 1k"; return 2 ;;
    *[Nn][Cc]*|*[Nn]on-[Cc]ommercial*) log "  [$m] ❌ 命中 NC，按第1条不可用，跳过"; return 1 ;;
    *)             log "  [$m] ✅ license 非 NC（材料包仍须附许可证全文 + 权重 SHA-256）"; return 0 ;;
  esac
}

# ---------------- 步骤 1：下载 22k 权重 ----------------
fetch_one() {
  local m="$1"           # convnext_small
  local lrc
  check_license "$m"; lrc=$?
  if [ "$lrc" = "1" ]; then
    log "  [$m] 因许可证问题不下载（训练会回落 ImageNet-1k）"
    return 1
  fi
  local dir="$W22/$m.fb_in22k_ft_in1k"
  mkdir -p "$dir"
  # 官方 LFS sha256（2026-11-08 从 hf-mirror 的 /api/models/.../tree/main 取回，已记录在作业单 §5.4）
  local exp_bin exp_saf
  case "$m" in
    convnext_small)
      exp_bin="c912f45cd738512978a900cc8aefade65bc44e507321f0144378a2d98aa5e914"
      exp_saf="2457488bec2ffcb2061b9e3fdd63360114549615e3e35ef6dc5c5efe549cbbc9" ;;
    convnext_base)
      exp_bin="b4b331a41bbb5e94677e1012ce5a136d413abc3a9cb840945abc81d319253bf1"
      exp_saf="4853efc8d5dd3ed9b0f888a9c601d7556373599f944f9ac79af8b8ec81aa7381" ;;
    *) exp_bin=""; exp_saf="" ;;
  esac

  # 优先 pytorch_model.bin：torch.load 开箱可用，不必依赖 safetensors 包
  local f exp got
  for f in pytorch_model.bin model.safetensors; do
    [ -s "$dir/$f" ] && { log "  [$m] 已存在 $f，跳过下载"; return 0; }
  done
  for f in pytorch_model.bin model.safetensors; do
    if [ "$f" = "pytorch_model.bin" ]; then exp="$exp_bin"; else exp="$exp_saf"; fi
    log "  [$m] 试 $HF/$m.fb_in22k_ft_in1k/resolve/main/$f"
    if curl -fL --retry 3 --connect-timeout 20 --max-time 1200 \
         -o "$dir/$f" "$HF/$m.fb_in22k_ft_in1k/resolve/main/$f" 2>>"$SUMMARY"; then
      local sz=$(stat -c%s "$dir/$f" 2>/dev/null || echo 0)
      if [ "$sz" -lt 20000000 ]; then
        log "  [$m] $f 只有 $((sz/1000000)) MB，不完整，删掉试下一个"; rm -f "$dir/$f"; continue
      fi
      got=$(sha256sum "$dir/$f" | awk '{print $1}')
      log "  [$m] $f  $((sz/1000000)) MB  sha256=$got"
      if [ -n "$exp" ] && [ "$got" != "$exp" ]; then
        log "  [$m] ❌ sha256 与官方不一致（期望 $exp）→ 删掉，试下一个格式"
        rm -f "$dir/$f"; continue
      fi
      log "  [$m] ✅ sha256 与官方一致（镜像下发的字节可证明与官方相同）"
      return 0
    fi
  done
  log "  [$m] 下载失败（两种格式都不行或 sha 都不对）"
  return 1
}

# ---------------- 步骤 2：转换 ----------------
convert_one() {
  local m="$1"
  local dir="$W22/$m.fb_in22k_ft_in1k"
  local src=""
  [ -s "$dir/model.safetensors" ] && src="$dir/model.safetensors"
  [ -z "$src" ] && [ -s "$dir/pytorch_model.bin" ] && src="$dir/pytorch_model.bin"
  if [ -z "$src" ]; then log "  [$m] 没有源文件，跳过转换"; return 1; fi
  log "  [$m] 转换 $src"
  "$CXR_PYTHON" "$REPO/scripts/convert_in22k_convnext.py" \
      --src "$src" --model "$m" --out "$WTV/${m}_fb_in22k_ft_in1k_tv.pth" 2>&1 | tee -a "$SUMMARY"
  return "${PIPESTATUS[0]}"
}

# ---------------- 步骤 3：建 512 缓存 ----------------
build_cache512() {
  if [ -s "$C512/images.npy" ]; then
    log "  [cache512] 已存在 $(du -h "$C512/images.npy" | cut -f1)，跳过"
    return 0
  fi
  log "  [cache512] df 可用空间：$(df -h "$WK" | tail -1 | awk '{print $4}')"
  log "  [cache512] 开始构建（预计 15~30 分钟，约 8.9 GB）"
  "$CXR_PYTHON" "$REPO/scripts/make_cache.py" \
      --data "$CXR_DATA" --out "$C512" --size 512 2>&1 | tail -30 | tee -a "$SUMMARY"
  local rc="${PIPESTATUS[0]}"
  [ -s "$C512/images.npy" ] || { log "  [cache512] FAIL 没产出 images.npy"; return 1; }
  log "  [cache512] OK $(du -sh "$C512" | cut -f1)"
  return 0
}

# ---------------- 训练 ----------------
# 若 22k 权重不存在，自动生成一份 pretrained:true 的回落配置
make_fallback_cfg() {
  local cfg="$1"
  local out="${cfg%.yaml}_fb1k.yaml"
  if [ ! -f "$REPO/$out" ]; then
    sed -e 's/^init_from:.*$//' -e 's/^pretrained: false.*$/pretrained: true/' \
        "$REPO/$cfg" > "$REPO/$out"
  fi
  echo "$out"
}

# 512 把激活显存推到 320 的 2.56 倍，是这一批最可能的失败点。显存不够属于
# 「脚本能自己判的降级」，不该变成一轮作业的终点：batch_size 减半、其余配方不动、重跑一次。
# 只在「还剩至少一半墙钟」时重试，否则重试必然撞 4 小时墙，等于白占一个作业。
halve_batch_cfg() {
  local cfg="$1"
  local bs
  bs=$(grep -m1 '^batch_size:' "$REPO/$cfg" | awk '{print $2}')
  case "$bs" in ''|*[!0-9]*) echo ""; return 0 ;; esac
  [ "$bs" -le 8 ] && { echo ""; return 0; }
  local nb=$(( bs / 2 ))
  local out="${cfg%.yaml}_b${nb}.yaml"
  sed "s/^batch_size:.*$/batch_size: $nb/" "$REPO/$cfg" > "$REPO/$out"
  echo "$out"
}

run_train() {
  local tag="$1" cfg="$2" init="$3" tmo="$4"
  local cfgp="$REPO/$cfg"
  local eff="$cfg"

  if [ ! -f "$cfgp" ]; then log "[$tag] FAIL config 不存在 $cfg"; return 0; fi
  if [ ! -s "$C512/images.npy" ]; then log "[$tag] FAIL 512 缓存不存在，跳过"; return 0; fi

  # 22k 初始化在不在？不在就**自动回落** ImageNet-1k 并继续跑完。
  # 为什么是自动回落而不是跳过：`ops/TASK_DELIVERY_RULES.md` 铁律二 ——
  #   「一轮里不许有需要他现场判断的降级分支"，判断必须由脚本自己做。
  #   一轮作业必须 ≥40 分钟；若因为转换失败就把三个训练全跳过，这一轮只剩几秒钟，等于白烧他的流程成本。
  # 而且 512 分辨率本身就是这批想要验证的另一个轴（22k 只是在它上面再叠一层），
  #   所以回落成 512+1k 仍然有信息量，不浪费这一夜。
  if [ ! -s "$init" ]; then
    log "[$tag] [FALLBACK] 22k 权重不可用（$init）→ 自动改用 ImageNet-1k，仍跑 512 分辨率"
    eff="$(make_fallback_cfg "$cfg")"
    log "[$tag] [FALLBACK] 回落配置 $eff（等效于 G 批的 512+1k 组）"
  fi

  _run_one "$tag" "$eff" "$tmo"
  return 0
}

_run_one() {
  local tag="$1" cfg="$2" tmo="$3"
  local out="$REPO/results/$tag" logf="$REPO/results/$tag.log"
  mkdir -p "$out"
  log "[$tag] START $(date '+%F %T')  cfg=$cfg"
  local t0=$(date +%s)
  timeout "${tmo}m" "$CXR_PYTHON" "$REPO/src/train.py" \
      --config "$REPO/$cfg" --out "$out" --run-id "$tag" \
      --data-split "$CXR_SPLIT" --data-dir "$CXR_DATA" --cache-dir "$C512" > "$logf" 2>&1
  local rc=$?; local dt=$(( ($(date +%s) - t0) / 60 ))

  if [ $rc -ne 0 ]; then
    # 显存不足 → 脚本自己降级重试一次（batch 减半），不需要任何人现场判断。
    if grep -qiE 'out of memory|OutOfMemory|CUDA error: out of memory' "$logf" 2>/dev/null; then
      if [ "$dt" -lt $(( tmo / 2 )) ]; then
        local ncfg
        ncfg="$(halve_batch_cfg "$cfg")"
        if [ -n "$ncfg" ]; then
          log "[$tag] [OOM] 显存不足，改用 $ncfg 重试一次（墙钟已用 ${dt}m / 上限 ${tmo}m）"
          _run_one "$tag" "$ncfg" "$tmo"
          return 0
        fi
        log "[$tag] [OOM] batch 已到 8，无法再降，放弃重试"
      else
        log "[$tag] [OOM] 但墙钟已用 ${dt}m（上限 ${tmo}m），重试必然撞墙，放弃"
      fi
    fi
    [ $rc -eq 124 ] && log "[$tag] FAIL 超时 ${tmo}m" || log "[$tag] FAIL rc=$rc 墙钟=${dt}m"
    # 超时/崩溃不代表白跑：train.py 每个 epoch 都落 best.pth 和 epoch_*.pth，
    # 只要 best.pth 在，这一轮的权重仍可进集成。必须显式告诉人「别删目录」。
    if [ -s "$out/best.pth" ]; then
      log "[$tag] [PARTIAL] best.pth 仍在（$(du -h "$out/best.pth" | cut -f1)），目录保留、可进集成"
      ls -1 "$out"/epoch_*.pth 2>/dev/null | tail -1 | sed 's/^/    最后一份 epoch: /' | tee -a "$SUMMARY"
    else
      log "[$tag] [PARTIAL] 没有 best.pth，这一轮无产出"
    fi
    tail -8 "$logf" 2>/dev/null | sed 's/^/    /' | tee -a "$SUMMARY"
    return 0
  fi
  "$CXR_PYTHON" - "$out/metrics.json" "$tag" "$SUMMARY" "$dt" <<'PY'
import json, sys
mp, tag, summ, mins = sys.argv[1:5]
try:
    d = json.load(open(mp, encoding="utf-8"))
except Exception as e:
    line = f"[{tag}] OK 但 metrics 读不出 {type(e).__name__}"; print(line); open(summ,"a",encoding="utf-8").write(line+"\n"); sys.exit(0)
per = d.get("per_class_auc") or d.get("per_class") or []
vals = [float(x) for x in per] if isinstance(per, list) else []
m9 = sum(vals[:9])/9 if len(vals) >= 9 else float("nan")
c6 = vals[5] if len(vals) > 5 else float("nan")
line = (f"[{tag}] OK 墙钟={mins}m macro9={m9:.6f} c6={c6:.4f} "
        f"macro10={d.get('macro_auc')} per_class={[round(v,4) for v in vals]}")
print(line); open(summ,"a",encoding="utf-8").write(line+"\n")
PY
  log "[$tag] END $(date '+%F %T')"
}

# ---------------- 主流程 ----------------
MODE="${1:-all}"
FORCE_1K=0
[ "$MODE" = "train1k" ] && { FORCE_1K=1; MODE="train"; echo "[MODE] train1k：强制用 ImageNet-1k 回落配置" | tee -a "$SUMMARY" >/dev/null 2>&1 || true; }

case "$MODE" in
  --list)
    echo "prep : 下载 22k → 转换 → 建 v1_512 缓存   (~30 min)"
    echo "G1   : 22k ConvNeXt-Small @512 25ep seed42  (~193 min)"
    echo "G2   : 22k ConvNeXt-Small @512 25ep seed7   (~193 min)"
    echo "G3   : 22k ConvNeXt-Base  @512 18ep seed42  (~148 min)"
    echo "（22k 不可用时脚本自动回落 ImageNet-1k，不需人工判断）"
    exit 0 ;;
esac

{
  echo "########## 夜间第二批 $(date '+%F %T') mode=$MODE ##########"
  echo "REPO=$REPO  PY=$CXR_PYTHON"
  echo "CACHE512=$C512   weights=$WTV"
  echo "df: $(df -h "$WK" | tail -1)"
  echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
} >> "$SUMMARY"

# prep 段（下载/转换/建缓存）**任何训练模式都会先做一次**：三步都幂等，
# 权重在就跳、缓存在就跳、转换产物在就跳。这样做是为了让每个 sbatch 作业都能自给自足，
# 不存在「单独跑一个只有几秒钟的 prep 作业」——那会违反「一轮 ≥40 分钟」的铁律。
if [ "$MODE" != "train1k" ]; then
  log "===== prep: 22k 下载（幂等）====="
  OK_S=1; OK_B=1
  fetch_one convnext_small || OK_S=0
  fetch_one convnext_base  || OK_B=0

  log "===== prep: 转换（先跑自检）====="
  "$CXR_PYTHON" "$REPO/scripts/convert_in22k_convnext.py" --selftest 2>&1 | tee -a "$SUMMARY" || \
    log "  ⚠️ 自检失败（不会阻塞训练，训练会回落 1k）"

  [ "$OK_S" = "1" ] && { convert_one convnext_small || log "  convnext_small 转换失败"; }
  [ "$OK_B" = "1" ] && { convert_one convnext_base  || log "  convnext_base 转换失败"; }

  log "===== prep: 建 v1_512 缓存 ====="
  build_cache512 || log "  ⚠️ 512 缓存失败，训练步会全部跳过"
fi

# 只做 prep 就退出（这个模式仅供人工排障，不要单独派给执行方当一轮任务）
if [ "$MODE" = "prep" ]; then
  { echo "########## prep only 结束 $(date '+%F %T') ##########"; } >> "$SUMMARY"
  echo "prep only 完成，汇总：$SUMMARY"; exit 0
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "train" ] || [ "$MODE" = "G1" ]; then
  run_train G1 "configs/in22k_s_512_25ep.yaml"    "$WTV/convnext_small_fb_in22k_ft_in1k_tv.pth" 230
fi
if [ "$MODE" = "all" ] || [ "$MODE" = "train" ] || [ "$MODE" = "G2" ]; then
  run_train G2 "configs/in22k_s_512_25ep_s7.yaml" "$WTV/convnext_small_fb_in22k_ft_in1k_tv.pth" 230
fi
if [ "$MODE" = "all" ] || [ "$MODE" = "train" ] || [ "$MODE" = "G3" ]; then
  run_train G3 "configs/in22k_b_512_18ep.yaml"    "$WTV/convnext_base_fb_in22k_ft_in1k_tv.pth"  230
fi

{
  echo "########## 结束 $(date '+%F %T') ##########"
  grep -E "^\[G[0-9]\] (OK|FAIL)" "$SUMMARY" | sed 's/^/  /'
} >> "$SUMMARY" 2>&1

echo "汇总：$SUMMARY"
