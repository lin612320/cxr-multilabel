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
#
# ⚠️ 2026-11-08 事故复盘（这里的判定原来有 bug，把两个合规权重判死了）：
#   原写法 `grep -qi '"gated"'` 匹配的是**键名存在**，而 HF 的 model card 无论是否
#   gated 都会返回 `"gated": false` —— 于是 apache-2.0、gated=false 的两个权重被判成
#   「含 gated 标记」，22k 轴整条被关掉：转换一步没跑，G1 静默回落成 512+1k。
#   门卫是**拒绝**的守门员，它的误判必须有代价上限：现在只在值为 true/auto/manual 时拒。
check_license() {
  local m="$1"
  local api="https://hf-mirror.com/api/models/timm/$m.fb_in22k_ft_in1k"
  local js lic gated
  js=$(curl -fsSL --connect-timeout 15 --max-time 90 "$api" 2>/dev/null || true)
  if [ -z "$js" ]; then
    log "  [$m] ⚠️ 取不到 model card API（$api）→ 许可证记为待人工核"
    return 2
  fi
  gated=$(printf '%s' "$js" | tr ',' '\n' | grep -i '"gated"' | head -1)
  log "  [$m] gated 字段：${gated:-<无>}"
  if printf '%s' "$gated" | grep -qiE ':[[:space:]]*"?(true|auto|manual)"?'; then
    log "  [$m] ❌ gated=true/auto/manual（需签授权协议），按第1条不接受，跳过"
    return 1
  fi
  # license 只取**值**，不在整段 JSON 里瞎找 nc 子串（apache-2.0 之类曾被宽匹配误伤的风险）
  lic=$(printf '%s' "$js" | tr ',' '\n' | grep -i '"license"' | head -1 \
        | sed -E 's/.*"license"[[:space:]]*:[[:space:]]*"([^"]*)".*/\1/')
  log "  [$m] license 字段：${lic:-<空>}"
  case "$lic" in
    "") log "  [$m] ⚠️ JSON 无 license 值 → 人工核"; return 2 ;;
  esac
  if printf '%s' "$lic" | grep -qiE '(^|[-_[:space:]])nc([-_[:space:]]|$)|non[-_ ]?commercial'; then
    log "  [$m] ❌ license 命中 NC/非商业（$lic），按第1条不可用，跳过"
    return 1
  fi
  log "  [$m] ✅ license 非 NC（$lic；材料包仍须附许可证全文 + 权重 SHA-256）"
  return 0
}

# ---------------- 步骤 1：下载 22k 权重 ----------------
fetch_one() {
  local m="$1"           # convnext_small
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

  # ---- ① 本地已有：sha 与官方一致就直接用，**完全不联网** ----
  # 为什么这一步要放在许可判定之前（2026-11-08 事故的结构性修复）：
  #   字节已经能证明与官方相同，再问一次 API 没有任何信息增益，
  #   却把「计算节点没外网 / API 超时 / 门卫解析写错」变成训练起不来的原因。
  #   今晚就是门卫那句写错，连「文件已存在」的短路都没走到，22k 整条被关掉。
  local f got exp sz
  for f in pytorch_model.bin model.safetensors; do
    [ -s "$dir/$f" ] || continue
    if [ "$f" = "pytorch_model.bin" ]; then exp="$exp_bin"; else exp="$exp_saf"; fi
    got=$(sha256sum "$dir/$f" | awk '{print $1}')
    if [ -z "$exp" ]; then
      log "  [$m] 本地已有 $f（无官方 sha 可比）→ 按已验证处理"
      return 0
    fi
    if [ "$got" = "$exp" ]; then
      log "  [$m] ✅ 本地 $f $(stat -c%s "$dir/$f" | awk '{printf "%.0f MB", $1/1000000}') sha256 与官方一致 → 跳过下载与许可判定"
      return 0
    fi
    log "  [$m] ❌ 本地 $f sha256 与官方不符（$got）→ 删掉重下"
    rm -f "$dir/$f"
  done

  # ---- ② 真要从网上下载：这时才查许可 ----
  local lrc
  check_license "$m"; lrc=$?
  if [ "$lrc" = "1" ]; then
    log "  [$m] 因许可证问题不下载"
    return 1
  fi

  # 优先 pytorch_model.bin：torch.load 开箱可用，不必依赖 safetensors 包
  for f in pytorch_model.bin model.safetensors; do
    if [ "$f" = "pytorch_model.bin" ]; then exp="$exp_bin"; else exp="$exp_saf"; fi
    log "  [$m] 试 $HF/$m.fb_in22k_ft_in1k/resolve/main/$f"
    if curl -fL --retry 3 --connect-timeout 20 --max-time 1200 \
         -o "$dir/$f" "$HF/$m.fb_in22k_ft_in1k/resolve/main/$f" 2>>"$SUMMARY"; then
      sz=$(stat -c%s "$dir/$f" 2>/dev/null || echo 0)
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
  # 优先 .bin：torch.load 开箱可用，不额外依赖 safetensors 包
  [ -s "$dir/pytorch_model.bin" ] && src="$dir/pytorch_model.bin"
  [ -z "$src" ] && [ -s "$dir/model.safetensors" ] && src="$dir/model.safetensors"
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

  if [ ! -f "$REPO/$cfg" ]; then log "[$tag] FAIL config 不存在 $cfg"; return 0; fi
  if [ ! -s "$C512/images.npy" ]; then log "[$tag] FAIL 512 缓存不存在，跳过"; return 0; fi

  # 22k 初始化在不在？
  # ⚠️ 2026-11-08 改：本批**不允许**回落成 512+1k。
  #   原设计是「22k 不可用就回落 ImageNet-1k 继续跑」，理由是「一轮 ≥40 分钟、别空烧卡」。
  #   但今晚证明了这条设计的代价：门卫误判 → 自动回落 → 训练照跑，跑出来的东西
  #   与 G 批的 512+1k 组等效，本批唯一的变量（22k）在开跑前就消失了，而 summary
  #   会写成一份看起来成功的「G 批复现」。等于用 10 小时 A100 换一个已知答案。
  #   ⇒ 本批语义改成 fail-loud：22k 不可用就 [BLOCKED] 不跑，让人当场停下回传。
  if [ ! -s "$init" ]; then
    log "[$tag] [BLOCKED] 22k 权重不可用（$init）→ 本批唯一变量不存在，不跑等效配方"
    log "[$tag] [BLOCKED] 请停链回传：prep 段日志 + 该文件 ls -l。不要自己转换/绕过门卫"
    return 0
  fi

  _run_one "$tag" "$cfg" "$tmo"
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
# ⚠️ 2026-11-09 修：per_class_auc 是 **dict**（键 "1".."10"），不是 list。
#    上一版只处理 list，于是每轮都打印 macro9=nan per_class=[]（macro10 却正常，
#    因为它是直接取 d["macro_auc"]）。「字段类型猜错」这类日志 bug 很危险：
#    数字明明在 metrics.json 里，汇总却报 nan，很容易被误读成训练失败。
per = d.get("per_class_auc") or d.get("per_class") or []
if isinstance(per, dict):
    vals = [float(per[k]) for k in sorted(per, key=lambda x: int(str(x)))]
elif isinstance(per, list):
    vals = [float(x) for x in per]
else:
    vals = []
m9 = sum(vals[:9]) / 9 if len(vals) >= 9 else float("nan")
weak = {k: round(vals[i], 4)
        for k, i in (("c1", 0), ("c4", 3), ("c6", 5), ("c8", 7)) if len(vals) > 7}
line = (f"[{tag}] OK 墙钟={mins}m macro9={m9:.6f} macro10={d.get('macro_auc')} "
        f"weak={weak} per_class={[round(v, 4) for v in vals]}")
print(line); open(summ, "a", encoding="utf-8").write(line + "\n")
PY
  log "[$tag] END $(date '+%F %T')"
}

# ---------------- 回传：把各轮的验证集概率打成一个包 ----------------
# 为什么必须回传 npz：逐类选成员（ops/agg_nested.py）只能在这些概率上做，
# 而 submit/model/ 里的现役成员权重不在登录节点，本地没法重算 valid 概率。
# 一个 npz 只有几百 KB，却是「G1 该进哪几类」这个问题的唯一硬证据来源。
pack_npz() {
  local tarball="$REPO/results/n2_npz_$(date '+%Y%m%d_%H%M').tgz"
  local files
  files=$(cd "$REPO" && ls results/G*/val_pred.npz 2>/dev/null | tr '\n' ' ')
  if [ -z "$files" ]; then
    log "[npz] ⚠️ 没找到任何 val_pred.npz（results/G*/ 下），无法打包"
    return 0
  fi
  if ( cd "$REPO" && tar czf "$tarball" $files 2>/dev/null ); then
    log "[npz] 已打包 $(basename "$tarball")  $(du -h "$tarball" | cut -f1)  sha256=$(sha256sum "$tarball" | awk '{print $1}')"
    log "[npz] 内含：$files"
    for f in $files; do
      log "[npz]   $f  $(stat -c%s "$REPO/$f") B  sha256=$(sha256sum "$REPO/$f" | awk '{print $1}')"
    done
    log "[npz] 请把 $(basename "$tarball") 回传（几百 KB，SCOW 直接下）"
  else
    log "[npz] ⚠️ 打包失败"
  fi
}

# ---------------- 主流程 ----------------
MODE="${1:-all}"
FORCE_1K=0
[ "$MODE" = "train1k" ] && { FORCE_1K=1; MODE="train"; echo "[MODE] train1k：强制用 ImageNet-1k 回落配置" | tee -a "$SUMMARY" >/dev/null 2>&1 || true; }

case "$MODE" in
  --list)
    echo "prep : 22k 校验（本地 sha 优先）→ 转换 → 建 v1_512 缓存   (~1-2 min，已有则跳过)"
    echo "G1   : 22k ConvNeXt-Small @512 25ep seed42  (~102 min) 已完成"
    echo "G2   : 22k ConvNeXt-Small @512 25ep seed7   (~102 min) 已完成"
    echo "G3   : 22k ConvNeXt-Base  @512 18ep seed42  (~97 min)  已完成"
    echo "G4   : 22k ConvNeXt-Small @512 25ep seed123 (~102 min) + 打包回传 npz"
    echo "G5   : 22k ConvNeXt-Small @512 25ep seed777 (~102 min) + 打包回传 npz"
    echo "（22k 不可用时**不回落**：该步直接记 [BLOCKED] 不跑，需要人停链回传）"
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

# ---- 第二批：多 seed（G4 / G5）。一个模式只放一个，留足 4 小时墙的余量 ----
if [ "$MODE" = "G4" ]; then
  run_train G4 "configs/in22k_s_512_25ep_s123.yaml" "$WTV/convnext_small_fb_in22k_ft_in1k_tv.pth" 200
fi
if [ "$MODE" = "G5" ]; then
  run_train G5 "configs/in22k_s_512_25ep_s777.yaml" "$WTV/convnext_small_fb_in22k_ft_in1k_tv.pth" 200
fi
# stage2 = G4+G5 串跑（只在确认单轮 102 min、作业墙够 4h30 时才用；默认建议分两轮）
if [ "$MODE" = "stage2" ]; then
  run_train G4 "configs/in22k_s_512_25ep_s123.yaml" "$WTV/convnext_small_fb_in22k_ft_in1k_tv.pth" 115
  run_train G5 "configs/in22k_s_512_25ep_s777.yaml" "$WTV/convnext_small_fb_in22k_ft_in1k_tv.pth" 115
fi

# 回传 npz：任何训练模式跑完都打包一次（几百 KB），逐类选优要用
case "$MODE" in
  G1|G2|G3|G4|G5|stage2|all|train) pack_npz ;;
esac

{
  echo "########## 结束 $(date '+%F %T') ##########"
  grep -E "^\[G[0-9]\] (OK|FAIL)" "$SUMMARY" | sed 's/^/  /'
} >> "$SUMMARY" 2>&1

echo "汇总：$SUMMARY"
