#!/usr/bin/env bash
# 门卫回归测试 —— 2026-11-08 事故的锁
#
# 事故：`check_license` 用 `grep -qi '"gated"'` 判 gated，匹配的是**键名存在**。
# HF 的 model card 无论是否 gated 都会返回 `"gated": false`，于是两个
# apache-2.0 / gated=false 的合规权重被判死，22k 轴整条被关掉、转换一步没跑，
# G1 静默回落成 512+1k（等价于已知的 G 批）。
#
# 这个测试把 check_license 从 run_night2.sh 里抽出来，喂假的 model card JSON，
# 断言返回值。不需要网络、不需要集群、几秒钟跑完。
#
# 用法：bash scripts/test_gate_license.sh      （rc=0 全过）
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${1:-$REPO/ops/run_night2.sh}"      # 可用参数指向别的脚本（验证测试本身有没有用）
[ -f "$SRC" ] || { echo "[FATAL] 找不到 $SRC"; exit 2; }

# 抽出 check_license 的函数体（从 `check_license() {` 到第一个单独成行的 `}`）
body=$(awk '/^check_license\(\) \{/{f=1} f{print} f&&/^\}/{exit}' "$SRC")
[ -n "$body" ] || { echo "[FATAL] 抽不出 check_license（run_night2.sh 改名了？）"; exit 2; }

log() { echo "    $*"; }
eval "$body"

fail=0
# ⚠️ 假 JSON 必须放在**不会被 check_license 的 local 遮蔽**的变量名里：
# check_license 内部有 `local js`，若测试也用 js，curl 打出来的是那个空 local。
FAKE_JS=""
curl() { printf '%s' "$FAKE_JS"; }

run_case() {   # $1=名字 $2=期望 rc $3=model card JSON
  local name="$1" want="$2" rc
  FAKE_JS="$3"
  check_license convnext_small >/dev/null 2>&1
  rc=$?
  if [ "$rc" = "$want" ]; then
    echo "[OK]   $name → rc=$rc"
  else
    echo "[FAIL] $name → rc=$rc，期望 $want"
    fail=1
  fi
}

# 真实的 22k model card 形状（2026-11-08 从 hf-mirror 取回，见作业单 §5.2）
run_case "gated=false + apache-2.0（两个 22k 权重的真实形态）" 0 \
  '{"id":"timm/convnext_small.fb_in22k_ft_in1k","gated":false,"cardData":{"license":"apache-2.0"},"tags":["license:apache-2.0","region:us"]}'
run_case "gated=true" 1 '{"gated":true,"cardData":{"license":"apache-2.0"}}'
run_case "gated=\"auto\"（字符串形式）" 1 '{"gated":"auto","cardData":{"license":"apache-2.0"}}'
run_case "gated=\"manual\"（要签协议）" 1 '{"gated":"manual","cardData":{"license":"apache-2.0"}}'
run_case "license=cc-by-nc-4.0" 1 '{"gated":false,"cardData":{"license":"cc-by-nc-4.0"}}'
run_case "license=non-commercial" 1 '{"gated":false,"cardData":{"license":"non-commercial"}}'
run_case "license=cc-by-4.0（非 NC，应放行）" 0 '{"gated":false,"cardData":{"license":"cc-by-4.0"}}'
run_case "无 license 字段 → 要人工核" 2 '{"gated":false,"cardData":{}}'
run_case "API 空响应 → 要人工核" 2 ''

if [ "$fail" = "0" ]; then
  echo "[ALL OK] 门卫：gated=false 放行、gated=true/auto/manual 拒绝、NC 拒绝、取不到要人工核。"
else
  echo "[FAILED] 有 case 不符合预期（见上）"
fi
exit $fail
