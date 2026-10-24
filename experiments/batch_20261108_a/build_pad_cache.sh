#!/bin/bash
# build_pad_cache.sh — 建「保长宽比」缓存（老师方向 3 的前提），**一次性前置**
#
#   cd <仓库根>
#   bash experiments/batch_20261108_a/build_pad_cache.sh
#
# 做什么：把 33,984 张图重新解一遍，长边缩到 320、短边按比例缩、居中补黑边，
# 写成和现有缓存**完全同构**的 npy + meta.json + index.json。
# 叶目录名故意仍叫 `v1_320`，只是换个根 —— 这样 CXRCache / collect / latency 一行都不用改。
#
# 代价：约 3.5 GiB 磁盘、30~60 分钟 CPU（8 进程）。**可重入**：已经有 meta.json 就跳过。
set -euo pipefail

trap 'rc=$?; echo "" >&2; echo "[FAIL] build_pad_cache.sh 在第 $LINENO 行异常退出（RC=${rc}）" >&2' ERR

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"

# shellcheck source=/dev/null
source "$REPO/experiments/batch_20261019_a/l2_paths.env"

PAD320="${CXR_CACHE_PAD320:-$(dirname "$CXR_CACHE_320")/pad_aspect/v1_320}"
PY="${CXR_PYTHON:-python3}"
WORKERS="${PAD_WORKERS:-${CXR_CPUS:-4}}"

echo "======================================================================"
echo " 建保长宽比缓存（pad-aspect）"
echo "   源数据  = $CXR_DATA"
echo "   输出    = $PAD320"
echo "   进程    = $WORKERS"
echo "======================================================================"

if [ -f "$PAD320/meta.json" ] && [ -f "$PAD320/images.npy" ]; then
  echo "  ✅ 已经有了，跳过（要重建就先手工删掉 $PAD320）"
  "$PY" - "$PAD320/meta.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"     n={m.get('n'):,}  resize={m.get('resize')}  errors={m.get('n_errors')}")
PY
  exit 0
fi

# ---- 磁盘检查 ----
# ⚠️ 顺序不能反：pad_aspect/ 首次运行时**还不存在**，对不存在的路径 `df` 返回 1，
#    命令替换赋值继承失败状态，set -e 会当场退出 —— 连 mkdir 都执行不到。
#    2026-10-24 第一次跑就是这么死的（第 45 行，RC=1，一张图都没解）。
#    所以：先 mkdir，再 df；并且 df 失败时给明确报错，不靠 set -e 静默退出。
PAD_PARENT="$(dirname "$PAD320")"
mkdir -p "$PAD_PARENT"
AVAIL_KB=$(df -Pk "$PAD_PARENT" 2>/dev/null | awk 'NR==2{print $4}' || true)
if [ -z "${AVAIL_KB:-}" ]; then
  echo "  [FAIL] 取不到 $PAD_PARENT 的磁盘余量（df 失败）—— 先手工确认这个目录可写" >&2
  exit 2
fi
if [ "$AVAIL_KB" -lt 8388608 ]; then
  echo "  [FAIL] $PAD_PARENT 只剩 $((AVAIL_KB / 1024 / 1024)) GiB（要 ≥ 8 GiB）" >&2
  exit 2
fi
echo "  ✅ 磁盘余量 $((AVAIL_KB / 1024 / 1024)) GiB（≥ 8 GiB）"

# ---- 源数据检查：三份 csv 都要在 ----
for f in train.csv valid.csv test.csv; do
  [ -f "$CXR_DATA/cxr_first/$f" ] || { echo "  [FAIL] 缺 $CXR_DATA/cxr_first/$f" >&2; exit 2; }
done
echo "  ✅ 三份 split csv 都在"

echo ""
echo "开始解码（预计 30~60 分钟，输出文件约 3.5 GiB）…"
echo "  中途会每 2000 张打一行进度；这一段是 CPU 活，不占 GPU。"
"$PY" "$REPO/scripts/make_cache.py" \
  --data "$CXR_DATA" \
  --out "$PAD320" \
  --size 320 \
  --workers "$WORKERS" \
  --pad
RC=$?
[ "$RC" -eq 0 ] || { echo "  [FAIL] make_cache 返回 $RC" >&2; exit "$RC"; }

# ---- 硬校验：图数必须与 v1_320 完全一致，否则索引就对不上 ----
echo ""
echo "校验：图数必须与 $CXR_CACHE_320 一致"
"$PY" - "$PAD320/meta.json" "$CXR_CACHE_320/meta.json" <<'PY'
import json, sys
a = json.load(open(sys.argv[1], encoding="utf-8"))
b = json.load(open(sys.argv[2], encoding="utf-8"))
ok = True
if a.get("n") != b.get("n"):
    print(f"  ❌ n 不一致：pad={a.get('n')} v1={b.get('n')}"); ok = False
for s in ("train", "valid", "test"):
    x, y = a.get("entries_by_split", {}).get(s), b.get("entries_by_split", {}).get(s)
    if x != y:
        print(f"  ❌ split {s} 图数不一致：pad={x} v1={y}"); ok = False
print(f"  {'✅' if ok else '❌'} n={a.get('n'):,} "
      f"train/valid/test = {a.get('entries_by_split')}")
print(f"  resize = {a.get('resize')}")
if a.get("n_errors"):
    print(f"  ⚠️ 解码失败 {a['n_errors']} 张（与 v1 对比一下，正常应该都是 0）")
raise SystemExit(0 if ok else 3)
PY
RC=$?
[ "$RC" -eq 0 ] || { echo "  [FAIL] 校验没通过 —— 不要拿这份缓存去训练" >&2; exit "$RC"; }

# ---- index.json 也必须逐字节一致（它决定索引 → 图片的映射）----
if cmp -s "$PAD320/index.json" "$CXR_CACHE_320/index.json"; then
  echo "  ✅ index.json 与 v1_320 逐字节一致（索引没有漂移）"
else
  echo "  [FAIL] index.json 与 v1_320 不一致 —— 索引漂移会让监督对错图，绝对不能训练" >&2
  exit 3
fi

echo ""
echo "======================================================================"
echo " ✅ 保长宽比缓存建好了：$PAD320"
echo " 现在可以提交作业了：bash experiments/batch_20261108_a/submit.sh"
echo "======================================================================"
