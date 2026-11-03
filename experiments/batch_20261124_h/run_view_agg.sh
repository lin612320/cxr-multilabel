#!/bin/bash
# batch_20261124_h —— 按体位做 study 内聚合（零参数转导轴，第二条）
#
# ============================ 为什么是这一批 ============================
#
# 2026-11-03 00:00 实测：subject 平滑 α=0.80 线上 **77.88**（+0.16），我给 77.80
# → 低估约 2 倍。原因是官方 valid 是 859 study / 228 患者 = 3.77 study/患者，
# 而线上 test 是 1,414 study / 136 患者 = **10.40**。组内均值在 test 上由 2.8 倍
# 多的邻居估出来，更稳，所以同一个 α 在 test 上更有效。
#
# 十次线上实测里**只有这一条是本地能预测线上的**；前面所有「换成员 / 改聚合 /
# 重训」的线上表现全是抽签（seed 双胞胎 −0.013 / −0.008 已经把这个判死）。
# 区别在于：**它的收益来自 test 自身的结构**，不是从 valid 上拟合出来的东西。
#
# 所以下一条同类、还没做过的 test 结构就是**体位**：
#   线上 test：AP 1090 / PA 402 / LATERAL 370 / LL 217 / 空 139
#   → 侧位（LATERAL + LL，同一体位的两种写法）587/2218 = **26.5%**
#   而 BASE_77.88.md 里记的另一条估算：test 68.5% AP-only vs 本地 46%。
#   这条我当时判它值 −0.02~0.03，但**从来没实测过**。这一批就是实测。
#
# 现在 study 内是把所有图等权平均。侧位是完全不同的投影，主要在正位上学到东西
# 的模型在侧位上系统性更差 —— 平均进去等于**稀释正位信号**。test 的侧位比例比
# valid 高，所以这个稀释在 test 上更重。
#
# 两组体位（src/dataset.py 的 VIEW_NAMES = AP/PA/LATERAL/LL/OTHER = 0..4）：
#   FRONTAL = AP(0) | PA(1)
#   LATERAL = LATERAL(2) | LL(3)     ← 同一体位的两种写法，必须合并
#   OTHER   = OTHER(4)
#
# 候选规则（零参数，只有 blend 的一个 w；同一规则作用于全部 10 类，不逐类选）：
#   frontal_only  只用正位，没有正位就退回全部
#   lateral_only  只用侧位（对照，预期很差）
#   drop_other    有正位或侧位时丢掉 OTHER
#   blend_w       w·正位均值 + (1−w)·侧位均值（只在两者都有的 study 上）
#
# 时间：采集 7 成员 × (1422 valid + 2218 test) × 2（hflip TTA）≈ 51k 次前向，
#       5090 上几分钟；加上两次扫描 ≈ **40–60 分钟**。
#
# 跑法（必须 sbatch）：
#   sbatch -p Students -N1 --gres=gpu:1 -c 4 --mem=16G --time=1:30:00 \
#     --wrap="bash experiments/batch_20261124_h/run_view_agg.sh"

set -uo pipefail

REPO=/home/scc/pb24010438/projects/cxr-multilabel
cd "$REPO" || exit 2

export CXR_DATA=/home/scc/pb24010438/projects/cxr-data/extracted
export CXR_PYTHON=/home/scc/pb24010438/projects/cxr-venv/bin/python
export PYTHONUNBUFFERED=1

OUT=results/batch_20261124_h
PROBS=$OUT/_probs
LOGS=$OUT/logs
mkdir -p "$LOGS" "$PROBS"

VALID_LABELS=$CXR_DATA/cxr_first/valid.csv
PERCLASS=ops/perclass_w02.json
BASE_CSV="11.03作业/提交_20261103/submission.csv"     # 线上 77.88
# 跨平台门卫：.gitattributes 是 `* text=auto eol=lf`，Windows 检出是 CRLF、
# Linux 检出是 LF。所以**必须先去 CR 再算 sha**，否则门卫在 Linux 上必挂。
BASE_SHA_LF=587e62b7917f892496494d9b9df6c1ed35f7b1bd01878f77dba08ba50b94476a
BASE_ROWS=14141

ts () { date '+%H:%M:%S'; }

echo "===== b1124h VIEW AGG ====="
echo "host=$(hostname) pwd=$PWD SLURM_JOB_ID=${SLURM_JOB_ID:-<无>} $(date '+%F %T')"

# ================================================================ 任务 0
echo ""
echo "===== 任务 0：前置门卫 ====="
need_flag () {
  grep -qF -- "$2" "$1" || { echo "[FAIL] $1 里找不到「$3」，是旧版，先 git pull"; exit 4; }
  echo "  [OK] $1 含「$3」"
}
for f in ops/view_agg.py scripts/collect_member_probs.py "$PERCLASS" "$VALID_LABELS" "$BASE_CSV"; do
  [ -s "$f" ] || { echo "[FAIL] 缺 $f"; exit 4; }
done
# 缺这两条 = 拉到的还是没体位支持的旧版，整批会静默变成「所有图都是 OTHER」
need_flag scripts/collect_member_probs.py 'view_idx'          '每图落盘体位'
need_flag scripts/collect_member_probs.py '__img_tta'         '图级 TTA 概率'
need_flag scripts/collect_member_probs.py 'load_view_map'     '传 view_map 进 CXRDataset'
need_flag ops/view_agg.py 'LATERAL = LATERAL(2) | LL(3)'      '侧位合并'
need_flag ops/view_agg.py 'VIEW_GROUPS'                       '体位分组'
need_flag ops/view_agg.py 'reproduction_check'                '复现校验'

echo "  底座 = $BASE_CSV"
B_SHA=$("$CXR_PYTHON" - "$BASE_CSV" <<'PY'
import hashlib, sys, pathlib
raw = pathlib.Path(sys.argv[1]).read_bytes()
print(hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest())
PY
)
[ "$B_SHA" = "$BASE_SHA_LF" ] || {
  echo "[FAIL] 底座 sha 不符：$B_SHA != $BASE_SHA_LF（这份必须是线上 77.88 那一件）"; exit 4; }
B_ROWS=$(wc -l < "$BASE_CSV")
echo "  [OK] 底座 sha(LF)=${B_SHA:0:16}…  行数 $B_ROWS"
[ "$B_ROWS" -eq "$BASE_ROWS" ] || { echo "[FAIL] 底座行数 $B_ROWS != $BASE_ROWS"; exit 4; }
echo "[OK] 依赖全在（6 条门卫）"

# 7 个部署成员（逐类表的并集，按出现顺序）
mapfile -t IDS7 < <("$CXR_PYTHON" -c "
import json
d = json.load(open('$PERCLASS', encoding='utf-8'))
pc = d.get('per_class_members') or d['perclass']['per_class_members']
seen = []
for v in pc.values():
    for m in v:
        if m not in seen:
            seen.append(m)
print('\n'.join(seen))
")
echo "  部署成员 ${#IDS7[@]} 个: ${IDS7[*]}"
[ "${#IDS7[@]}" -ge 1 ] || { echo "[FAIL] 逐类表里解析不出成员"; exit 4; }

# ================================================================ 任务 1
echo ""
echo "===== 任务 1：采 valid 图级概率（带体位 + hflip TTA）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" scripts/collect_member_probs.py \
  --run-ids "${IDS7[@]}" --split valid \
  --data-dir "$CXR_DATA" --cache-root "$HOME/projects/cxr-cache" \
  --batch-size 64 --workers 4 --save-image-level \
  --out "$PROBS/valid7_img.npz" \
  --tta-out "$PROBS/valid7_img_tta.npz" 2>&1 | tee "$LOGS/collect_valid.log"
RC=${PIPESTATUS[0]}
echo "  valid 采集 rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || { echo "[FAIL] valid 采集失败，把上面日志整段回传"; exit 4; }
for f in "$PROBS/valid7_img.npz" "$PROBS/valid7_img_tta.npz"; do
  [ -s "$f" ] || { echo "[FAIL] 没产出 $f"; exit 4; }
  echo "  [OK] $f ($(du -h "$f" | cut -f1))"
done

# 体位必须真的是多值 —— 全 OTHER 说明 view_map 没进去（这是本会话修过的真 bug）
"$CXR_PYTHON" - "$PROBS/valid7_img.npz" <<'PY' || exit 4
import sys, numpy as np
d = np.load(sys.argv[1], allow_pickle=True)
if 'view_idx' not in d.files:
    print("[FAIL] valid npz 里没有 view_idx"); sys.exit(4)
v = np.asarray(d['view_idx'])
u = {int(x): int((v == x).sum()) for x in sorted(set(v.tolist()))}
print(f"  valid 体位分布 {u}（0=AP 1=PA 2=LATERAL 3=LL 4=OTHER）")
if set(u) <= {4}:
    print("[FAIL] 体位全是 OTHER —— view_map 没传进 CXRDataset"); sys.exit(4)
sys.exit(0)
PY

# ================================================================ 任务 2
echo ""
echo "===== 任务 2：采 test 图级概率（带体位 + hflip TTA）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" scripts/collect_member_probs.py \
  --run-ids "${IDS7[@]}" --split test \
  --data-dir "$CXR_DATA" --cache-root "$HOME/projects/cxr-cache" \
  --batch-size 64 --workers 4 --save-image-level \
  --out "$PROBS/test7_img.npz" \
  --tta-out "$PROBS/test7_img_tta.npz" 2>&1 | tee "$LOGS/collect_test.log"
RC=${PIPESTATUS[0]}
echo "  test 采集 rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || { echo "[FAIL] test 采集失败，把上面日志整段回传"; exit 4; }
for f in "$PROBS/test7_img.npz" "$PROBS/test7_img_tta.npz"; do
  [ -s "$f" ] || { echo "[FAIL] 没产出 $f"; exit 4; }
  echo "  [OK] $f ($(du -h "$f" | cut -f1))"
done

# ================================================================ 任务 3
echo ""
echo "===== 任务 3：按体位聚合（**部署口径 = hflip TTA**）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/view_agg.py \
  --valid-npz "$PROBS/valid7_img_tta.npz" --valid-suffix __img_tta \
  --test-npz  "$PROBS/test7_img_tta.npz"  --test-suffix  __img_tta \
  --per-class-json "$PERCLASS" \
  --labels-csv "$VALID_LABELS" \
  --base-csv "$BASE_CSV" \
  --alpha 0.80 \
  --min-gain 0.0003 \
  --emit best \
  --out-dir "$OUT/tta" 2>&1 | tee "$LOGS/view_agg_tta.log"
RC=${PIPESTATUS[0]}
echo "  view_agg(TTA) rc=$RC 结束 $(ts)"
[ "$RC" -eq 0 ] || { echo "[FAIL] view_agg(TTA) 非零退出，把上面日志整段回传"; exit 4; }

# ================================================================ 任务 4
echo ""
echo "===== 任务 4：同样一遍但不带 TTA（敏感性：Δ 会不会随 TTA 变号）====="
echo "  开始 $(ts)"
"$CXR_PYTHON" ops/view_agg.py \
  --valid-npz "$PROBS/valid7_img.npz" \
  --test-npz  "$PROBS/test7_img.npz" \
  --per-class-json "$PERCLASS" \
  --labels-csv "$VALID_LABELS" \
  --base-csv "$BASE_CSV" \
  --alpha 0.80 \
  --min-gain 0.0003 \
  --emit none \
  --out-dir "$OUT/notta" 2>&1 | tee "$LOGS/view_agg_notta.log"
echo "  view_agg(noTTA) rc=${PIPESTATUS[0]} 结束 $(ts)"

# ================================================================ 任务 5
echo ""
echo "===== 任务 5：汇总 ====="
CANDS=$OUT/candidates.txt
: > "$CANDS"
"$CXR_PYTHON" - "$OUT" <<'PY' | tee "$LOGS/summary.log"
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
for tag in ("tta", "notta"):
    p = out / tag / "view_agg_report.json"
    if not p.exists():
        print(f"[{tag}] 没有报告"); continue
    d = json.loads(p.read_text(encoding="utf-8"))
    print("=" * 70)
    print(f"[{tag}]  suffix={d.get('valid_suffix')}  基线 valid macro {d['baseline_valid']:.6f}")
    cv = d.get("valid_composition") or {}
    ct = d.get("test_composition") or {}
    print(f"  valid 图 {cv.get('images')}")
    print(f"       只有正位 {cv.get('front_only')} / 只有侧位 {cv.get('lateral_only')}"
          f" / 两者都有 {cv.get('mixed')} / 全 OTHER {cv.get('other_only')}")
    if ct:
        print(f"  test  图 {ct.get('images')}")
        print(f"       只有正位 {ct.get('front_only')} / 只有侧位 {ct.get('lateral_only')}"
              f" / 两者都有 {ct.get('mixed')} / 全 OTHER {ct.get('other_only')}")
    print(f"  {'规则':<16}{'valid macro':>13}{'Δ':>13}")
    for r in d["rules"]:
        print(f"  {r['rule']:<16}{r['macro']:>13.6f}{r['delta']:>+13.6f}")
    b = d["best"]
    print(f"  → 最优 {b['rule']}  Δ={b['delta']:+.6f}")
    rp = d.get("reproduction_check")
    if rp:
        print(f"  复现校验：max|Δ|={rp.get('max_abs')}  exact={rp.get('exact')}"
              f"  sha={str(rp.get('sha256'))[:16]}")
    for c in d.get("candidates") or []:
        print(f"  ✅ 候选 {c['rule']} → {c['csv']}")
        print(f"     valid Δ={c['valid_delta']:+.6f}  α={c['alpha']}"
              f"  与底座 max|Δ|={c.get('max_abs_vs_base')}  sha={c['sha256'][:16]}")
PY

for f in "$OUT"/tta/attn_view_*.csv; do
  [ -s "$f" ] || continue
  sha256sum "$f" >> "$CANDS"
  echo "CANDIDATE	$f" >> "$CANDS"
done

{ echo "# batch_20261124_h —— 按体位做 study 内聚合"
  echo ""
  echo "时间 $(date '+%F %T')  HEAD=$(git rev-parse HEAD)"
  echo ""
  echo "## 背景"
  echo "  线上 77.88（α=0.80）。valid 3.77 study/患者 vs test 10.40 —— 转导轴是唯一"
  echo "  被证明本地能预测线上的方向。这一批是它的第二条：体位。"
  echo "  test 侧位（LATERAL+LL）587/2218 = 26.5%。"
  echo ""
  cat "$LOGS/summary.log" 2>/dev/null
  echo ""
  echo "## 候选"
  cat "$CANDS" 2>/dev/null || echo "(无)"
} > "$OUT/REPORT_batch20261124h.md"

echo ""
echo "===== 回传清单（就这些）====="
echo "  $LOGS/view_agg_tta.log      ← 本批最重要（体位构成 + 规则表 + 复现校验）"
echo "  $LOGS/summary.log"
echo "  $OUT/tta/view_agg_report.json"
echo "  $OUT/candidates.txt（若有件）"
echo "  失败才贴报错最后 30 行"
echo "===== b1124h DONE $(date '+%F %T') ====="
