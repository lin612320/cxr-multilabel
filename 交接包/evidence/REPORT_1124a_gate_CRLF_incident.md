# batch_20261124_a 提交前核对：底座 sha 门卫必然失败（作业未提交）

日期：2026-10-28　仓库 HEAD：`972f695`（2026-10-28 20:30:25 +0800）
脚本：`experiments/batch_20261124_a/run_smooth_seed.sh`（525 行）

---

## 0. 一句话结论

**没有 sbatch。** 任务 0 的底座 sha 门卫在任何一次 `git checkout` 下都必然失败：脚本要求
`BASE_CSV` 的 sha 前缀是 `e13a0b3f17f76e26`，而仓库里的 `submission77.71.csv` 是
`10ecd8038cc381c3…`。差异**不是内容、不是浮点、不是行数**，而是 `.gitattributes` 的
`* text=auto eol=lf` 把上传时的 CRLF 归一成了 LF（每行少 1 字节，共 14,141 字节）。

但**管线本身是好的**：`subject_smooth.py --alpha 1.0` 输出的 sha 正是
`e13a0b3f17f76e265c26400b6f8db34f86550d65b305bd8179d632733ed4d8d6` —— 也就是
`10.27作业/提交_20261027/alt_candidates.json` 里 tag A（`altA.csv`，w01→w02）记录的
**线上 77.71 上传件字节**。所以这是**门卫判据错**，不是平滑脚本坏（同类事故第三次：
前两次是 `grep -c "no_prob"`、`grep -c "convnext_large"`，第三次是 `ls | wc -l`）。

如果按原命令提交：**数秒内 exit 4（L130）**，不会进入训练。
即便只放行任务 0，任务 7（L432 `[ "$CTRL_SHA" = "$BASE_SHA" ]`）也会在
**约 3 小时训练之后**再 exit 4 —— 两个判据是同一个根因。

---

## 1. 事实与状态

| 项 | 值 |
|---|---|
| 仓库 HEAD | `972f695`（pull `9d9ae32..972f695` 已完成，129 files / 243,779 insertions） |
| 作业 | **未提交**，无 SLURM_JOB_ID |
| 仓库改动 | 无（未改脚本/config/split/predict.py，未改任何数据文件） |
| 107493_2 | 未触碰 |
| 新产物 | 远端只有 `/tmp/ctrl_identity.csv`（538,781 B，`e13a0b3f…`）与 `/tmp/cc1124.log` |
| 门卫预演 | split md5 ✅；缓存内容校验 rc=0 ✅；两份 config / SSL 权重 / 两个 npz / ops 四件套 ✅ |
| 唯一阻塞 | `BASE_SHA`（`10ecd8…`）≠ `BASE_SHA_EXPECT`（`e13a0b3f…`） |

---

## 2. 证据 A：脚本门卫原文（`sed -n '118,136p'`）

```bash
[ "$SPLIT_MD5" = "bb6f3d283154c2aee6cf898dd9db33cd" ] || { echo "[FAIL] split md5 不符"; exit 4; }

echo ""
echo "--- 本轮工具与素材 ---"
for f in ops/subject_smooth.py ops/gen_prob_csv.py ops/force_swap.py \
         "$PERCLASS" "$BASE_CSV" "$VALID_LABELS"; do
  [ -s "$f" ] && echo "[OK] $f" || { echo "[FAIL] 缺 $f"; exit 4; }
done
BASE_SHA=$(sha256sum "$BASE_CSV" | awk '{print $1}')
echo "底座 sha256=$BASE_SHA"
case "$BASE_SHA" in
  ${BASE_SHA_EXPECT}*) echo "[OK] 底座是线上 77.71 那一份" ;;
  *) echo "[FAIL] 底座 sha 不是 77.71（期望前缀 $BASE_SHA_EXPECT），拒绝继续"; exit 4 ;;
esac
```

常量（L78-79）：

```bash
BASE_CSV="10.27作业/提交_20261027/submission77.71.csv"
BASE_SHA_EXPECT="e13a0b3f17f76e26"          # 线上 77.71 那份的前 16 位
```

任务 7 的第二处（L428-437）：

```bash
"$CXR_PYTHON" ops/subject_smooth.py --base-csv "$BASE_CSV" --alpha 1.0 \
  --out "$OUT/submission_control.csv" 2>&1 | tee "$LOGS/control.log"
CTRL_SHA=$(sha256sum "$OUT/submission_control.csv" | awk '{print $1}')
if [ "$CTRL_SHA" = "$BASE_SHA" ]; then
  echo "  [OK] control 逐字节 == 77.71（管线完整）"
else
  echo "  [FAIL] control 与 77.71 不同！sha=$CTRL_SHA 期望 $BASE_SHA —— 平滑脚本有问题"
  exit 4
fi
```

---

## 3. 证据 B：底座 vs 控制组的字节关系（实测）

对仓库里的底座跑恒等重算：

```
python ops/subject_smooth.py \
  --base-csv "10.27作业/提交_20261027/submission77.71.csv" \
  --alpha 1.0 --out /tmp/ctrl_identity.csv
```

工具自报：

```
组 1,360  单元素组 110  最大 subject 620 study
0 / 14,140 行改变（0.0%）
[WARN] alpha=1 逐字节不同，最大|Δ|=0.000e+00（仅写出精度，可接受）
单 study 的 subject 被改动的行 = 0（必须为 0）
```

字节级对比（Python，`CR=bytes([13])`）：

```
base        524640  10ecd8038cc381c3  cr=0
ctrl        538781  e13a0b3f17f76e26  cr=14141
ctrl_nocr   524640  10ecd8038cc381c3
eq_after_strip True
```

结论：**控制组 = 底座 + 每行一个 CR**。去掉 CR 后与底座逐字节相同、sha 完全相同。
差值 538,781 − 524,640 = **14,141 B**，正好等于行数 14,141 × 1。

`subject_smooth.py` 的写出端（L92-99）用 `open(..., newline="")` + `csv.writer`，
`csv.writer` 默认 `lineterminator="\r\n"`，所以输出恒为 CRLF；`gen_prob_csv.py`（L176-182）
同理。底座那份是 LF，不是这两个工具写的。

---

## 4. 证据 C：`e13a0b3f…` 是什么文件

`10.27作业/提交_20261027/alt_candidates.json`：

```json
{
  "tag": "A",
  "path": "10.27作业\\提交_20261027\\altA.csv",
  "sha256": "e13a0b3f17f76e265c26400b6f8db34f86550d65b305bd8179d632733ed4d8d6",
  "bytes": 538781,
  "rows": 14140,
  "why": "同架构只换 seed（42→7），体积完全不变",
  "swap": "w01 → w02",
  "union_mb": 479.11
}
```

`ops/perclass_w02.json` 开头：

```json
{
  "_comment": "现方案 77.71 的逐类成员表（w02 版）。… 77.71 的底座用的就是 w02，逐类表必须与底座同版本…",
  "base_csv": "10.27作业/提交_20261027/submission77.71.csv",
  "base_sha256_prefix": "e13a0b3f17f76e26",
  "official_valid_auc_all": 0.8223656340184344,
}
```

即：`e13a0b3f…` = **altA.csv**（w01→w02 替换件）= 线上 77.71 的上传字节；
仓库里那份 `submission77.71.csv` 是它的 **LF 归一版本**，数值完全一致（`eq_after_strip True`）。
`altA.csv` 本身**不在仓库里**（目录只有 alt2_X1..X8、altC、submission、submission1、
submission77.71、submit_k01toc02 与两个 json）。

---

## 5. 证据 D：根因 —— `.gitattributes` 的 `eol=lf`

```
$ cat .gitattributes
# 统一换行符：仓库内存 LF，检出时按平台转换
* text=auto eol=lf
...

$ git check-attr -a -- '10.27作业/提交_20261027/submission77.71.csv'
... : text: auto
... : eol: lf

$ git cat-file -s HEAD:'10.27作业/提交_20261027/submission77.71.csv'
524640
```

所以任何带 CRLF 的提交件（含 altA）在入库时都会被归一成 LF，
**`e13a0b3f…` 这一串字节在仓库的检出里不可能存在**。门卫把它当底座文件的 sha 来要求，
是一个结构上不可满足的条件。

同类副产物：`submit_k01toc02.csv` 现在也是 524,640 B / `575d546e…`（LF 归一），
与当初记录的 538,781 B / `91f84ac7…` 不同 —— 同一根因，不是文件损坏，
数值内容一致，上传不受影响（判题按 CSV 解析，不认换行符）。

---

## 6. 影响面

| 位置 | 判据 | 结果 |
|---|---|---|
| 任务 0 L126-130 | `sha256($BASE_CSV)` 前缀 == `e13a0b3f17f76e26` | **必然 exit 4，数秒内** |
| 任务 7 L432 | `CTRL_SHA == BASE_SHA` | 控制组 CRLF（538,781）vs 底座 LF（524,640）→ **训练 3 小时后 exit 4** |

`force_swap.py` **不**校验底座 sha（L111 只打印），下游不受影响。

---

## 7. 其余前置全绿（逐项实测）

```
split md5        bb6f3d283154c2aee6cf898dd9db33cd  ✅（脚本期望值相同）
缓存 v1_320      check_cache.py rc=0
                 meta.n=33,984 size=320 dtype=uint8
                 entries_by_split 合计 33,984 == n（train:30,344 / valid:1,422 / test:2,218）
                 index.json 记录数 33,984
                 stats_train mean=0.492905 std=0.293502（非 0）
                 images.npy (33984,320,320) uint8，3,479,961,600 + 128 = 3,479,961,728 B ✅
G04_CFG          experiments/batch_20261021_b/configs/g04_densenet201_320_e10_s42_full.yaml（845 B）
M02_CFG          experiments/batch_20261025_b/configs/m02_convnext_t_ssl_320_e10_s42_full.yaml（1,056 B）
m02 init_from    results/ssl/cnx_t_ssl.pth（111,347,083 B）✅ 在
valid_all.npz    results/batch_20261122_a/_probs_all/valid_all.npz（427,627 B）✅
test_all.npz     results/batch_20261122_a/_probs_all/test_all.npz（658,435 B）✅
valid.csv        cxr-data/extracted/cxr_first/valid.csv（87,666 B）✅
ops 四件套       subject_smooth.py / gen_prob_csv.py / force_swap.py / check_cache.py ✅
perclass_w02.json 2,082 B ✅
```

`check_cache.py` 已按内容校验（meta.n/size、entries_by_split 求和、index 条数 == n、
stats 非 0、images.npy shape/dtype/字节闭合，头长反推 10–1024），**不再数文件个数** ——
1120a 那次 `ls | wc -l < 10` 的误挡确认已修好，本轮实测 rc=0。

脚本内其余写死判据与任务书一致：`make_twin` 去注释 diff==2 行、
`train_images==30344`、平滑 `PASS_SMOOTH_DELTA=5e-4`、单模 `PASS_AUC_DELTA=0.002`。

---

## 8. 最小修复建议（owner，两处，不碰数据）

```bash
# L79 附近新增
UPLOADED_SHA="e13a0b3f17f76e265c26400b6f8db34f86550d65b305bd8179d632733ed4d8d6"

# L126-130：底座改语义校验（行数/study 数/每 study 10 类/概率范围），sha 只打印不拦截
# 或退一步：BASE_SHA_EXPECT="10ecd8038cc381c3"   # LF 检出后的真实 sha

# L432：把「控制组复现上传件」作为唯一硬判据
if [ "$CTRL_SHA" = "$UPLOADED_SHA" ]; then
```

理由：控制组的语义就是「平滑管线能否逐字节复现线上 77.71」，
目标值应当是**上传件** `e13a0b3f…`，而不是仓库里被 git 归一过的底座。
本轮已实测 `CTRL_SHA == e13a0b3f…` 成立 —— 修完后这两个门卫都会通过。

不建议的两条：
- 给 `*.csv` 加 `-text` 把 CRLF 塞回仓库：破坏 `eol=lf` 统一策略，且 altA 本体已不在仓库；
- 只把 `BASE_SHA_EXPECT` 改成 `10ecd8…`：任务 0 能过，但任务 7 的
  `CTRL_SHA == BASE_SHA` 仍会失败（CRLF vs LF），3 小时后才炸。

---

## 9. 为什么不按原命令提交

- 任务 0 在数秒内 `exit 4`，不会进入训练，提交只会烧一次排队（1120a 已有先例）；
- 已用等价手工命令完成门卫预演，证据比「提交后看它失败」更完整；
- 门卫阻塞纪律：不绕过、不改仓库脚本，停下原样回传。

若需要「等价手工路线」（不提交、在 `/tmp` 复制脚本只改上面两处判据后跑，不动仓库），
需要你明确点头后再做。

---

## 10. 边界

- 未提交作业；未改仓库任何文件；未碰 `107493_2`。
- 唯一远端新产物：`/tmp/ctrl_identity.csv`（538,781 B，`e13a0b3f…`）、`/tmp/cc1124.log`。
- 本报告未对「平滑在 valid 上 Δ≥5e-4」「单模 Δ≥0.002」做任何预判——那两个判据要等作业真跑完。
- 附带的提醒：`subject_smooth.py` 的分组统计自报「组 1,360 / 单元素组 110 / 最大 subject 620 行」，
  与任务书里「136 subject」不是同一口径（脚本按 (subject, class) 分组、行数计），
  修完门卫正式跑时建议在 `smooth_grid.log` 里核对这一行是否符合预期。

## 文件清单

```
REPORT_batch20261124a_gate_20261028.md   本报告
evidence/01_gate_block.txt               脚本 L118-136 原文
evidence/02_base_vs_control.txt          恒等重算与字节对比的原始输出
evidence/03_alt_candidates.json          altA 记录（e13a0b3f 的来源）
evidence/04_perclass_w02_head.txt        perclass 表头（base_sha prefix）
evidence/05_gitattributes.txt            .gitattributes + check-attr + blob 大小
evidence/06_dir_listing.txt              10.27作业/提交_20261027 目录清单
evidence/07_cache_check.txt              check_cache.py 完整输出（rc=0）
evidence/08_split_md5.txt                split md5
evidence/09_prereq_inventory.txt         configs / init_from / npz / ops 清单
evidence/10_script_header_tail.txt       脚本头尾（判据与产物生成）
```
