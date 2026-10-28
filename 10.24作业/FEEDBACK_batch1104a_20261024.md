# batch_20261104_a 前置检查失败反馈（未提交，零作业）

- 执行时间：2026-10-24 10:0x（服务器时间 09:57 起）
- 仓库：`~/projects/cxr-multilabel`，HEAD **b402c74c7e19fe1e234de0b2bd3ed806553d24a9**（`git pull` 自 6666e08 快进，父提交含 `fdfbeae`）
- 结论：**submit.sh 在【4】集成候选清单被判 [FAIL]，未提交任何作业**（squeue 只有表头，日志无 `Submitted batch job`）
- 处置：按纪律停在这里，**未改任何文件、未改脚本、未手工 sbatch**

## 一、提交前的前置检查（全部通过）

| 检查 | 结果 |
|---|---|
| `df -h .` | 829T 可用（≥30GB） |
| `ops/selftest/run_selftest.py` | 通过 19 / 19，`SELFTEST PASSED`，RC=0 |
| `v1_320` / `v1_384` | 均在 `~/projects/cxr-cache/` 下 |
| `results/batch_20261103_a/_infer/test_probs_clean.npz` | 在，608K（Oct 23 23:47） |
| `experiments/batch_20261104_a/` | `submit.sh` `job.sh` `run_ensemble.sh` `ensemble_members.txt` 齐全 |
| `configs/` | 9 个 yaml，h01…h09 齐全 |
| 候选成员数（排除注释与空行） | **16** |

## 二、submit.sh 完整输出（原样）

```
======================================================================
 提交 batch_20261104_a · 短轮 × grouped 复验 + 合规集成搜索（一个作业）

  任务 0..8  训练（fold-0，ConvNeXt-Tiny @320，ImageNet）
   h01 grouped e10 s7        grouped 复验（种子2）
   h02 grouped e10 s2024     grouped 复验（种子3）
   h03 e6 不grouped          短轮对照
   h04 grouped e6            grouped + 短轮
   h05 e6 hflip              短轮 + 翻转（对照）
   h06 grouped e6 hflip      最可能的出货配方
   h07 h06 + RRC + Cutout    强增强能不能补回含PA
   h08 grouped e6 一致性      一致性在短轮下有没有用
   h09 grouped e6 hflip s7   h06 的第二种子
  任务 9     合规集成搜索（16 个干净成员，≤500MB/fp16，出 submission）
======================================================================

【0】自身静态检查：禁止「命令替换里裸用 grep」
  ✅ 没有「命令替换裸用 grep」

【1】代码前置检查
  ✅ src/train.py 含 'grouped_batch'
  ✅ src/train.py 含 'study_equal'
  ✅ src/train.py 含 'view_consistency'
  ✅ src/train.py 含 'class GroupedStudyBatchSampler'
  ✅ src/train.py 含 'AUG_KEYS'
  ✅ src/train.py 含 'sha256_file'
  ✅ src/train.py 含 'provenance'
  ✅ src/dataset.py 含 'rrc_min'
  ✅ src/dataset.py 含 'cutout'
  ✅ scripts/search_ensemble_clean.py 含 'search_ensemble_clean'

【2】合规硬闸必须真的会拦
  ✅ 医学权重 BioViL      被拦=True 跑完=False
  ✅ 医学权重 XRV         被拦=True 跑完=False
  ✅ test_matched     被拦=True 跑完=False
  ✅ 干净配置对照           被拦=False 跑完=True
  ✅ 该拦的全拦住，干净配置没被误拦

【3】config 合法性（无禁用项、无双层花括号、路径变量已定义）
  ✅ 没有双层花括号
  ✅ configs 全部合法

【4】集成候选清单
  候选成员 16 个（应为 16，已剔除 g06）
  [FAIL] 候选里混进了脏成员或被剔除的 g06
    4:# 排除：任何 init_from: weights/{biovil,xrv,mocoxr}*、任何 resample: test_matched、
    7:# ⚠️ 2026-10-23 从候选里**剔除** g06_swinv2t_320_e10_s7_full：

【5】数据与缓存
  ✅ 上一批的 test 概率在（集成任务会直接出 submission.csv）
  ✅ 320 / 384 缓存与切分都在

[FAIL] 前置检查未通过，未提交
```

## 三、根因

`experiments/batch_20261104_a/submit.sh` 第 186 行左右：

```bash
if grep -qE 'biovil|xrv|mocoxr|_rs_full|distill5|distill6|g06_swinv2t' "$MEM"; then
```

这条 grep 扫的是**整个文件，包括 `#` 注释行**。而 `ensemble_members.txt` 自身的文件头注释（第 4 行、第 7 行）里就写着这些被禁关键词：

- 第 4 行：`# 排除：任何 init_from: weights/{biovil,xrv,mocoxr}*、任何 resample: test_matched、`
- 第 7 行：`# ⚠️ 2026-10-23 从候选里**剔除** g06_swinv2t_320_e10_s7_full：`

所以这条检查**必然失败**——它在拦自己的说明书，与成员本身是否干净无关。

注意对比：同一段里统计成员数用的是 `grep -vcE '^\s*#|^\s*$'`，**已正确排除注释与空行**，所以先打印出的「候选成员 16 个」是对的。两个 grep 的过滤口径不一致才是 bug。

第 4 行同时含 `test_matched`，第 7 行含 `g06_swinv2t`，两条都足以触发。

## 四、证据

- `ensemble_members.txt` 为**仓库原样、无本地改动**：`git status --porcelain experiments/batch_20261104_a/` 输出为空；该文件最后改动提交为 `fdfbeae9be647a49ec911ac2a29410a67a19fc88`（Chunxiao，Sat Oct 24 00:40:49 2026 +0800）
- 16 个成员 ID 本身干净（g01/g02/g03/g04、h01/h02/h03、k01…k04、f01/f02、n01、m01/m02），无 biovil/xrv/mocoxr/distill/g06
- 无作业提交：`squeue -u $USER` 只有表头；`/tmp/submit1104.log` 无 `Submitted batch job`

## 五、建议修法（未执行，等你确认）

把两处候选 grep 都改成"先剔注释和空行"：

```bash
if grep -vE '^\s*#|^\s*$' "$MEM" | grep -qE 'biovil|xrv|mocoxr|_rs_full|distill5|distill6|g06_swinv2t'; then
    echo "  [FAIL] 候选里混进了脏成员或被剔除的 g06" >&2
    grep -vE '^\s*#|^\s*$' "$MEM" | grep -nE 'biovil|xrv|mocoxr|_rs_full|distill5|distill6|g06_swinv2t' | sed 's/^/    /' >&2
    FAIL=1
```

（或改成拿 16 个 ID 与白名单逐条比对。两种都可以，选你顺手的那版。）

## 六、另一处观察（不是这次失败的原因，但会影响你的预期）

【2】合规硬闸是**真跑** `python -m src.train` 四次（每例一次，含一次干净配置的 1-epoch 迷你训练），本例首次冷启动实测 **约 4 分钟**（4 个用例各 40~90 秒）。因为 python 输出是块缓冲，四个 ✅ 会在这段结束时**一次性**刷出来，中途看日志像是卡住了 —— 它没有卡。以后看到【2】停一会儿属正常。

## 七、我做了什么 / 没做什么

- 做了：`git checkout main && git pull`（6666e08 → b402c74）、磁盘/selftest/缓存/文件数四项前置、两次执行 `bash experiments/batch_20261104_a/submit.sh`
- 偏差一处：第一次是前台执行，看到【2】两分钟没输出（实为块缓冲），我发了 Ctrl-C 中断，日志里留下一条 `KeyboardInterrupt`；那次**没有走到【4】、也没有提交任何作业**。随后改为 `nohup ... </dev/null &` 后台重跑，才有了上面这份完整输出。两次都没有提交。
- 没做：未改 `src/`、未改 `submit.sh`、未改 `configs/`、未改 `ensemble_members.txt`、未手工 sbatch、未删任何 `epoch_*.pth`、未触碰任何其他批次
