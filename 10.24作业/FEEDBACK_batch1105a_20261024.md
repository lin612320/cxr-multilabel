# batch_20261105_a 执行反馈：8 个训练全成，任务 8（集成搜索）出 CSV 时崩

- 执行时间：2026-10-24 13:37 起（服务器时间），训练 13:38:51 → 15:07:26，集成 15:07:27 起
- 仓库：`~/projects/cxr-multilabel`，HEAD **7538d10**（与作业单要求一致）
- 作业：`Submitted batch job 111549`，`--array=0-8%1`，单作业串行
- 结论：**任务 0–7 全部 exit=0；任务 8 在「出 test 提交 CSV」这一步抛 KeyError，RC=3，`_ensemble/` 为空**
- 处置：按纪律停在这里，**未改任何文件、未重跑、未手工 sbatch、未上传 CSV、未推分支**

---

## 一、前置三项（提交前，全部通过）

| 检查 | 结果 |
|---|---|
| `df -h .` | 830T 可用（≥30GB） |
| `ops/selftest/run_selftest.py` | 通过 19 / 19，`SELFTEST PASSED`，RC=0 |
| `v1_320` / `v1_384` | 均在 `~/projects/cxr-cache/` 下 |

> 运维小注：第一次跑 selftest 时门卫报 `[FAIL] env.numpy 取不到实际值`，原因是网页 Shell 重连后 venv 掉了，`/usr/bin/python`（3.12.3）没有 numpy；`source ~/projects/cxr-venv/bin/activate` 后 19/19 全过。属环境问题，未动任何文件。

## 二、submit.sh 的【0】–【5】与提交（原样摘录）

```
【4】集成候选清单
  候选成员 14 个（应为 14 = 8 新 + 6 旧）
  ✅ 每一行都是合法 run_id（清单里没有注释或标题）
  ✅ 候选里没有医学权重 / test_matched / 蒸馏学生 / 已剔除的 g06
  ✅ 8 个新 config 全部在集成候选清单里

【5】数据与缓存
  ✅ 320 / 384 缓存与切分都在
  ✅ 旧成员的 test 概率在（但新成员没有，本批先只搜集成）

切分 md5: bb6f3d283154c2aee6cf898dd9db33cd（期望 bb6f3d283154c2aee6cf898dd9db33cd）
...
==============================================================
 已提交：Submitted batch job 111549
   任务 0-7  8 个全量训练 run（串行，约 60 分钟）
   任务 8       重搜合规集成（约 8 分钟，排在最后自动执行）
==============================================================
```

`--array=0-8%1` 生效：后续 `squeue` 见到 `111549_[1-8%1] PENDING (JobArrayTaskLimit)`。8 行配置逐字核对无异。

## 三、任务 0–7：8 个训练全部 exit=0

启动自查（8 个 run 逐个确认）：`训练增广: hflip=0.5` ×8、`grouped_batch：同一个 study 的所有图落在同一个 batch 里` ×8、`valid_official = True`、`train 30,344 图 / 18,513 study`、`valid 1,422 图 / 859 study`、结束时 `备查材料已落盘`。8 个日志**无** Traceback / RuntimeError / FileNotFoundError。

| # | run_id | 架构 @320 | seed | 最佳 epoch | macro_auc（官方 valid） | 起 → 止 | 墙钟 |
|---|---|---|---|---|---|---|---|
| 0 | i01_convnexttiny_full_e6_grouped_hflip_s42 | convnext_tiny | 42 | 5 | **0.7986570355** | 13:38:51 → 13:48:19 | 9m28s |
| 1 | i02_convnexttiny_full_e6_grouped_hflip_s7 | convnext_tiny | 7 | 5 | **0.7943287897** | 13:48:21 → 13:56:59 | 8m38s |
| 2 | i03_convnextsmall_full_e6_grouped_hflip_s42 | convnext_small | 42 | 5 | **0.7999359460** | 13:57:00 → 14:08:47 | 11m47s |
| 3 | i04_efficientnetv2s_full_e6_grouped_hflip_s42 | efficientnet_v2_s | 42 | 5 | **0.8009917509** | 14:08:48 → 14:22:46 | 13m58s |
| 4 | i05_efficientnetv2s_full_e6_grouped_hflip_s7 | efficientnet_v2_s | 7 | 6 | **0.8038904134** | 14:22:47 → 14:35:48 | 13m01s |
| 5 | i06_densenet121_full_e6_grouped_hflip_s7 | densenet121 | 7 | 5 | **0.7962597737** | 14:35:49 → 14:46:03 | 10m14s |
| 6 | i07_densenet201_full_e6_grouped_hflip_s42 | densenet201 | 42 | 6 | **0.7986172531** | 14:46:04 → 15:01:28 | 15m24s |
| 7 | i08_resnet50_full_e6_grouped_hflip_s7 | resnet50 | 7 | 5 | **0.7915874474** | 15:01:29 → 15:07:26 | 5m57s |

全部 6/6 epoch 跑满（逐个核对 `[epoch 6/6]` 与 `已存 epoch_06.pth`）。任务 8 启动前 8 个目录各已落 `metrics.json` / `provenance.json` / `checkpoints.jsonl` / `val_pred.npz`（8/8/8/8）。

**对判据 1（单模 ≥ k04 = 0.8011）**：8 个里只有 **i05 = 0.8039** 过线（1/8）；i04 = 0.8010 差 0.0001。架构排序上 effv2s > convnext_small ≈ convnext_tiny > densenet201 ≈ densenet121 > resnet50，与 fold-0 的大致排序一致。

## 四、任务 8：搜索跑完了，出 CSV 时崩（原样）

启动与成员加载正常：`[ens] 候选成员 = 14 个（8 新 + 6 旧）`，14/14 全部 ✅（含 8 个新成员的 fp16 体积与 ckpt_val，逐条与各自 metrics 一致）。

单个成员三口径（官方 valid 859 study；无 PA 537，62.5%）：

```
run_id                                            全体     无PA     含PA  fp16MB
i01_convnexttiny_full_e6_grouped_hflip_s42    0.7987  0.7456  0.8672    53.1
i02_convnexttiny_full_e6_grouped_hflip_s7     0.7943  0.7365  0.8708    53.1
i03_convnextsmall_full_e6_grouped_hflip_s42   0.7999  0.7437  0.8751    94.3
i04_efficientnetv2s_full_e6_grouped_hflip_s42  0.8010  0.7516  0.8642    38.5
i05_efficientnetv2s_full_e6_grouped_hflip_s7  0.8039  0.7487  0.8692    38.5
i06_densenet121_full_e6_grouped_hflip_s7      0.7963  0.7418  0.8648    13.3
i07_densenet201_full_e6_grouped_hflip_s42     0.7986  0.7452  0.8627    34.5
i08_resnet50_full_e6_grouped_hflip_s7         0.7916  0.7367  0.8584    44.9
g02_effv2s_320_e10_s42_full                   0.7980  0.7398  0.8738    38.5
g04_densenet201_320_e10_s42_full              0.7981  0.7466  0.8639    34.5
k01_convnext_t_320_e25_s7_full                0.7950  0.7507  0.8436    53.1
k04_convnext_s_320_e25_s42_full               0.8016  0.7552  0.8674    94.3
m02_convnext_t_ssl_320_e10_s42_full           0.8020  0.7465  0.8725    53.1
n01_resnet50_imagenet_320_e10_s7_full         0.7896  0.7332  0.8628    44.9
```

搜索本身跑完了：

```
开始搜索：14 个成员 → 全子集 2^M-1  （预算 500 MB，按 fp16）
  合法子集（含体积约束）15340 个

Top 候选（主目标 = 全体 valid macro-AUC）
       全体      无PA      含PA    obj_B  fp16MB  成员
   0.8151   0.7681   0.8772   0.8090   273.6  5个: i05,g04,k01,k04,m02
   0.8149   0.7681   0.8765   0.8088   312.1  6个: i04,i05,g04,k01,k04,m02
   0.8149   0.7668   0.8791   0.8089   312.1  6个: i05,g02,g04,k01,k04,m02
   0.8147   0.7670   0.8764   0.8080   308.1  6个: i05,i07,g04,k01,k04,m02
   0.8147   0.7661   0.8788   0.8084   356.9  7个: i05,g02,g04,k01,k04,m02,n01
   0.8147   0.7669   0.8785   0.8088   350.6  7个: i04,i05,g02,g04,k01,k04,m02
   0.8147   0.7662   0.8776   0.8080   356.9  7个: i05,i08,g02,g04,k01,k04,m02
   0.8147   0.7692   0.8750   0.8089   220.5  4个: i05,g04,k01,k04
   0.8146   0.7674   0.8778   0.8088   297.5  6个: i04,i05,g02,g04,k01,k04
   0.8146   0.7690   0.8753   0.8088   259.0  5个: i04,i05,g04,k01,k04
Traceback (most recent call last):
  File "/home/scc/pb24010438/projects/cxr-multilabel/scripts/search_ensemble_clean.py", line 315, in <module>
    sys.exit(main())
             ^^^^^^
  File "/home/scc/pb24010438/projects/cxr-multilabel/scripts/search_ensemble_clean.py", line 284, in main
    avg = np.mean([tp[f"{rid}__probs"] for rid in sel["members"]], axis=0)
                   ~~^^^^^^^^^^^^^^^^^
  File "/home/scc/pb24010438/projects/cxr-venv/lib/python3.12/site-packages/numpy/lib/_npyio_impl.py", line 243, in __getitem__
    raise KeyError(f"{key} is not a file in the archive") from None
KeyError: 'i05_efficientnetv2s_full_e6_grouped_hflip_s7__probs is not a file in the archive'
[INTERNAL] KeyError: 'i05_efficientnetv2s_full_e6_grouped_hflip_s7__probs is not a file in the archive'

[FAIL] run_ensemble.sh 在第 45 行异常退出（RC=3）—— 集成搜索没做完
```

- `ls -lh results/batch_20261105_a/_ensemble/` → **空**（total 0），连 `ensemble_report.json` 都没有
- `grep -h "候选成员" cxrI_111549_8.log` → `14 个（8 新 + 6 旧）` ✅
- `grep -h "Top 候选" -A 12` → 见上 ✅
- 作业已结束：`squeue -u $USER` 无本用户作业

**对判据 2（集成 ≥0.8146、无PA > 0.7669）**：搜索层面最好 **0.8151 / 无PA 0.7681**，两条都过；但**这只是一个验证集上的子集搜索结论，没有 CSV，不能提交**。而且 5 个成员里 4 个是旧成员（g04/k01/k04/m02），新成员只进了 i05 一个 —— 新批次对集成的增量其实很小。

## 五、根因（只读诊断，未改）

`experiments/batch_20261105_a/run_ensemble.sh` 第 24–26 行：

```bash
# 上一批的 test 概率（14 个成员里只有 6 个旧成员在它里面；新成员没有缓存，
# 所以本批**先只搜集成、不出 submission.csv**，等确定配方后再单独跑一次
# test 推理。这里把路径传进去，能出就出，不能出脚本自己会跳过。）
TEST_PROBS="$REPO/results/batch_20261103_a/_infer/test_probs_clean.npz"
```

脚本的意图是「出不了就跳过」，但 `scripts/search_ensemble_clean.py` **没有实现跳过**：

- 第 272 行 `tp = np.load(args.test_probs, allow_pickle=True)` 无条件加载
- 第 284 行 `avg = np.mean([tp[f"{rid}__probs"] for rid in sel["members"]], axis=0)` 无条件按成员名取 key
- 全文只有 argparse help 里一处 `test_probs`，**没有任何 missing-key 兜底**

该 npz 里实际只有 17 个**旧**成员的 `<run_id>__probs`（g01–g04、g06、h01–h03、k01–k04、f01、f02、n01、m01、m02），**没有 i01–i08**——8 个新成员本批只做了训练，没跑 test 推理，所以不可能有 key。Top-1 子集恰好含 i05，于是第一轮取 key 就炸。

第二层问题：出 CSV 的循环写在第 284 行附近，而 `ensemble_report.json` 的 `report` 字典在**循环之后**才构造，所以崩溃时 `_ensemble/` 什么都没留下 —— 搜索白算了一遍（只在 train.log 里留了 Top-10 文本）。

## 六、建议修法（未执行，等你和林子航定）

任选其一：

1. 在 `search_ensemble_clean.py` 出 CSV 前先做可用性检查，缺 key 就跳过并打印提示：
   ```python
   missing = [rid for rid in sel["members"] if f"{rid}__probs" not in tp.files]
   if missing:
       print(f"[skip] {tag}: 缺 test 概率 {missing}，不出 submission.csv")
       continue
   ```
2. 给脚本加 `--no-test-submission`（或让 `--test-probs` 变为可选），`run_ensemble.sh` 本批直接不带它。
3. 另外建议把 `report` 的构造与写盘提到出 CSV **之前**，这样即使 CSV 失败，搜索结论也留得住。

若要让新成员进提交，还需要单独跑一次 test 推理把这些 `<run_id>__probs` 落到一个 npz 里。

## 七、我做了什么 / 没做什么

- 做了：`git fetch/checkout main/pull` 到 7538d10、磁盘/selftest/缓存三项前置、`bash experiments/batch_20261105_a/submit.sh`（一次，无中断）、启动后 5 分钟四项 grep、8 个 run 逐 ep 监控到 15:07:26、任务 8 三条确认命令、只读取证（archive key 列表、脚本 272/284 行、run_ensemble.sh 24–26 行）
- 中间运维波折（都不影响作业）：网页 Shell 的 WS 三次静默断连（readyState=1 但零帧）与一次 pty 退出，均用 re-navigate + initScript 重挂并 `echo ALIVE` 验证；venv 掉了两次，重连后重新 `source`
- 没做：未改 `src/`、未改 `submit.sh`、未改 `configs/`、未改 `ensemble_members.txt`、未改 `run_ensemble.sh`/`search_ensemble_clean.py`、未重跑任务 8、未手工 sbatch、未删任何 `epoch_*.pth`、未上传 CSV、未推任何分支、未碰其他批次
