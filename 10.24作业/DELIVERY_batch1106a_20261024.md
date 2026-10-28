# batch_20261106_a 执行回执（job 111962，8/8 exit=0，2 份 submission.csv 已产出）

- 执行时间：2026-10-24 18:14–19:18（服务器时间）
- 仓库：`~/projects/cxr-multilabel`，HEAD **`c061cbb08e2b27401de461f7e4ab2fb097b0de95`**（`git pull` 后，≥ 作业单要求 38aa5b6）
- 结论：**一个作业 111962，数组 0-7%1 串行，8/8 `exit=0`；6 个训练全部完成，任务 6 收集 14 成员 test 概率成功，任务 7 集成搜索并产出 2 份 CSV**
- 复现验收点：**通过**——`{i05,g04,k01,k04,m02}` 重算 **0.81514 / 无PA 0.76812 / 273.56 MB**，与作业单要求的 0.8151 / 0.7681 / 273.6 完全一致

## 一、提交前置（全绿）

| 检查 | 结果 |
|---|---|
| `df -h` | 829T 可用（≥30GB） |
| `run_selftest.py` | `SELFTEST PASSED`（source venv 后 19/19） |
| `v1_320` 缓存 | 在 |
| `git pull` | 拉到 `c061cbb` |
| `experiments/batch_20261106_a/` | `submit.sh` `job.sh` `run_collect.sh` `run_ensemble.sh` `ensemble_members.txt` `ensemble_members.notes.md` 齐全 |
| `configs/` | 6 个 yaml（s01–s04 / t01 / t02） |
| `ensemble_members.txt` | 14 行纯 run_id、零注释 |

`submit.sh` 各闸门输出（与作业单预期逐项一致）：

- 【0】`✅ 没有「命令替换裸用 grep」` + ℹ️ 说明
- 【1】**12 行 ✅**（含 `supcon_loss` / `attach_supcon` / `_sd_for_save` / `_load_ckpt` 四条 SupCon 检查）
- 【2】5 个用例：BioViL / XRV / test_matched / supcon+mixup 互锁 均 `被拦=True 跑完=False`；干净配置 `被拦=False 跑完=True`
- 【2b】SupCon 端到端冒烟 4 ✅：冒烟跑完（含 `supcon_hard` 分支）/ 日志有 `[supcon] term=` / `best.pth` 不含 `proj.*` / 推理侧 `strict=True` 加载成功
- 【3】`✅ 没有双层花括号` + `✅ config 全部合法（s 组 SupCon e6 / t 组补训 e8，共同项一致）`
- 【4】`候选成员 14 个（应为 14 = 4 锚点 + 4 个 i 组 + 4 个 SupCon + 2 个补训）` + 4 条 ✅（含「上一批 Top-1 子集的 5 个成员全在池子里」）
- 【5】`✅ 320 缓存与切分都在（本批只用 320，不再碰 384）`
- 切分 md5：`bb6f3d283154c2aee6cf898dd9db33cd` ✅
- 6 行配置清单与作业单逐字一致：

```
[0] s01_convnexttiny_full_e6_supcon_l01
     convnext_tiny@320 e6 seed42  grouped=true hflip=0.5  supcon=0.1  hard=false jac=0.0
[1] s02_convnexttiny_full_e6_supcon_l05
     convnext_tiny@320 e6 seed42  grouped=true hflip=0.5  supcon=0.5  hard=false jac=0.0
[2] s03_convnexttiny_full_e6_supcon_l05_hard
     convnext_tiny@320 e6 seed42  grouped=true hflip=0.5  supcon=0.5  hard=true jac=0.0
[3] s04_convnexttiny_full_e6_supcon_l05_jac
     convnext_tiny@320 e6 seed42  grouped=true hflip=0.5  supcon=0.5  hard=false jac=0.5
[4] t01_convnexttiny_full_e8_grouped_hflip_s42
     convnext_tiny@320 e8 seed42  grouped=true hflip=0.5  supcon=off
[5] t02_efficientnetv2s_full_e8_grouped_hflip_s7
     efficientnet_v2_s@320 e8 seed7  grouped=true hflip=0.5  supcon=off
```

- 提交结果：`Submitted batch job 111962`

## 二、启动后自查（5 项）

| 检查 | s01 | s02 | s03 | s04 | t01 | t02 |
|---|---|---|---|---|---|---|
| `SupCon 已开启` | 1 | 1 | 1 | 1 | 0 | 0 |
| `[supcon] term=` | 29 | 29 | 29 | 29 | 0 | 0 |
| `cfg.grouped_batch = True` | 1 | 1 | 1 | 1 | 1 | 1 |
| `Traceback\|RuntimeError\|FileNotFoundError` | 0 | 0 | 0 | 0 | 0 | 0 |

`[合规]` 0 条。

## 三、6 个训练结果（official valid，859 studies，study 级 mean 聚合）

| 任务 | run | 改动（相对基线） | macro-AUC | best ep | 分钟 | 对照 Δ |
|---|---|---|---|---|---|---|
| 0 | s01 | SupCon λ=0.1 | 0.8002 | 4/6 | 8.2 | +0.0015（vs i01 0.7987） |
| 1 | s02 | SupCon λ=0.5 | 0.7992 | 4/6 | 8.1 | +0.0005 |
| 2 | s03 | λ=0.5 + hard 加权 | 0.7994 | 4/6 | 7.7 | +0.0007 |
| 3 | s04 | λ=0.5 + min_overlap 0.5 | **0.8010** | 6/6 | 7.7 | **+0.0023** |
| 4 | t01 | e8（vs i01 e6） | 0.8019 | 5/8 | 10.2 | +0.0032 |
| 5 | t02 | e8（vs i05 e6） | 0.8039 | 6/8 | 15.8 | ±0.0000 |

- SupCon 四档全部落在 i01（0.7987）的 ±0.003 噪声带内；最好的 s04 +0.0023，且它的 best epoch 落在最后一轮（6/6），其余三个 SupCon run 都在第 4 轮见顶。
- 补训线：t01/t02 的 best epoch 仍是第 5、6 轮，且 t01 第 7/8 轮已退化（0.7881 / 0.7875）。**「6 轮没训够」在这两条线上不成立**。
- 单模排序未变：0.8039（i05 = t02）> 0.8020（m02）> 0.8016（k04）。

## 四、任务 6：14 成员 test 推理（exit=0）

```
[collect] split = test
[collect] 成员数 = 14
[collect] ✅ 14 个成员的 best.pth 都在
study 数 1414  图数 2218
全部成员 fp32 合计 1526.7 MB（fp16 约 763.4 MB）
[collect] end = 2026-10-24 19:16:45  exit=0
```

产物：`results/batch_20261106_a/_infer/test_probs_clean.npz`（504K）、`collect_meta.json`（5.5K）。

## 五、任务 7：集成搜索 + 出 CSV（exit=0）

- 候选 14 成员；official valid **859 studies（无 PA 537 = 62.5%，含 PA 322）**；预算 500 MB；**合法子集 14,145 个**（全搜索）。
- 搜索结论先落盘（report 不再丢）；test 概率里 14 个成员齐全；`submission_skipped = 0`。

**Top-1（best_overall 与 best_objB 为同一组）**

| 项 | 数值 |
|---|---|
| 成员 | `g04, k01, k04, m02, t02`（5 个） |
| fp16 体积 | **273.6 MB** |
| valid 全体 | **0.81602** |
| valid 无PA | **0.77024** |
| valid 含PA | 0.87714 |
| obj_B valid share | 0.81033 |
| CSV | 512 KB，**14,140 数据行**（1,414 study × 10 类） |

Top-5（全部含 t02）：

```
1 0.81602 0.77024 273.6  g04,k01,k04,m02,t02
2 0.81590 0.77008 312.1  g04,k01,k04,m02,i04,t02
3 0.81586 0.76856 312.1  g04,k01,k04,m02,i05,t02
4 0.81577 0.76901 179.2  g04,k01,m02,t02
5 0.81565 0.76859 350.6  g04,k01,k04,m02,i04,i05,t02
```

Top-20 全部含 t02；s04 进入 8 个子集（最高第 7），t01 进入 3 个（最高第 6），s01–s03 未进 Top-20。

任务 7 收尾日志：

```
[best_overall] 成员 5  fp16 合计 273.6 MB
         -> .../submission_best_overall.csv  (512 KB, 14140 行)
[best_objB] 成员 5  fp16 合计 273.6 MB
         -> .../submission_best_objB.csv  (512 KB, 14140 行)
[ens] end = 2026-10-24 19:17:52  exit=0
[ens] 生成的提交文件：2 个
```

## 六、复现验收点（作业单唯一「已知答案」检查）

用 `scripts.search_ensemble_clean.macro` + 各 run 的 `val_pred.npz`（img_probs 按 img_sidx 做 study 级 mean，与 `val_probs` 同口径）重算 `{g04,k01,k04,m02,i05}`：

| 口径 | 本次重算 | 作业单要求 | 判定 |
|---|---|---|---|
| valid 全体 | **0.81514** | 0.8151 | ✅ |
| valid 无PA | **0.76812** | 0.7681 | ✅ |
| fp16 体积 | **273.56 MB** | 273.6 | ✅ |

先做了单成员校准，5 个成员的全体/无PA/含PA 三口径与任务 7 日志**逐位一致**（g04 0.7981/0.7466/0.8639、k01 0.7950/0.7507/0.8436、k04 0.8016/0.7552/0.8674、m02 0.8020/0.7465/0.8725、i05 0.8039/0.7487/0.8692），确认重算口径就是搜索脚本的口径。

该子集不在 report 的 Top-20 里，是因为 Top-20 的门槛已经是 0.81531（全部含 t02）——**属于本批更强，不是 bug**。

## 七、与上一批的对照

| 项 | 上一批 Top-1 | 本批 Top-1 | 变化 |
|---|---|---|---|
| 成员 | i05,g04,k01,k04,m02 | g04,k01,k04,m02,**t02** | 用 t02 换掉 i05 |
| valid 全体 | 0.8151 | **0.81602** | +0.00088 |
| valid 无PA | 0.7681 | **0.77024** | +0.00212 |
| 体积 | 273.6 MB | 273.6 MB | 不变 |

提升基本来自 t02（efficientnet_v2_s，seed 7，e6→e8）替换 i05；单模本身两者同为 0.8039，属于同分布内的微小增益。

## 八、回传

**Git（文本 + CSV）**

- 分支：`results/batch_20261106_a`（从 `origin/main` 建立）
- commit：**`dad6d43`**，28 文件 / 30,845 insertions
- 内容：6 run ×（metrics.json / provenance.json / checkpoints.jsonl / train.log）+ `_ensemble/ensemble_report.json` + 2 份 `submission_*.csv` + `_infer/collect_meta.json`
- 已 push 到 `github-cxr:lin612320/cxr-multilabel.git`；**main 未动**
- `.gitignore` 已排除 `*.npz` 与 `*.pth`：权重和 `val_pred.npz`/`test_probs_clean.npz` 不在分支里

**服务器打包**

- `/tmp/packS`：36 文件、2.5 MB（6 run × 5 文件 + `_ensemble/` 3 + 2 CSV + `_infer/collect_meta.json`）
- `/tmp/packS.tar.gz`：657 KB

**权重（待网盘）**

- `results/batch_20261106_a/<run_id>/epoch_*.pth` 与 `best.pth`（6 个 run，约 3–5 GB）在服务器上，**未 git add、未删除**；网盘传输方式待定。

## 九、偏差与纪律

- 唯一偏差：仓库未配 `user.name/user.email`，commit 用一次性 `GIT_AUTHOR_*` / `GIT_COMMITTER_*` 环境变量，作者记为 `pb24010438 <pb24010438@tradmin-02.local>`（与历史 results 分支一致），**未改任何 git config**。
- 仓库当前停在 `results/batch_20261106_a` 分支（HEAD `dad6d43`），main 仍在 `c061cbb`；工作区另有历史上未提交的 `experiments/batch_20261019_a/l2_paths.env` 修改，本批未触碰。
- 未改 `src/`、`configs/`、`submit.sh`、`ensemble_members.txt`、`--array=...%1`；未加 `allow_medical_pretrained`/`allow_test_peek`；未手工 sbatch；未删 `epoch_*.pth`；未跳过任务 6；未推 main；未与其他批次混跑。
- 长时间监控中 SCOW 网页 Shell 的 WS 多次静默失效（`readyState=1` 无回帧），均以重新注入 WebSocket 恢复，作业未受影响。

## 十、待办

1. 权重经网盘回传（6 run 的 `best.pth` + `epoch_*.pth`）。
2. `Q1`（ImageNet 预训练是否算外部标注数据）仍无答复。
