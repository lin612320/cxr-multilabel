# batch_20261108_a（v2）执行反馈

- 执行日期：2026-10-24 / 25（服务器时间）
- 代码：`fcc673adfe35b62b68d9c2966d1f795522e260ee`（main，≥ 要求的 `fcc673a`）
- 作业：**112396**，`--array="0-8%1"`，Students，A100-SXM4-80GB
- **一句话结论：建缓存修复有效；8/9 任务 exit=0；gate 复现通过；最终逐类集成 0.82237（判据 ≥ 0.82208 达标）；任务 8 延迟崩溃于 `measure_latency.py:162`，7 个成员一个都没量成，没有 verdict。按纪律停手，未改代码、未重跑、未减成员。**

---

## 1. 前置与 pad-aspect 缓存

- `git rev-parse HEAD` = **fcc673a**；批次目录 8 文件齐全；6 个 configs（c01/c02/p01/p02/w01/w02）；`ensemble_members.txt` 13 行纯 run_id；`ops/measure_latency.py`、`scripts/make_cache.py` 均在。
- `PAD_WORKERS=8 bash experiments/batch_20261108_a/build_pad_cache.sh`：
  - 进程 = 8；完成 **33,984 张，失败 0 张，用时 4.3 分钟**（132 张/s，比作业单预估的 30–90 分钟快很多）；
  - `✅ n=33,984 train/valid/test = {'train': 30344, 'valid': 1422, 'test': 2218}`；
  - **`✅ index.json 与 v1_320 逐字节一致（索引没有漂移）`**；
  - 输出目录 `~/projects/cxr-cache/pad_aspect/v1_320`，**3.3 GiB**；
  - 日志：`experiments/batch_20261108_a/logs/pad_build.log`（2,694 B）。
- v1 的 `df` 先于 `mkdir` 问题已由 fcc673a 修复；本次三条静态检查、磁盘余量、split 计数、index 一致性全过。缓存可重入，无需清理。

## 2. 九个任务总表

| task | 内容 | 起 | 止 | 用时 | 状态 |
|---|---|---|---|---|---|
| 0 | c01 SSL 预训练（SupCon-only, 3 ep） | 00:01:16 | 00:05:00 | 3m44s | exit=0 |
| 1 | c02 SSL 微调（e6） | 00:05:01 | 00:12:28 | 7m27s | exit=0 |
| 2 | p01 pad320 convnext_tiny | 00:12:29 | 00:20:37 | 8m08s | exit=0 |
| 3 | p02 pad320 effv2s | 00:20:38 | 00:34:02 | 13m24s | exit=0 |
| 4 | w01 convnext_base e10 s42 | 00:34:04 | 00:58:00 | 23m56s | exit=0 |
| 5 | w02 convnext_base e10 s7 | 00:58:01 | 01:20:57 | 22m56s | exit=0 |
| 6 | 收集 14 成员 valid/test 概率 | 01:20:59 | 01:24:29 | 3m30s | exit=0 |
| 7 | 逐类集成搜索 + 出 CSV | 01:24:30 | 01:26:19 | 1m49s | exit=0 |
| 8 | 延迟实测（7 个部署成员） | 01:26:20 | 01:26:46 | 26s | **FAILED 2:0** |

- 任务 0–7 日志无 `Traceback / RuntimeError / FileNotFoundError`（`grep -l` 为空）。
- 任务 7 在队列里曾有同 `ArrayJobId=112396` 的 task 7 重排队（JobId 112532，COMPLETED，1m49s）；`cxrW_112396_7.log` 只有一次 `[decide] start = 01:24:30`、一次 `end = 01:26:19 exit=0`，最终产物即该次运行，无重复写入。
- 任务 8 的 `scontrol` 记录：`ArrayTaskId=8 JobState=FAILED Reason=NonZeroExitCode ExitCode=2:0 RunTime=00:00:26 StartTime=2026-10-25T01:26:20 EndTime=01:26:46`。

## 3. 训练结果（official valid，859 studies；macro-AUC / best epoch）

| run | 模型 | best ep | macro | 无PA（537） | 含PA（322） | c1 | c4 | c8 |
|---|---|---|---|---|---|---|---|---|
| c01 | convnext_tiny SSL 预训练 | 3 | 0.416693 | — | — | — | — | — |
| c02 | convnext_tiny SSL 微调 s42 | 5 | **0.799516** | 0.74425 | 0.86734 | 0.7080 | 0.7382 | 0.7203 |
| p01 | convnext_tiny pad320 s42 | 4 | **0.799166** | 0.73868 | 0.87736 | 0.7030 | 0.7293 | 0.7124 |
| p02 | effv2s pad320 s7 | 4 | **0.793722** | 0.73765 | 0.86754 | 0.6881 | 0.7369 | 0.7158 |
| w01 | convnext_base e10 s42 | 7 | **0.804694** | 0.75678 | 0.86319 | 0.7327 | 0.7655 | 0.7182 |
| w02 | convnext_base e10 s7 | 6 | **0.803461** | 0.74907 | 0.87079 | 0.7098 | 0.7687 | 0.7201 |

对照（同口径复算，非本次训练）：

| run | macro | 无PA | 含PA | c1 | c4 | c8 |
|---|---|---|---|---|---|---|
| i01 convnext_tiny e6 s42 | 0.798657 | 0.74562 | 0.86717 | 0.7112 | 0.7440 | 0.7274 |
| i05 effv2s e6 s7 | 0.803890 | 0.74874 | 0.86921 | 0.7175 | 0.7475 | 0.7252 |
| v01 convnext_base e6 s42 | 0.805396 | 0.75415 | 0.87294 | 0.7347 | 0.7551 | 0.7205 |

- 无PA / 含PA 为按 `pick_final_ensemble.py` 同口径复算（study 级均值 → 子集 macro），c02 复算 macro = 0.799516 与 `metrics.json` 逐位一致，方法可信。
- c01 是 SSL 预训练（CE 关闭），`encoder.pth` 111,369,619 B；c02 日志明确 `cfg.init_from = .../c01.../encoder.pth`，无随机回退。c01 的 0.4167 不代表分类能力，只用于确认预训练跑通。

## 4. 判据对照

### 4.1 容量轴（w01/w02 vs v01 e6 0.80540，要求两种子都 ≥ +0.005）—— **未达**

- w01 0.804694 − 0.805396 = **−0.000702**
- w02 0.803461 − 0.805396 = **−0.001935**
- 两种子均未达 +0.005；且 e10 预算下 best epoch 分别只到 7 / 6，第 8–10 轮无增益。
- 子群：w01 无PA +0.00263 / 含PA −0.00975；w02 无PA −0.00508 / 含PA −0.00215。
- **结论：convnext_base + e10 没有形成容量差；"更大模型/更多轮数"这条轴单独不成立。** w01 在最终逐类集成中被 7/10 类选中（见 §4.4），它的价值是与其他成员的互补性，不是单模超越 v01。

### 4.2 方向 3（pad-aspect 缓存，p01 vs i01、p02 vs i05，重点无PA 子群）—— **未达**

- p01 vs i01：macro **+0.000509**（噪声内）；无PA **−0.00694**；含PA +0.01019；c1 **−0.0082**、c4 **−0.0147**、c8 **−0.0150**。
- p02 vs i05：macro **−0.010168**；无PA **−0.01109**；含PA −0.00167；c1 **−0.0294**、c4 −0.0106、c8 −0.0094。
- **结论：保长宽比 + 黑边填充只对"含PA"子群有正作用（p01 +0.0102），但对占 62.5% 的"无PA"子群明显有害；总体净持平到负。pad-aspect 假说不成立。** p02 连含PA 也没有增益，直接排除。

### 4.3 方向 1（3 ep SupCon 预训练 + 6 ep 微调，c02 vs i01，重点 c1/c4/c8）—— **未达**

- c02 vs i01：macro **+0.000859**（噪声内）；无PA **−0.00137**；含PA +0.00017。
- 重点类：c1 **−0.0032**、c4 **−0.0058**、c8 **−0.0071**，三个目标类全部变差。
- macro 的微小正差来自非目标类：c6 +0.0148、c7 +0.0112、c2 +0.0072；同时 c3 −0.0085、c1/c4/c8 为负。
- **结论：3 轮 SupCon 预训练没有把 c1/c4/c8 拉起来，macro 增益在噪声内、且不是来自目标类。SSL 这条方向按本配方不成立。**

### 4.4 集成与提交文件 —— **达标**

- **复现验收点（gate）**：`{i05,g04,k01,k04,m02}` = **0.8151426459770672 / 无PA 0.7681242415470929 / 273.56 MB**，期望 0.81514 / 0.76812 / 273.56，`passed=true`。
- **plain 并集基线**（7 成员平均，含 w01）：0.8161362097 / 无PA 0.7695804340 / 含PA 0.8770620588 / 479.11 MB。
- **最终方案 = perclass**：**0.8223684307 / 无PA 0.7790297199 / 含PA 0.8771022283**；对基线 **+0.006232 / +0.009449 / +0.000040**。
- **判据：0.822368 ≥ 0.82208，达标（+0.000288）。** 相对 1107a 的 0.822080 实质持平；本批新增的 pad/SSL/容量三轴没有带来可感知的集成提升，最终方案仍由 1106a 的 5 个锚点加 w01 的逐类互补构成。
- 部署并集 **7 成员**：`g04, i05, k01, k04, m02, t02, w01`；**fp16 479.11 MB ≤ 500**；`expect_online = 78.09`（估算值，T4 batch=1 仍须实测）。
- 逐类：
  - c1 0.7579（k01,t02,w01）
  - c2 0.8808（g04,i05）
  - c3 0.8085（g04,k01,k04）
  - c4 0.7739（k04,t02,w01）
  - c5 0.8826（g04,k01,m02,w01）
  - c6 0.7907（k04,m02,t02,w01）
  - c7 0.8016（g04,m02,w01）
  - c8 0.7307（i05,k04,m02,t02）
  - c9 0.9144（g04,w01）
  - c10 0.8826（g04,k01,w01）
- **CSV**：`submission_best.csv` **524,640 B**，**14,141 行 = 表头 + 14,140 数据行**（1,414 study × 10 类）；列 `Subject_id,Study_id,Predict_class,Probability`；sha256 **`a9fa20cbc3385487ea2e09e985cb859573f33f2c07167ca920868d5fa754e257`**。未上传。
- `pick_report.json` 4,341 B，sha256 `564b65fb1a72ec2efa6eadbb479c85f0181e1d33c46940356ad68da56e72b4c0`。

### 4.5 延迟 —— **未测**

任务 8 在读取第一个成员之前就崩，**没有任何延迟数字、没有 PASS/WARN/FAIL verdict**。`results/batch_20261108_a/_latency/` 只有 `deploy_members.txt`（266 B），没有 `latency.json`。详见 §5。

## 5. 任务 8：完整 stderr 与根因

### 5.1 现场

`deploy_members.txt`（7 个，来自 `pick_report.json`，声明体积 479.11 MB）：

```
g04_densenet201_320_e10_s42_full
i05_efficientnetv2s_full_e6_grouped_hflip_s7
k01_convnext_t_320_e25_s7_full
k04_convnext_s_320_e25_s42_full
m02_convnext_t_ssl_320_e10_s42_full
t02_efficientnetv2s_full_e8_grouped_hflip_s7
w01_convnextbase_full_e10_grouped_hflip_s42
```

日志首屏：

```
[lat] 部署成员 7 个（来自 pick_report.json，采用方案 = perclass）
[lat] 声明体积 479.11 MB
LATENCY  成员 7  设备 cuda  每成员 32 张（warmup 5）
         GPU = NVIDIA A100-SXM4-80GB
[1/7] ❌ g04_densenet201_320_e10_s42_full: TypeError: argument should be a str or an os.PathLike object where __fspath__ returns a str, not 'list'
```

完整 traceback（7 个成员完全相同，仅成员名不同）：

```
Traceback (most recent call last):
  File "/home/scc/pb24010438/projects/cxr-multilabel/ops/measure_latency.py", line 162, in main
    model, name, size, mb16 = load_one(ck, Path(args.cache_root), device)
                                           ^^^^^^^^^^^^^^^^^^^^^
  File "/usr/lib/python3.12/pathlib.py", line 1164, in __init__
    super().__init__(*args)
  File "/usr/lib/python3.12/pathlib.py", line 373, in __init__
    raise TypeError(
TypeError: argument should be a str or an os.PathLike object where __fspath__ returns a str, not 'list'
```

结尾：

```
[FAIL] 一个成员都没量成

[FAIL] run_latency.sh 在第 60 行异常退出（RC=2）—— 延迟没量成
```

- 7 个成员全部在 `Path(args.cache_root)` 这一步失败，**连 `best.pth` 都没开始读**，所以与权重、GPU、模型结构无关。
- 任务 8 总耗时 26 秒，`exit=2:0`；`_latency/` 无 JSON，无法给出 §4.5 的判定。

### 5.2 根因（代码级）

1. `experiments/batch_20261108_a/run_latency.sh` 为支持 pad 缓存，向脚本传了**两个**缓存根：

   ```bash
   "$PY" "$REPO/ops/measure_latency.py" \
     --run-ids-file "$IDS_FILE" \
     --results-root "$REPO/results" \
     --data-dir "$CXR_DATA" \
     --cache-root "$CACHE_ROOT" "$PAD_ROOT" \
     --split valid \
     --n-images 32 \
     --out "$OUT/latency.json"
   ```

2. `ops/measure_latency.py:119` 把 `--cache-root` 定义成 `nargs="+"`，因此 `args.cache_root` 是 **list**：

   ```python
   ap.add_argument("--cache-root", required=True, nargs="+",
   ```

3. 脚本里已经新增了 `_resolve_cache()`（第 50–57 行，遍历多个根找 `v1_<size>`），并在第 164 行正确使用：

   ```python
   cache = CXRCache(_resolve_cache(args.cache_root, size))
   ```

   但 **第 162 行**和第 204 行仍是旧写法：

   ```python
   model, name, size, mb16 = load_one(ck, Path(args.cache_root), device)   # L162
   m, _, _, _ = load_one(find_ckpt(rid, roots), Path(args.cache_root), device)  # L204
   ```

   `Path()` 收到 list 立即抛 `TypeError`。第 162 行先命中，所以 7 个成员全部失败。

4. `load_one()`（第 68 行）的 `cache_root` 形参**在函数体内根本没被使用**（只 load checkpoint、建模型），所以这是纯粹的多根改造遗漏，不是缓存/模型问题。

5. 为什么以前没炸：`--cache-root` 之前是单值（`Path(str)` 合法）；本批为 pad 缓存改成 `nargs="+"`，只改了第 164 行，漏了 162/204 两处。属于本批新引入的回归。

### 5.3 建议修法（供林子航；我未改任何文件）

- 最小改动：第 162 行先取 `cache_dir = _resolve_cache(args.cache_root, size)`，再 `load_one(ck, cache_dir, device)`；第 204 行复用同一个已解析目录（或在调用前 `_resolve_cache(args.cache_root, 320)`）。
- 更干净：直接删掉 `load_one()` 的 `cache_root` 形参（两个调用点都不再传），因为它本来就没用。
- 回归加固：给 `measure_latency.py` 加一条带**两个 `--cache-root`** 参数的冒烟（哪怕只跑到 `load_one` 之前的参数解析 + `_resolve_cache`），或把当前 selftest 的延迟用例改成双根；本批的 selftest 19/19 没有覆盖这条路径。

## 6. 边界与未做事项

- 未改 `src/`、`scripts/`、`ops/`、`configs/`、`ensemble_members.txt`、`submit.sh`、`--array=...%1`（仅 pull 获得 fcc673a 的修复）。
- 未手工 sbatch；未重跑任何任务；未缩减延迟成员；未改 `measure_latency.py` / `run_latency.sh`。
- 未删 `epoch_*.pth` / `encoder.pth`；pad 缓存（3.3 GiB）保留。
- 未上传 CSV；未推 `results/batch_20261108_a`；`main` 未动；未把权重放进 git。
- 未与其他批次混跑。

## 7. 下一步

1. 林子航修 `ops/measure_latency.py` 第 162 / 204 行（或删 `load_one` 的未用形参）并 push。
2. 给一条**只跑任务 8** 的复跑指令（沿用 1107a 任务 3 的方式）；我 pull 后只跑延迟，不重训、不重收集、不减成员。
3. 延迟出 verdict 后：
   - 若 PASS/WARN：按原作业单打包 `/tmp/packW`、经 SCOW 下载校验、push `results/batch_20261108_a`（不推 main）、出交付包；
   - 若 FAIL：把整段贴回，**不自行减成员**。
4. 当前所有训练/收集/决策产物已留在服务器，重跑延迟不会影响 `_final`、`_infer` 和 6 个 run 的结果。

## 8. 证据路径（服务器）

- 建缓存日志：`experiments/batch_20261108_a/logs/pad_build.log`
- 任务日志：`experiments/batch_20261108_a/logs/cxrW_112396_{0..8}.log`（任务 8 为 6,072 B）
- 训练产物：`results/batch_20261108_a/{c01,c02,p01,p02,w01,w02}/`（`metrics.json`、`provenance.json`、`checkpoints.jsonl`、`val_pred.npz`、`train.log`；c01 另有 `encoder.pth`）
- 收集：`results/batch_20261108_a/_infer/{valid,test}/{valid,test}_probs{,_tta}.npz` + `collect_meta.json`
  - valid `valid_probs.npz` sha256 `c047068ddcbf5ade450a709451fab3e06941ec9da2a8c1b56cc971ccfef7203f`
  - valid TTA `ac050e89e4c42d77809254a367ef116e2dda8928e86ffb656fcec0347f3e851d`
  - test `463ce86d7ff402faea86a300b8f13d7739f13da51ea10f5ee435dab01eaea4f1`
  - test TTA `73441011c9b0221c5be58d50dd6b79a0a9679e3215ee928175ffd9ce1269abbd`
- 决策：`results/batch_20261108_a/_final/submission_best.csv` + `pick_report.json`
- 延迟：`results/batch_20261108_a/_latency/deploy_members.txt`（仅此一个文件）
