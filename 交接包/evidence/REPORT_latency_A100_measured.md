# 延迟合规决策批次反馈（latency_20261025）

- 执行日期：2026-10-25（服务器时间 21:41–21:47）
- 代码版本：`a0f6a69bae47b96c4abb4e51d071be053c4f3e56`（`main`；`git rev-parse HEAD` 实读）
- 作业：**114390** 延迟测量（A100，exit=0）；**114394** 延迟感知选择（exit=0）；114385 为首次测量（RTX 5090，已弃用，见 §8）
- **一句话结论：15 个候选成员整套集成的 T4 估算为 847.5 ms，FAIL；在 8 个“有概率且有延迟”的交集成员中，延迟合规最优为 `k04 + m02`，official valid 逐类融合 0.80975，T4 估算 83.2 ms；按 0.82208→77.51 的校准，预计线上 76.27（比 77.51 低约 1.24）。`submission_latency.csv` 已生成并通过格式校验，未上传。**

---

## 1. 执行边界

- 未改动任何受版本控制的文件；未改 `src/`、`scripts/`、`ops/` 下已有文件、`submit.sh`、`configs/`、`ensemble_members.txt`。
- 未删除任何 `epoch_*.pth`、`_infer/` 下的 npz、pad 缓存。
- 未手工 `sbatch`；作业通过 SCOW 网页表单/接口提交。
- 未上传 CSV、未 push、未推 `main`；CSV 只落在服务器 `results/` 下并取回本地。
- 新增的未跟踪文件：仓库根的两个作业脚本 `lat1109a-measure.sh`、`lat1109a-pick.sh`；输出 `ops/latency_20261025.json` 与 `results/batch_20261110_a/_latency/`。这些不属于既有代码修改。
- 114390、114394 的 stderr 均为 **0 B**（空），stdout 完整；114385 的取消信息保留在 `logs/discarded_rtx5090_114385/`。

## 2. 环境、数据与复现口径

- 测量 GPU：**NVIDIA A100-SXM4-80GB**（114390 启动时打印；最终 JSON 的 `gpu` 字段也是它）。
- split=`valid`，`n_images=32`，`warmup=5`，逐图 batch=1，fp16 autocast；每个成员先预热再计时。
- 数据根与解释器来自 `experiments/batch_20261019_a/l2_paths.env` 的 `$CXR_DATA` / `$CXR_PYTHON`；缓存根：
  - `$HOME/projects/cxr-cache`
  - `$HOME/projects/cxr-cache/pad_aspect`
- 15 个成员全部找到缓存，最终 JSON `missing: []`；`p01`/`p02` 的 pad 缓存在第二个根下。
- 选择器使用的概率文件（就是生成线上 77.51 那次 collect 的 1107a 产物）：

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| `results/batch_20261107_a/_infer/valid/valid_probs.npz` | 312,411 B | `6ebdcc03170ff7e6c241027ee2f29e25437ed5c84bb41976621e9d4e110634a4` |
| `results/batch_20261107_a/_infer/test/test_probs.npz` | 481,053 B | `e0228ffd1c8e52c89cc9940485ef53438600ed34280f4fac959ed5a664dd7d7e` |

两个 npz 的哈希是在服务器端下载路径上直接对字节流计算的，仅用于证明本批用的是哪两份文件；npz 未放入本包。

### 2.1 实际命令

测量（作业 114390）：

```bash
"$CXR_PYTHON" ops/measure_latency.py \
  --run-ids-file experiments/batch_20261109_a/ensemble_members.txt \
  --data-dir "$CXR_DATA" \
  --cache-root "$HOME/projects/cxr-cache" "$HOME/projects/cxr-cache/pad_aspect" \
  --split valid --n-images 32 --warmup 5 \
  --out ops/latency_20261025.json
```

选择（作业 114394）：

```bash
"$CXR_PYTHON" scripts/pick_latency_aware.py \
  --valid-npz results/batch_20261107_a/_infer/valid/valid_probs.npz \
  --test-npz results/batch_20261107_a/_infer/test/test_probs.npz \
  --latency-json ops/latency_20261025.json \
  --data-dir "$CXR_DATA" \
  --out-dir results/batch_20261110_a/_latency \
  --budget-ms 100
```

作业脚本原样附在 `logs/lat1109a-measure.sh`、`logs/lat1109a-pick.sh`。脚本开头是 SCOW 自动拼的作业头，末尾追加的 `#SBATCH --gres=gpu:A100:1` 覆盖了自动头里的 `--gres=gpu:1`；这是 114390 落到 A100 的原因。

## 3. 15 个成员的 batch=1 延迟

按 `fwd.mean` 从小到大排序；单位为 ms。`pre` 是取图+预处理，`fwd` 是前向（含 CUDA 同步），合计为两者均值之和。

| 成员 | 模型 | pre.mean | fwd.mean | 合计 | fp16 MB |
|---|---|---:|---:|---:|---:|
| `c02_convnexttiny_ssl_ft_e6_s42` | convnext_tiny | 0.50 | 7.77 | 8.27 | 53.08 |
| `p01_convnexttiny_pad320_e6_grouped_hflip_s42` | convnext_tiny | 0.53 | 7.91 | 8.44 | 53.08 |
| `m02_convnext_t_ssl_320_e10_s42_full` | convnext_tiny | 0.49 | 9.19 | 9.68 | 53.08 |
| `k01_convnext_t_320_e25_s7_full` | convnext_tiny | 0.52 | 10.78 | 11.30 | 53.08 |
| `k04_convnext_s_320_e25_s42_full` | convnext_small | 3.51 | 13.98 | 17.49 | 94.34 |
| `x02_convnextbase_mixup02_e10_s42` | convnext_base | 0.59 | 14.24 | 14.83 | 167.04 |
| `w02_convnextbase_full_e10_grouped_hflip_s7` | convnext_base | 0.59 | 14.37 | 14.96 | 167.04 |
| `x01_convnextbase_mixup02_e6_s42` | convnext_base | 0.59 | 14.51 | 15.10 | 167.04 |
| `w01_convnextbase_full_e10_grouped_hflip_s42` | convnext_base | 6.35 | 16.16 | 22.51 | 167.04 |
| `i04_efficientnetv2s_full_e6_grouped_hflip_s42` | efficientnet_v2_s | 0.60 | 20.63 | 21.23 | 38.51 |
| `t02_efficientnetv2s_full_e8_grouped_hflip_s7` | efficientnet_v2_s | 0.62 | 20.80 | 21.42 | 38.51 |
| `i05_efficientnetv2s_full_e6_grouped_hflip_s7` | efficientnet_v2_s | 0.61 | 21.15 | 21.76 | 38.51 |
| `p02_efficientnetv2s_pad320_e6_grouped_hflip_s7` | efficientnet_v2_s | 1.19 | 21.23 | 22.42 | 38.51 |
| `g04_densenet201_320_e10_s42_full` | densenet201 | 0.75 | 28.20 | 28.95 | 34.55 |
| `v02_efficientnetv2m_full_e6_grouped_hflip_s42` | efficientnet_v2_m | 0.66 | 29.17 | 29.83 | 100.84 |

- 15 个成员的 `fwd.mean` 相加为 **268.19 ms**；整套集成实测为 **242.14 ms**（p50 231.94，p90 269.64）。两者计时口径不同，不能直接相加或相减；以集合实测为准。
- 整套 15 成员按 ×3.5 估 T4：**242.14 × 3.5 = 847.5 ms**，远超 100 ms 硬线，判定 **FAIL**。
- `pre.mean` 有两个明显高的点：`k04` 3.51 ms（p50 0.60，p90 14.93）、`w01` 6.35 ms（p50 0.61，p90 20.11）；其余大多 0.5–1.2 ms。`fwd.mean` 是更稳定的成员间比较量。

## 4. 候选池：8/15，而不是 15/15（本次最重要的限制）

选择器报告的是“延迟表 ∩ 概率表”的交集；两边不是同一组 15 个成员：

- 有延迟的 15 个成员：见 §3 和 `experiments/ensemble_members.txt`。
- 1107a npz 中只有 13 个成员；其中 5 个 **没有延迟数据**，被选择器排除：
  `i01_convnexttiny_full_e6_grouped_hflip_s42`、`i03_convnextsmall_full_e6_grouped_hflip_s42`、`s04_convnexttiny_full_e6_supcon_l05_jac`、`t01_convnexttiny_full_e8_grouped_hflip_s42`、`v01_convnextbase_full_e6_grouped_hflip_s42`。
- 因此实际可参与选择的只有 **8 个**：
  `m02` 9.19、`k01` 10.78、`k04` 13.98、`i04` 20.63、`t02` 20.80、`i05` 21.15、`g04` 28.20、`v02` 29.17（ms，均为 fwd.mean）。
- 另外 7 个有延迟但 **不在 1107a npz 里**，选择器无法给它们算概率，也就无法入选：
  `w01`、`w02`、`p01`、`p02`、`c02`、`x01`、`x02`。
  其中 `w01`、`w02` 正是 1109a 的部署成员。**0.80975 是这 8 个成员交集内的最优，不是 15 个成员的最优，不能把 1109a 的 0.82820 直接套过来。**
- 选择器日志只打印了“npz 成员缺延迟”的 5 个警告（`⚠️ 这些成员没有延迟数据…`），没有打印“延迟成员缺概率”的 7 个警告；这是本次需要人工记住的脚本边界，已原样保留在 `lat_pick.114394.out` 第 9–10 行。

## 5. 复现验收点（gate）：通过

预算与折算：

- `budget=100 ms`，安全系数 `0.9` → 有效预算 **90.0 ms**
- A100→T4 系数 **3.5**
- 预处理一次按全表 `pre` 中位数 **0.60 ms**

选择器原始输出：

```text
参照（当前提交 7 成员）逐类融合 auc=0.82208  A100 133.3 ms  T4 估 467 ms
[OK] 复现验收通过（Δ=+0.00000）
```

- 复现值与记录的 **0.82208 完全相等**，Δ=+0.00000，远小于 2e-3 容差：说明这两份 npz 就是线上 77.51 那次 collect 的产物，后面的选择可信。
- 这里的 A100 133.3 ms / T4 467 ms 是按 7 个成员 `fwd` 相加的估算，不是本批对 7 成员整套再实测；不要与 1109a 6 成员实测的 102.6 ms 混为一谈。
- 子集总数 **255**；同时满足“T4 ≤90 ms 且 ≤5 成员”的可行子集 **9 个**。

## 6. 最优可行方案

### 6.1 chosen 摘要

- 成员：**`k04_convnext_s_320_e25_s42_full` + `m02_convnext_t_ssl_320_e10_s42_full`**
- official valid 逐类融合 macro-AUC：**0.8097497264**
- 相对参照 7 成员 0.82208：**−0.012330**（即 −0.01233）
- 估算 A100 **23.8 ms**（0.60 + 13.98 + 9.19 = 23.77）
- 估算 T4 **83.195 ms**（23.77 × 3.5），有效预算 90 ms
- 2 个成员，满足 ≤5 成员上限

### 6.2 逐类成员与 AUC

`c1`–`c10` 是 `pick_latency_report.json` 的原始键；报告未附带类别名映射。`k04`/`m02` 的全名见 §6.1。

| 类 | AUC | 使用成员 |
|---|---:|---|
| c1 | 0.7274 | k04 |
| c2 | 0.8358 | m02 |
| c3 | 0.8011 | k04 |
| c4 | 0.7621 | k04, m02 |
| c5 | 0.8783 | k04, m02 |
| c6 | 0.7869 | k04, m02 |
| c7 | 0.7968 | k04, m02 |
| c8 | 0.7255 | k04, m02 |
| c9 | 0.9082 | k04, m02 |
| c10 | 0.8754 | k04, m02 |

完整的 `chosen`、`per_class_members`、`per_class_auc` 在 `results/pick_latency_report.json`，这里不重复贴 JSON 原文。

### 6.3 9 个可行子集

| # | 成员 | 统一平均 AUC | 逐类精搜 AUC | T4 估 (ms) |
|---:|---|---:|---:|---:|
| 1 | k04 + m02 | 0.80831 | **0.80975** | 83.195 |
| 2 | k01 + m02 | 0.80774 | 0.80873 | 71.995 |
| 3 | k01 + k04 | 0.80726 | 0.80911 | 88.760 |
| 4 | t02 | 0.80395 | 0.80395 | 74.900 |
| 5 | i05 | 0.80389 | 0.80389 | 76.125 |
| 6 | m02 | 0.80201 | 0.80201 | 34.265 |
| 7 | k04 | 0.80164 | 0.80164 | 51.030 |
| 8 | i04 | 0.80099 | 0.80099 | 74.305 |
| 9 | k01 | 0.79499 | 0.79499 | 39.830 |

选择器先对前 9 个可行并集做逐类精搜，再取逐类 AUC 最高的 #1；因此 #1 的统一平均 0.80831 不是最终值，最终值是 0.80975。

### 6.4 延迟余量风险（重要，别再被 83.2 这个数安慰）

- 83.195 ms 用的是全表中位预处理 **0.60 ms**。`k04` 自己的 `pre.mean` 是 **3.51 ms**。
- 若用 `k04` 的 `pre.mean` 替代 0.60：
  `3.51 + 13.98 + 9.19 = 26.68 ms`（A100）→ `26.68 × 3.5 = 93.38 ms`（T4）。
- **93.38 ms 仍低于 100 ms 官方硬线，但高于 90 ms 内部安全线**；83.195 到 90 的余量只有 6.805 ms。`k04` 的 pre 均值被 p90=14.93 的尾部拉高，p50 只有 0.60，3.51 可能是缓存/取图冷启动的离群点；但这需要在实际部署管线上复测才能确认。
- 结论：**按脚本口径 83.2 ms 合规；按 k04 的 pre 均值做敏感性检查是 93.4 ms，仍在硬线内但不满足内部 90 ms 安全线。** 上线前应复测 `k04` 的预处理路径，或确认 3.51 是离群点；不要只看 83.2 就认为有 16.8 ms 余量。

## 7. 分数换算与决策

校准只用了一个干净点：**0.82208 → 77.51**，即 `线上估分 = 本地 macro-AUC × 100 − 4.70`。这是估算，不是官方分数；本批没有用 fold-0 或其它口径做比较。

| 版本 | 本地 valid | 线上估算 | 延迟 | 合规性 |
|---|---:|---:|---|---|
| 当前线上 7 成员 | 0.82208 | 77.51（校准点） | 估算 T4 467 ms | 否 |
| 本批 k04+m02 | 0.8097497264 | **76.27497 ≈ 76.27** | 脚本口径 T4 83.2 ms；k04 pre 敏感性 93.4 ms | 脚本口径是；敏感性检查超 90 内部线、未超 100 硬线 |
| 1109a 6 成员（参考） | 0.82820 | 78.12 | 实测 A100 102.6 ms / T4 ≈359.1 ms | 否 |

- 本批相对 77.51 的下降：`76.27497 − 77.508 = −1.23303`，约 **−1.24**。
- 选择逻辑上，`0.80975` 是 **8 成员交集**的最优；如果目标是“15 成员里砍到合规”，这个数还不是答案。要得到 15 成员口径的答案，需要先补齐缺失的概率或延迟（见 §9），再重跑选择器。
- 决策选项：
  - **A. 交本批 CSV**：预计 76.27，2 成员，T4 83.2（敏感性 93.4）；分数比当前低约 1.24。
  - **B. 保留 1109a 最好版本**：预计 78.12，但 6 成员实测 A100 102.6 / T4 359，不满足 100 ms 硬线。
  - **C. 扩池后重选**：为 7 个“只有延迟”的成员补概率，或为 5 个“只有概率”的成员补延迟，再跑一次 `pick_latency_aware.py`；本批未做。
- **CSV 未上传，等你看完数字决定交 A、B 还是先做 C。**

## 8. 产物、校验与 114385 说明

### 8.1 包内产物

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| `ops/latency_20261025.json` | 6,569 B | `b41f7177ef08094a79bca1819d611055bb4fa98f00096f840fc8c83624345bfe` |
| `results/pick_latency_report.json` | 4,013 B | `da8a55991075ef057fee60e0d07f10eda3002e5fd0a020aeccbb6a2c061cf948` |
| `results/submission_latency.csv` | 524,640 B | `dac35d219f4f4e01f0234a70c01a317329413144c65a6ad480d590c39c3bfb8c` |
| `logs/lat_measure.114390.out` | 2,830 B | `2562a2403a58820172c7196eff9b267afa86638401302f3e1d83dbdee934fd39` |
| `logs/lat_measure.114390.err` | 0 B | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `logs/lat_pick.114394.out` | 3,992 B | `1d008bab10689d9252f6b6e4f9a6f921b4b45969ee083b2e9b285a6fa925e495` |
| `logs/lat_pick.114394.err` | 0 B | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `logs/lat1109a-measure.sh` | 1,046 B | `8dfd299b50ad91eb866a410faa0f9aa1784f188fd2eb7889a7fa64d48c963b66` |
| `logs/lat1109a-pick.sh` | 920 B | `0211c0884a52c739254d44844d52ee12993429fc1cf9571f61900f92f7673f98` |
| `experiments/ensemble_members.txt` | 589 B | `af45183eae653603567f7486cdcd4cffd3ec47a07af395eabe663d861a2cdc76` |
| `logs/discarded_rtx5090_114385/lat_measure.114385.out` | 2,804 B | `85ed844c2a9263e42fc6d4b508eb088c4dc4eea316f663b18cb9c003c765d1ad` |
| `logs/discarded_rtx5090_114385/lat_measure.114385.err` | 121 B | `c3ba36cf9ae221a4b6fffb6d14cd9e8cb09692620f1aa90a0fa6c65c2c1799be` |
| `logs/discarded_rtx5090_114385/README.txt` | — | 见 `SHA256SUMS.txt` |

`FILELIST.txt` 和 `SHA256SUMS.txt` 在包根目录；`SHA256SUMS.txt` 覆盖本反馈文档和全部原始产物，不含 `FILELIST.txt` 与自身。

### 8.2 CSV 独立校验

- 524,640 B；表头 `Subject_id, Study_id, Predict_class, Probability`。
- **14,140 行** = **1,414 个 study × 10 个类别**；136 个 subject；每个 study 恰好 10 行。
- 类别集合 `1..10`；无 NaN；概率范围 `5e-05`–`0.999023`。
- 行键 `(Subject_id, Study_id, Predict_class)` 与上一版 `submission_best.csv` **完全相同**（14,140 个键，无多无少）；只是概率值随成员/融合变化。
- 每个 study 的 10 个概率之和不为 1（范围 1.142906–6.766144），与上一版 CSV 的独立逐类概率口径一致（上一版 1.110784–6.547982）；没有做跨类归一化。

### 8.3 114385（RTX 5090）为什么在包里

- 114385 是第一次测量，落在 **RTX 5090**；A100→T4 的 ×3.5 校准不适用于 5090，结果全部弃用。
- 它在 21:43:32 被 SIGTERM 取消（`.err` 有记录）。`.out` 末尾虽打印“已写 `ops/latency_20261025.json`”，但该文件随后被 114390 覆盖；最终 JSON 的 `gpu` 字段是 A100，所有计算只用 114390/114394 的数据。
- 保留它是为了审计“为什么不用 195.02 ms 那组数”，不是把它当作有效结果。

## 9. 下一步（需要你或仓库 owner 决定）

1. **选版本**：A（本批 76.27 / T4 83.2）、B（1109a 78.12 / 延迟不合规）、C（扩池后重选）。
2. **若选 A 并要走代码复现**：把 `chosen.per_class_members` 同步进 `code/utils.py:PER_CLASS_MEMBERS`。本批按纪律没有改代码；只上传 CSV 不依赖这一步，但用 `predict.py` 复现会按旧 7 成员表融合并报错。
3. **若选 C**：需要补 7 个“只有延迟”成员的概率，或补 5 个“只有概率”成员的延迟，再跑一次选择器；这一步会新增作业/产物，本次没有做。
4. **若选 A 上线**：先复测 `k04` 的预处理路径，确认 83.2 而不是 93.4；这是本批唯一一个会改变合规判断的数值敏感点。

---

### 附：本批没有做的事

- 没有为了让数字好看而删成员后重测整套集成；15 成员 FAIL 的结果原样保留。
- 没有把 5090 的数据混进最终 JSON；没有把 114385 的 195.02 ms 当作 A100 结果。
- 没有改 `ensemble_members.txt` 去凑候选池；没有改 `pick_latency_aware.py` 的 gate 或容差。
- 没有上传 `submission_latency.csv`；没有 push 任何分支。
