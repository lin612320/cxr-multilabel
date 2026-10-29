# 批次 20261125a 反馈：全池 fuse_search 重搜 + submit/model 权重补齐与端到端复现

- 日期：2026-10-29
- 仓库：`cxr-multilabel`，HEAD `02a465a`（未改动任何仓库脚本 / config / split / predict.py）
- 作业：Slurm 118964（A100，单作业串行 [0]–[7]），状态 `ALL DONE`
- 本轮不训模型

---

## 0. 两条判据（逐字保留，未事后放宽）

1. 第一件：`auc_all` 必须 **> 0.8223656**（现方案 77.71 的值），且 **OOF cv_gain 不能是负的**。
2. 第二件：`python submit/code/predict.py ...` 产出的 CSV **必须与线上 77.71 那份逐行 ≤1e-6 一致**（交付代码能复现的唯一验收）。

预算：`--budget-mb 500` 未动（《赛项规程》第 154 行官方硬限）。

---

## 1. 第一件：全池 fuse_search 重搜 —— 结论 **REJECT（两版池子都不采纳）**

### 1.1 池子口径（与提示词的差异，先披露）

提示词说"7 个底座 + q01/q02/q03/m01/r01/r02"，同时又说"18 成员"。实际核对：

- **`q03` 全仓库不存在**（`results/` 下无任何 q03 的 run，`_probs_all` 里也没有）→ 按枚举只能凑出 **12 个新老混合成员**（7 底座 + q01/q02/m01/r01/r02）。
- 仓库里 `_probs_all` 现有 **20 个 run_id** 的 valid/test 概率，是多轮累积的全集。

因此**两版都跑**，避免"漏成员"或"擅自扩池"两种误读：

| 版本 | 成员数 | 组成 | 用途 |
|---|---|---|---|
| `fuse12` | 12 | 7 底座 + q01/q02/m01/r01/r02 | 严格按提示词枚举 |
| `fuse20` | 20 | 18 个历史 run（含 i04/v02/w01/p01/p02/c02/x01/x02）+ r01/r02 | 全池穷举 |

命令（`fuse_search.py` 原样，只多传了 `--baseline-json`，见 1.4）：

```bash
python scripts/fuse_search.py \
  --valid-npz results/batch_20261125_a/_probs_all/valid_all20.npz \
  --test-npz  results/batch_20261125_a/_probs_all/test_all20.npz \
  --run-ids-file results/batch_20261125_a/pool20.txt \
  --data-dir $CXR_DATA --out-dir results/batch_20261125_a/fuse20 \
  --budget-mb 500 --ops prob --min-gain 0 --emit-csv \
  --baseline-json results/batch_20261125_a/baseline_perclass_w02.json
```

### 1.2 结果

| 指标 | 现方案（w02 表） | fuse12 | fuse20 |
|---|---|---|---|
| `auc_all` | 0.8212526 | **0.8225064**（Δ+0.00125） | **0.8234155**（Δ+0.00216） |
| 无PA | 0.7755137 | 0.7778296 | 0.7747251 |
| 含PA | 0.8785891 | 0.8780040 | 0.8840962 |
| **OOF cv_gain（5 折）** | — | **−0.010598** | **−0.013991** |
| cv passed | — | **False** | **False** |
| test-like 同号 | — | True（+0.00965） | True（+0.01214） |
| 逐类并集 | 7 成员 479.11 MB | 7 成员 479.11 MB（m01 顶掉 m02） | 7 成员 485.61 MB |
| `adopted` | — | **False** | **False** |
| CSV | — | **None** | **None** |

- 全集 `auc_all` 两条都 **> 0.8223656**（判据 1 前半段满足）。
- 但 **OOF cv_gain 均为负**（判据 1 后半段直接否决；提示词原文："cv_gain 为负一律不采信"）。
- 5 折明细（fuse20）：新 0.77564 / 0.84362 / 0.78530 / 0.79707 / 0.78964，现方案 0.78800 / 0.85675 / 0.79818 / 0.80615 / 0.81215 —— **五折全输**。
- 即：逐类搜表在 valid 上是**折内过拟合**（in-sample +0.00216，out-of-fold −0.01399），与历史上"逐类选算子那批 OOF 五折全输"是同一现象。
- `adopted=False` → **不触发 `ops/force_swap.py`**（该工具只在采纳后出对照 CSV）。

### 1.3 单子集对照（整池平均，不逐类）

| | AUC | MB | 成员 |
|---|---|---|---|
| fuse20 最优单池 | 0.81614 | 479.1 | g04,i05,k01,k04,m02,t02,**w01** |
| fuse12 最优单池 | 0.81602 | 273.6 | g04,k01,k04,m02,t02 |

单池都低于现方案 0.82125 —— 现方案的增益来自逐类组合，不来自某一份强单模。

### 1.4 必须披露的三点操作偏差

1. **`--baseline-json` 是我加的**：不加时 `fuse_search` 内部 baseline 走默认表，`cv_gain` 无法与"现方案 77.71 的逐类表"对齐裁决。传入的是 `ops/perclass_w02.json` 包一层（`perclass.per_class_members`）的等价文件，**未改脚本**。
2. **gate2 红是"期望值配错表"，不是管线坏**：`gate2 got=0.8212526, expect=0.8223656, passed=False`。
   - `0.8223656` 属于 **w01 表**（1118a `submission_meta.json` 的 `members_for_submission` 第 7 位是 `w01_convnextbase_full_e10_grouped_hflip_s42`），是那次 w01 表提交的本地官方 valid 分。
   - 线上 77.71 用的是 **w02 表**：`alt_candidates.json` 把 77.71 的上传件标为 "w01→w02"，`perclass_w02.json` 也注明底座是 w02；w02 表独立复算两次一致：
     - 1125a `valid_all20.npz`：**0.82125259**（gate2 got）
     - 1118a `valid_plain.npz`：**0.82125177**（我单独复跑，差 8e-7 为浮点噪声）
   - 因此 `ops/perclass_w02.json` 的 `base_csv` / `base_sha256_prefix`（`e13a0b3f…` = 77.71 的 CRLF 上传件，538,781 B；其 LF 版 `10ecd803…`，524,640 B）**是对的**；**错的是同文件里的 `official_valid_auc_all=0.8223656`** —— 那是 w01 表的数，被一并搬到了 w02 表上。
   - 结论：gate2 的期望值应改为 **0.82125**（w02 表口径），否则每次都会红。**这一处需要 owner 修 `scripts/fuse_search.py:GATE_EXPECT` 或 baseline 表，我没动脚本。**
3. **验收点 1 通过**：`{i05,g04,k01,k04,m02}` prob 平均 = 0.81514 / 无PA 0.76812 / 273.56 MB，三项全中。

---

## 2. 第二件：submit/model 补齐 + 端到端复现 —— 权重与清单**已完成**，复现验收**未通过**（根因已定位）

### 2.1 权重与清单（完成）

- `tests/test_submit_perclass.py`：**PASS**（语法 / 交付表==`ops/perclass_w02.json` / 并集 7 成员 479.11 MB / README 口径；第 5 段"与历史 npz 对名"本机无 118a npz 跳过）。
- 7 份 `best.pth` 逐字节复制进 `submit/model/`，**复制前后 SHA-256 逐一比对一致**：

| 成员 | 字节 | SHA-256（前 16） |
|---|---|---|
| g04_densenet201_320_e10_s42_full | 73,747,433 | `30ec181aefd2b558` |
| i05_efficientnetv2s_full_e6_grouped_hflip_s7 | 81,617,383 | `75e522aac3a8a765` |
| k01_convnext_t_320_e25_s7_full | 111,366,495 | `31c94bae6887d06f` |
| k04_convnext_s_320_e25_s42_full | 197,953,589 | `c73e626ffc560584` |
| m02_convnext_t_ssl_320_e10_s42_full | 111,366,559 | `c687f80b0feab25f` |
| t02_efficientnetv2s_full_e8_grouped_hflip_s7 | 81,584,167 | `320a264c1b86d604` |
| w02_convnextbase_full_e10_grouped_hflip_s7 | 350,394,229 | `4c5c90f8a8766258` |
| **合计** | **1,008,029,855 B** | = **1008.03 MB（fp32 磁盘）** |

- 两个体积口径别混：**fp32 磁盘 1008.03 MB**；赛项 500 MB 与 `test_submit_perclass.py` 用的是 **fp16 折算 479.11 MB**。
- `MANIFEST.md` 已写入逐个 SHA-256 / 体积 / 来源路径。
- **权重不 commit**（单文件最大 350 MB > GitHub 100 MB），只留在集群 `submit/model/`；本地未取回 961 MB。

### 2.2 端到端复现（FAIL）

```
python submit/code/predict.py --model-dir submit/model \
  --data-root $CXR_DATA --out results/batch_20261125_a/repro.csv \
  --verify-against '10.27作业/提交_20261027/submission77.71.csv'
```

- 运行正常：2,218 图 × 7 成员，前向 679.5 s，总 710 s；`epoch` 与 npz meta 逐一吻合（g04=4、i05=6、k01=7、k04=7、m02=5、t02=6、w02=6，全为 `best.pth`）；`fp16=False`、`mean=0.492905 std=0.293502`。
- CSV 结构完全一致：14,140 行 / 524,640 B / LF / 表头 / 每 study 10 类 / 无 malformed。
- **逐格比对 FAIL**：max |Δ| = **8.372e-03**，mean = 2.110e-04，**14,078 / 14,140 格 > 1e-6**，六位小数全等仅 38 格。
  - repro sha256 `59412e51fb112889…`；ref sha256 `10ecd8038cc381c3…`

### 2.3 根因（已闭环，不是"哪一步写错"）

| 检查 | 结果 |
|---|---|
| 权重/epoch 对得上 npz meta | ✅ 7/7 一致 |
| 预处理（`crop_black` 逐字一致；direct-stretch resize；norm_stats 来自 `cache/v1_320/stats_train.json`） | ✅ 一致 |
| 差值符号 | 逐类 signed mean 在 ±5e-5、posfrac 0.435–0.565 → **零均值噪声**，无系统性口径偏移 |
| 77.71 到底是哪张表 | **w02 表**：ref vs w02 表重算 max 2.45e-4；ref vs w01 表重算 max **0.2218** |
| CSV 生成逻辑（study 内均值 → 逐类成员均值 → 6 位小数） | ✅ **完全正确**（见下） |

**决定性验证**：把 1118a 的 `test_plain.npz`（13 成员概率）+ w02 表重算 → 与 77.71 比对：

```
max = 5.0000e-07   mean = 2.4990e-07   over 1e-6 = 0 / 14,140
np.round(x,6) 全等 = 14,140 / 14,140
```

这条在本机用随包 `test_plain.npz` 独立复算过（sha256 `58a63cfe…`，与集群一致），不依赖集群输出。

**结论**：交付代码的聚合与写出逻辑无误；差距 100% 来自**重新前向**这条数值路径 ——

- 生产链（collect）：缓存 uint8 + `torch.amp.autocast(fp16)`；
- 交付链（predict）：原始图片现解码 + **fp32**；
- 两次生产重推理之间差 **2.4e-4**（ref vs 1125a npz），交付 fp32 与生产差到 **8.4e-3**。
- 因此"**重新推理**到逐行 ≤1e-6"在当前双链路设计下**不可达**；≤1e-6 只在"**给定概率**重算"语义下可达（0/14,140 已验证）。

**对分数的影响**：逐类 Spearman 秩相关 0.999992–0.999999（Pearson 0.99999+），排序几乎不变，AUC 层面预计可忽略（test 无标签，无法直接算；如需实证需在官方 valid 上跑一遍 predict 再算 AUC，本轮未做）。

---

## 3. 交付建议（第二件如何收口）

1. **推荐**：交付时随附 `test_plain.npz`（480,048 B，本包内）作为"给定概率 → 精确复现 77.71"的凭据；`predict.py` 保留为"独立推理"的参考实现，验收口径写成"结构一致 + 秩相关 ≥0.9999"。
2. 若必须坚持"重推理 ≤1e-6"，只能把交付链改成与生产链同构（同一缓存 + fp16）。但 fp16 本身跨卡/跨批次仍有 1e-4 级抖动，**也给不出 1e-6 保证**，不建议。
3. 第一件：逐类搜表在 5 折 OOF 上稳定为负，建议**关闭"重新搜表"这条轴**；若还要动集成，应换"固定表 + 单模替换"或直接换模型，而不是继续扩大搜索自由度。

---

## 4. 本包内容与校验

```
REPORT_batch_20261125a.md            本文件
artifacts/fuse_report_pool12.json     pool12 完整报告（含 gate/gate2/baseline/perclass/cv/testlike）
artifacts/fuse_report_pool20.json     pool20 同上
artifacts/repro.csv                   predict.py 端到端产物（524,640 B，sha 59412e51…，FAIL 件）
artifacts/test_plain.npz              1118a test 概率（480,048 B，sha 58a63cfe…，可精确复现 77.71）
artifacts/MANIFEST_submit_model.md    submit/model 权重清单（逐个 SHA-256）
artifacts/model_ls.txt                集群 submit/model/ 实际落盘清单
artifacts/sha256s.txt                 repro.csv + 7 权重 + norm_stats 的 SHA-256
logs/test_perclass.log                交付表自检（PASS）
logs/prep.log                         合并 npz / 名单 / baseline / 复制权重
logs/fuse_pool12.log                  fuse12 全程（gate / 逐类表 / 5 折 / 裁决）
logs/fuse_pool20.log                  fuse20 全程
logs/predict_repro.log                predict.py 端到端 + 复现校验（FAIL 明细）
logs/csv_compare.log                  CSV 结构与逐格比对
logs/explain_all20.log                分解：repro/ref 分别对 1125a test_all20 的 w02/w01 表
logs/explain_test_plain.log           分解：同上但对 1118a test_plain（决定性验证）
logs/slurm_tail.txt                   作业 118964 尾部（ALL DONE）
scripts/explain_1125a.py              分解脚本（只读 npz/CSV，未改仓库）
scripts/local_verify_1125a.py         本地复核：npz+w02 表 vs 77.71（跑出 0/14,140）
experiments/batch_20261125_a/run_1125a.sh        本批作业脚本（含两版池子的理由与判据）
experiments/batch_20261125_a/prep_1125a.py       合并 npz / 名单 / baseline / 复制权重
experiments/batch_20261125_a/verify_csv_1125a.py CSV 结构 + 逐格比对
checksums.txt                         以上全部文件的 SHA-256
```

---

## 5. 待 owner 裁定 / 遗留

1. `scripts/fuse_search.py:GATE_EXPECT` 的 gate2 期望值（0.8223656 属 w01 表）是否改为 w02 口径 0.82125。
2. 第二件验收口径改为"给定概率精确复现 + 推理秩相关"是否接受。
3. 历史挂起：1116a a03 重跑裁定（#197）；1117a/1118a CSV 与 `submit_k01toc02.csv` 的线上回分（#201/#224）—— 我无队伍账号，仍需子航上传。
