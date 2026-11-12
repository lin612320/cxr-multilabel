# 权重来源与合规溯源（PROVENANCE）

本文件是申报表 A1/A2/A5 的展开说明，并主动申报**探索阶段评估过、但最终未采用**的
全部外部权重。规则第 11 条把「隐瞒医学预训练权重」列为严重违规，所以这一节
宁可比要求写得更细。

对应成绩：**线上 77.32（记录号 37766）**，`submission.csv` sha256
`3332f14b8c9717068a6586a39ae91d72957c00241651f13309041883246d68eb`。

---

## 1. 最终提交的 5 个成员

交付物 `model/*.pth` 就是这 5 个文件（**FP16 存储副本**，见第 3 节体积口径）。
全部由赛方提供的数据微调得到，输入分辨率统一 320×320，单标签头（10 类 sigmoid），
无自定义层、无剪枝、无重参数化、无量化推理。

| # | 成员（run_id） | 结构 | 初始化 | 训练轮数 | 种子 | 磁盘字节(FP16) |
|---|---|---|---|---|---|---|
| 1 | `k01_convnext_t_320_e25_s7_full` | convnext_tiny | ImageNet-1k 官方权重 | 25 | 7 | 55.68 MB |
| 2 | `k04_convnext_s_320_e25_s42_full` | convnext_small | ImageNet-1k 官方权重 | 25 | 42 | 98.98 MB |
| 3 | `m02_convnext_t_ssl_320_e10_s42_full` | convnext_tiny | **赛方官方训练集自监督**（`code/ssl_pretrain.py`）+ 官方训练集微调 | 10 | 42 | 55.68 MB |
| 4 | `t02_efficientnetv2s_full_e8_grouped_hflip_s7` | efficientnet_v2_s | ImageNet-1k 官方权重 | 8 | 7 | 40.79 MB |
| 5 | `w02_convnextbase_full_e10_grouped_hflip_s7` | convnext_base | ImageNet-1k 官方权重 | 10 | 7 | 175.20 MB |

> 上表字节为 FP16 存储副本的实际磁盘字节，与 `文件清单.md`、`SHA256SUMS.txt` 一致。
> **FP32 原始文件的字节合计 852.67 MB**（k01 111.37 / k04 197.95 / m02 111.37 /
> t02 81.58 / w02 350.39 MB），超出 500 MB 上限，所以交付包里放的是 FP16 副本；
> 加载时 `load_state_dict` 自动升回 FP32 参与计算（存储 FP16、计算 FP32）。

## 2. 逐类成员子集

官方 AUC 是「逐类算完再平均」，因此每一类可以拥有自己的成员子集；约束只有
「部署并集 ≤ 500 MB」（第 8 条）。权威文件是 `model/per_class_members.json`，
与 `code/utils.py:PER_CLASS_MEMBERS` 逐条一致（有单测 `tests/test_submit_perclass.py`）。

| 类别 | 使用的成员 |
|---|---|
| c1 纵隔心影增大 | k01, k04, t02 |
| c2 气胸 | k01, t02 |
| c3 肺部实变 | k01, k04, t02 |
| c4 肺炎 | k04, t02, w02 |
| c5 肺水肿 | k04, w02 |
| c6 心影扩大 | k04, w02 |
| c7 肺不张 | k04, m02, t02, w02 |
| c8 肺部阴影 | m02, t02, w02 |
| c9 胸腔积液 | k04, m02, w02 |
| c10 无异常发现 | k01, k04, m02, t02, w02 |

推理后处理（全部固定参数、无拟合）：
1. study 内多图 → **算术平均**；
2. 逐类子集内 → **算术平均**；
3. `p = 0.65·mean + 0.35·max`（`blend_w = 0.65`，在官方验证集上选定后写死）；
4. 同一 Subject 的多个 study → `p' = 0.85·p + 0.15·同患者均值(含自身)`
   （`alpha = 0.85`，同样在验证集上定死，测试时写死、不拟合）。

## 3. 合规性核对（逐条对规则）

| 规则 | 要求 | 本队情况 |
|---|---|---|
| 第 1 条 | 仅非医学开放权重，按预训练主数据集判定 | ImageNet-1k（1000 类通用自然图像）✅ |
| 第 1 条 | 不得 NC 许可、不得 gated | torchvision 权重，BSD-3-Clause，公网直接下载无需登录 ✅ |
| 第 2 条 | 允许在官方数据上有监督微调 | 5 个成员均在官方训练数据上微调 ✅ |
| 第 2 条 | 不得用外部医学数据做预训练/续训/SSL/伪标签 | 未使用 ✅ |
| 第 3 条 | 验证集可并入训练，但并入后不得再用于选型 | **未并入**，只用于选成员表与后处理常数 ✅ |
| 第 5 条 | 测试集图像不得进入训练/伪标签/阈值/归一化统计量 | 未使用；`norm_stats.json` 是训练集统计量 ✅ |
| 第 6 条 | 推理期参数冻结；允许 TTA 与多模型集成 | 全部冻结、eval 模式；**未使用 TTA**，用 5 模型逐类集成 ✅ |
| 第 7 条 | 单图 ≤100 ms，附 cost.py | `cost.py` 已交付，自测 83.49 ms ✅ |
| 第 8 条 | 实际加载权重 ≤500 MB（解压后文件字节） | `model/` 实测 426.33 MB ✅ |

`m02` 的自监督预训练只用了赛方提供的**官方训练集**，属补充说明四允许范围，
已在申明清单 B4 申报。

## 4. 探索阶段评估过、最终未采用的外部权重（主动申报）

以下权重在**实验阶段**曾下载并做过对照实验，结论一律为「不采用」或「不合规」。
最终交付的 `model/` 中**不含**任何一项，`code/` 中也没有加载它们的代码路径。

| 权重 | 来源 | 医学主数据集 | 结论 |
|---|---|---|---|
| `mocoxr_densenet121_d1w.pth` | MoCo-CXR（Stanford MLG，Apache-2.0） | 是（CXR） | 第 1 条不允许 → 弃用 |
| `mocoxr_resnet18_r8w.pth` | 同上 | 是 | 同上 |
| `mocoxr_resnet50_r5w.pth` | 同上 | 是 | 同上 |
| `xrv_densenet121_all.pth` | torchxrayvision（Apache-2.0） | 是（NIH/CheXpert/MIMIC 等） | 同上 |
| `xrv_densenet121_chex.pth` | 同上 | 是 | 同上 |
| `xrv_densenet121_nih.pth` | 同上 | 是 | 同上 |
| `xrv_densenet121_pc.pth` | 同上 | 是 | 同上 |
| `biovil_t_image_model_proj_size_128.pt` | BioViL（Microsoft，MSRLA） | 是（MIMIC-CXR） | 同上 |
| `biovil_t_resnet50.pth` | 同上 | 是 | 同上 |

### 4.1 必须说明的历史事实

1. 本队**曾有一次**线上提交使用了含医学权重的成员（`n02_resnet50_biovil`、
   `i01_effv2s_distill5`）。该提交在自查中被认定为不合规，已**主动废弃**，
   其后所有提交均只使用第 1 节这 5 个（或同源同干净谱系的）成员。
2. 本队当前认定得住的最好成绩 **77.32** 由这 5 个成员产生，不含任何医学权重。
3. 交付包内 `pretrain_model/` 不放权重本体，只放哈希清单与说明 ——
   即便评审想复现训练，也只会经申报表 A2 的公开链接拿到 ImageNet-1k 权重。

### 4.2 为什么当初会试它们

医学预训练在本地验证集上的即时收益并不稳定（MoCo-CXR 约 +0.001~+0.003，
BioViL 约 +0.011），而规则第 1 条把「非医学」写成了硬门槛。为拿 +0.01 去踩一条
会导致「取消成绩并公示」的红线，收益风险比不成立 —— 这是弃用的直接原因。

## 5. 复现路径

```bash
# 1) 推理复现（材料包根目录，无需额外参数）
python code/predict.py --data-root /path/to/cxr_first --model-dir model --out submission.csv

# 2) 耗时与一致性（官方第 7 条口径）
python cost.py submission.csv /path/to/cxr_first pictures_100 pictures_5 --model-dir model

# 3) 训练复现（示例：k04；需要赛方官方训练数据）
python code/train.py --config configs/k04_convnext_s_320_25ep_s42.yaml \
    --out results/repro/k04 --run-id repro_k04 --data-split splits/cv5.json
```
