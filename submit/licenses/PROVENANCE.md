# 权重来源与合规溯源（PROVENANCE）

本文件是申报表 A1/A2/A5 的展开说明，并主动申报**探索阶段评估过、但最终未采用**
的全部外部权重。规则第 11 条把 "隐瞒医学预训练权重" 列为严重违规，所以这一节
宁可比要求写得更细。

---

## 1. 最终提交的 7 个成员

交付物 `model/*.pth` 就是这 7 个文件，全部由赛方提供的数据微调得到。

| # | 成员（run_id） | 结构 | 初始化 | 训练轮数 | 随机种子 |
|---|---|---|---|---|---|
| 1 | g04_densenet201_320_e10_s42_full | densenet201 | ImageNet-1k 官方权重 | 10 | 42 |
| 2 | i04_efficientnetv2s_full_e6_grouped_hflip_s42 | efficientnet_v2_s | ImageNet-1k 官方权重 | 6 | 42 |
| 3 | k01_convnext_t_320_e25_s7_full | convnext_tiny | ImageNet-1k 官方权重 | 25 | 7 |
| 4 | k04_convnext_s_320_e25_s42_full | convnext_small | ImageNet-1k 官方权重 | 25 | 42 |
| 5 | m02_convnext_t_ssl_320_e10_s42_full | convnext_tiny | **赛方数据自监督**（`code/ssl_pretrain.py`），无外部权重 | 10 | 42 |
| 6 | t02_efficientnetv2s_full_e8_grouped_hflip_s7 | efficientnet_v2_s | ImageNet-1k 官方权重 | 8 | 7 |
| 7 | v02_efficientnetv2m_full_e6_grouped_hflip_s42 | efficientnet_v2_m | ImageNet-1k 官方权重 | 6 | 42 |

全部输入分辨率 320×320，全部单标签头（10 类 sigmoid），无自定义层，
无量化/剪枝/重参数化。

## 2. 逐类成员子集

官方 AUC 是「逐类算完再平均」，因此每一类可以拥有自己的成员子集；
约束只有「部署并集 ≤ 500MB」（第 8 条），实际 **412.91 MB（fp32）**。

| 类别 | 使用的成员 |
|---|---|
| c1 纵隔心影增大 | k01, t02, v02 |
| c2 气胸 | g04, t02 |
| c3 肺部实变 | g04, k01, k04 |
| c4 肺炎 | k04, t02, v02 |
| c5 肺水肿 | g04, k01, k04, m02, v02, i04 |
| c6 心影扩大 | k04, m02, t02 |
| c7 肺不张 | k04, m02, t02 |
| c8 肺部阴影 | m02, i04 |
| c9 胸腔积液 | g04, k04, m02, i04 |
| c10 无异常发现 | g04, k01, i04 |

study 内多图聚合方式：**算术平均**。逐类子集内：**算术平均**。

## 3. 合规性核对（逐条对规则）

| 规则 | 要求 | 本队情况 |
|---|---|---|
| 第 1 条 | 仅非医学开放权重，按预训练主数据集判定 | ImageNet-1k（通用自然图像）✅ |
| 第 1 条 | 不得 NC 许可、不得 gated | BSD-3-Clause，公开下载无需登录 ✅ |
| 第 2 条 | 允许在官方数据上有监督微调 | 全部成员均在官方训练数据上微调 ✅ |
| 第 2 条 | 不得用外部医学数据做预训练/续训/SSL/伪标签 | 未使用 ✅ |
| 第 5 条 | 测试集图像不得进入训练/伪标签/阈值 | 未使用 ✅ |
| 第 6 条 | 推理期参数冻结；允许 TTA 与多模型集成 | 冻结；最终提交**未使用 TTA**，使用 7 模型集成 ✅ |
| 第 8 条 | 实际加载权重 ≤500MB | 412.91 MB（fp32），7 个成员 ✅ |
| 第 7 条 | 单图 ≤100ms，附 cost.py | cost.py 已交付，实测值见其输出 ⚠️ |

`m02` 的自监督预训练只用了赛方提供的训练数据，属第 2 条允许范围；
它**不含**任何外部权重，因此不进入 A1–A6 的"开源模型"清单。

---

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

1. 本队**曾有一次**线上提交（score 77.30）使用了含医学权重的成员
   （`n02_resnet50_biovil`、`i01_effv2s_distill5`）。
2. 该提交在合规审计中被认定为不合规，已**主动废弃**，之后的所有提交
   （77.51、以及后续版本）均只使用上表第 1 节的 7 个干净成员。
3. 本队当前最优线上成绩 **77.51** 即由这 7 个成员产生，不含任何医学权重。
4. 交付包内 `pretrain_model/` 不放权重本体，只放哈希清单与本说明 ——
   即便评审想复现训练，也只会经申报表 A2 的公开链接拿到 ImageNet-1k 权重。

### 4.2 为什么当初会试它们

医学预训练在本地验证集上的即时收益并不稳定（MoCo-CXR 约 +0.001~+0.003，
BioViL 约 +0.011），而规则第 1 条把「非医学」写成了硬门槛。为了拿 +0.01
去踩一条会导致「取消成绩并公示」的红线，收益风险比不成立 —— 这是弃用的直接原因。

---

## 5. 复现路径

```bash
# 1) 训练（示例：v02）
python code/train.py --config configs/v02_efficientnetv2m_full_e6_grouped_hflip_s42.yaml \
    --out results/repro/v02 --run-id repro_v02 --data-split splits/cv5.json

# 2) 生成提交（与历史 77.51 同一套成员与融合规则）
python code/predict.py --data-root /path/to/cxr_first --model-dir model \
    --out submission.csv --verify-against submission.csv

# 3) 延迟计费（第 7 条口径）
python code/cost.py submission.csv /path/to/cxr_first pictures_100 pictures_5
```
