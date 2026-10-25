# 最终提交材料（2026 第八届全国高校计算机能力挑战赛 · 人工智能挑战赛）

胸部 X 光多标签分类（10 类，study 级 macro-AUC）。

## 1. 目录结构（对应官方附录 A）

```
.
├── code/
│   ├── train.py            训练入口（与线上真实训练同一份代码）
│   ├── predict.py          从原始图片目录生成 submission.csv
│   ├── model.py            模型结构（推理侧唯一需要的结构代码）
│   ├── utils.py            预处理 / 权重装载 / study 聚合 / CSV 读写
│   ├── cost.py             单图端到端延迟计费（第 7 条）
│   ├── requirements.txt    依赖清单
│   ├── dataset.py          数据读取（predict/train 共用）
│   ├── submission.py       提交文件写入与格式校验
│   ├── calibrate.py        分体位子组评估
│   ├── ssl_pretrain.py     成员 m02 的自监督预训练
│   └── make_submission.py  工程内旧的提交入口（保留以便对照）
├── model/
│   ├── *.pth               7 个微调成员（fp32，合计 412.91 MB）
│   ├── norm_stats.json     归一化统计量（mean=0.492905, std=0.293502）
│   └── MANIFEST.md         权重 SHA-256 与体积清单（打包时生成）
├── pretrain_model/         ImageNet-1k 预训练权重说明与下载校验方法
├── licenses/
│   ├── LICENSE_torchvision.txt   BSD-3-Clause 全文
│   ├── NOTICE_imagenet1k.md      上游主数据集说明（规则第 1 条）
│   └── PROVENANCE.md             逐项来源、成员表、未采用权重申报
├── cost.py                 延迟计费（与 code/ 平级，符合附录 A）
├── 模型核验材料与数据申明清单.xlsx   A1–A6
└── submission.csv          历史最高分提交（77.51）
```

## 2. 三条复现命令

```bash
pip install -r code/requirements.txt

# 2.1 生成提交（与 submission.csv 逐字节一致）
python code/predict.py --data-root /path/to/cxr_first --model-dir model \
    --out out.csv --verify-against submission.csv

# 2.2 延迟计费（第 7 条口径：3 轮 × 100 图，batch=1 串行）
python cost.py submission.csv /path/to/cxr_first pictures_100 pictures_5

# 2.3 训练一个成员（示例 v02，其余成员同法换 config）
python code/train.py --config configs/v02_efficientnetv2m_full_e6_grouped_hflip_s42.yaml \
    --out results/repro/v02 --run-id repro_v02 --data-split splits/cv5.json
```

`predict.py --verify-against` 会逐值比对并与参考文件对齐到 1e-6；
`cost.py` 的计时口径、预热、轮次完全按第 7 条实现，且**只调用
`utils.py` 里同一份推理逻辑**，另附 `--verify-full` 做全量复现校验。

## 3. 模型与融合规则

7 个成员、5 种 backbone，全部 ImageNet-1k 预训练后在赛方数据上微调。

| 成员 | 结构 | 轮数 | 种子 |
|---|---|---|---|
| g04 | densenet201 | 10 | 42 |
| i04 | efficientnet_v2_s | 6 | 42 |
| k01 | convnext_tiny | 25 | 7 |
| k04 | convnext_small | 25 | 42 |
| m02 | convnext_tiny（赛方数据自监督初始化） | 10 | 42 |
| t02 | efficientnet_v2_s | 8 | 7 |
| v02 | efficientnet_v2_m | 6 | 42 |

融合方式：**逐类选择成员子集后取算术平均**；study 内多图取算术平均。
逐类表见 `licenses/PROVENANCE.md` 第 2 节，代码常量在 `code/utils.py:PER_CLASS_MEMBERS`。

本地官方验证集（859 study）macro-AUC：

| 配置 | macro-AUC |
|---|---|
| 逐类融合（本提交） | 0.82208 |
| 同 7 成员统一平均 | 0.81602 |
| 最强单模 v01(convnext_base, e6, s42) | 0.80540 |

## 4. 合规摘要（逐条对规则）

- **第 1 条**：全部权重来自 torchvision ImageNet-1k，主数据集为通用自然图像；
  BSD-3-Clause，非 NC、非 gated，公网可直接下载。
- **第 2 条**：只在赛方数据上有监督微调；无外部医学数据参与预训练/续训/自监督/伪标签。
  `m02` 的自监督预训练仅用赛方训练数据。
- **第 3 条**：**未**将验证集并入训练（因此可合法用于 checkpoint 选择与阈值分析）。
- **第 5 条**：测试集图像未进入任何训练环节，未使用测试集统计量/阈值/先验。
- **第 6 条**：推理期参数冻结；最终提交**未使用 TTA**，使用 7 模型集成（规则明确允许）。
- **第 8 条**：推理实际加载 412.91 MB（< 500 MB）。
- **第 11 条**：探索阶段评估过的医学预训练权重全部未采用，逐项申报于
  `licenses/PROVENANCE.md` 第 4 节（含一次已废弃的历史提交说明）。

## 5. 延迟实测

见 `cost.py` 输出。判定口径：100 张固定集合、batch=1 串行、3 轮、每图 3 次均值
再对 100 张平均，上限 **100 ms/张**（主办方硬件）。

当前 7 成员集成的单图延迟与上限的关系、以及「压到上限以内」的备选成员组合，
记录在 `licenses/PROVENANCE.md` 与工程内 `reports/` 的实测表中。
若主办方硬件为 T4 级别，7 成员集成会超限 —— 交付前需按实测结果替换为
低延迟子集（`predict.py --members` 可直接切换，融合规则同步裁剪）。
