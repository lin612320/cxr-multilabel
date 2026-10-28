# PROJECT_HANDOFF.md · 项目交接总文档

> 面向：新接入的 GPT-6 辅助审查 Agent
> 快照时间：2026-10-20
> 代码版本：`main` @ `3000ec317fe2726c9b8c2e76a2d645bc2df96795`
> 配套文件：`CURRENT_STATE.md`（当前状态）、`EXPERIMENT_INDEX.md`（实验索引）、`CODE_AUDIT_TARGETS.md`（审查重点）
> 完整历史：`项目历程复盘.md`

**本文档的写法约定：**

- 「✅ 实测」= 有代码、配置、日志或预测文件可以追溯
- 「📄 文献」= 引用公开论文结论，**不是本项目实测**
- 「⚠️ 推测」= 团队判断，尚未验证
- 「🔴 规则不明确」= 官方未明确，不要当正式规定

---

## 一、项目身份

### 1.1 赛事

| 项 | 内容 |
|---|---|
| 赛事全名 | **2026 年第八届全国高校计算机能力挑战赛** |
| 赛项 | 人工智能挑战赛 |
| 主办 | 全国高等学校计算机教育研究会 |
| 题目 | **胸部 X 光片（Chest X-ray）多标签分类** |
| 信息发布 | http://www.ncccu.org.cn/index/Paper/case1.html |
| 赛事咨询 QQ 群 | 419749778 |
| 截止 | 区域赛 2026-11-13 23:59；晋级公示 11-18；国赛 11-19 ~ 11-24 |
| 复赛要求 | **预测 csv 与模型都要提交给主办方验证** |

### 1.2 代码仓库

| 项 | 内容 |
|---|---|
| 仓库 | **`git@github.com:lin612320/cxr-multilabel.git`** |
| 分支 | 只有 `main`（`origin/main` 是唯一远程分支），**无开发分支** |
| 最新 commit | `3000ec3` feat(batch28): LDAM / DRW 损失实验 |
| 工作区状态 | 有未提交文件（见 `CURRENT_STATE.md` 第八节） |

> ⚠️ **重要澄清**：新 Agent 此前连接的 `https://github.com/thinanphen/faron-openjiuwen-agentgroup`
> **与本项目无关**。本项目只有上面这一个仓库。

### 1.3 目录结构与代码有效性

| 路径 | 作用 | 有效性 |
|---|---|---|
| `PROJECT.md` | 工作协议、比赛硬约束、已实测事实、协作纪律 | ✅ **当前有效，必读** |
| `CURRENT_STATE.md` / `EXPERIMENT_INDEX.md` / `PROJECT_HANDOFF.md` / `CODE_AUDIT_TARGETS.md` | 本次交接文件 | ✅ |
| `项目历程复盘.md` | 从开始到 10-20 的完整历程 | ✅ |
| `src/train.py` | **训练主程序**（839 行）：模型构建、损失、训练循环、评估 | ✅ 核心 |
| `src/dataset.py` | 图像缓存 `CXRCache` 与数据集 `CXRDataset`、数据增强 | ✅ 核心 |
| `src/calibrate.py` | 两种评估口径（fold-0 原始 / test 配平）、聚合 | ✅ 核心 |
| `src/make_submission.py` | 多 checkpoint 概率平均 → 提交 CSV | ✅ 核心 |
| `src/eval_official_valid.py` | 在官方 valid 上评估 | ✅ 核心 |
| `src/eval_ens_official.py` | 跨折集成的官方口径评估 | ✅ 在用 |
| `src/crt.py` | cRT 分类器重训（Kang et al.） | ⚠️ 曾用，**当前未发现在效收益** |
| `src/submission.py` | 提交格式校验 | ✅ **必须用于每次提交前** |
| `scripts/convert_moco_weights.py` | MoCo-CXR → torchvision 格式 | ✅ 在用（f04 依赖） |
| `scripts/convert_xrv_weights.py` | torchxrayvision → torchvision 格式 | ⚠️ 权重已验证无效，转换器本身可用 |
| `experiments/batch_*/` | 各批次配置、`submit.sh`、`job.sh`、`作业单.md` | 见实验索引 |
| `splits/cv5.json` | 5 折病人级切分，md5 `bb6f3d283154c2aee6cf898dd9db33cd` | ✅ **不可改动** |
| `tmp/` | 本机验证脚本、历史 `val_pred.npz` | ❌ gitignored，实验副产物 |
| `weights/` | 胸片预训练权重（268MB） | ❌ gitignored |
| `cache/` | 图像缓存 `v1_320` / `v1_384` | ❌ gitignored |

**已废弃/不再维护：**

- `experiments/batch_20261021_a/`（容量曲线，从未运行，结论已被 `batch_20261025_a` 覆盖）
- `experiments/batch_20261022_a/`（xrv 权重，已被 `batch_20261024_a` 取代）
- `experiments/batch_20261019_a/`（作为实验已废弃，但它的 `job.sh` / `l2_paths.env` **是所有后续批次的基础设施，不要删**）

---

## 二、核心算法与实现逻辑

### 2.1 数据部分

**组织方式**

```
D:/cxr_data/cxr_first/          # 数据根目录（环境变量 CXR_DATA）
├── train.csv     30,344 行 / 18,513 study   （有 Predict_class 标签）
├── valid.csv      1,422 行 /    859 study   （有标签）
├── test.csv       2,218 行 /  1,414 study   （无标签，列里没有 Predict_class）
└── train/ valid/ test/  ← 图像
```

✅ 实测：`Predict_class` 是**长表**，一行 = 一个 (Dicom, class) 组合。

**study / patient 级划分**

- 主管单位是 **study**（一次检查），一个 study 可能有 1 张或多张图（AP/PA 等体位）
- 图片级预测 → **study 内取 `max`** 聚合成 study 级概率 → 算 AUC
- ✅ 实测：test 的 1,414 study 对应 2,218 图

**fold-0 的生成逻辑**

- 文件：`splits/cv5.json`，**按 `Subject_id`（病人）分 5 折**，避免同一病人的片子跨训练/验证
- 代码入口：`src/dataset.py::build_datasets`（第 258 行起）
- 取 `fold=0` 时：train = 其余 4 折（24,283 图 / 14,810 study），valid = 第 0 折（6,061 图 / **3,703 study**）

**预处理**

- ✅ 缓存阶段已做**黑边裁剪**（胸片四周的纯黑区域），裁剪后统一 resize 到 320（或 384）并缓存成 `.npy`
- 归一化用**从训练集实测的 mean/std**（`src/dataset.py::compute_stats`，单通道）
- 缓存为单文件 `images.npy` + 扁平 `index.json`，`meta.json` 记录 `entries_by_split`

**数据增强（刻意保守）**

`src/dataset.py::build_transform`（第 156 行）：

```python
T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1))
T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.2)
```

**刻意不加的**（代码注释里有理由）：

- ❌ 水平翻转 —— 胸片有左右侧别，翻转会让「左侧胸腔积液」变成「右侧」
- ❌ 重度裁剪 —— 黑边已裁掉，再裁会切掉肺尖
- ❌ Cutout/Erasing —— 多标签任务里可能抹掉唯一病灶证据

**类别分布（fold-0 实测每类正例数）**

```
A=124  B=181  C=189  D=283  E=472  F=762  G=795  H=906  I=961  J=1337
```

长尾比 **10.7 : 1**（不算极端，这一点影响后续所有 loss 设计的预期）。

**数据泄漏防护**

| 风险 | 防护 |
|---|---|
| 同一病人跨 train/valid | `cv5.json` 按 `Subject_id` 分折 |
| 用 valid 调参后又在 valid 上报 | 见 2.3，用 fold-0 和官方 valid 两个口径分开 |
| 全量训练模型在 fold-0 上评估 | **禁止**。全量训练模型的唯一干净口径是官方 valid |
| 用 test 做任何事 | 规则禁止，且 test 无标签 |

### 2.2 训练部分

**模型与权重来源**

- `src/train.py::build_model`（第 176 行）：`weights="DEFAULT"` → torchvision 官方 ImageNet 权重
- `src/train.py::_replace_head`（第 110 行）：按架构名换 10 类头（支持 densenet / resnet / convnext / swin / efficientnet / vit / maxvit）
- `src/train.py::_resize_vit_pos_embed`（第 136 行）：ViT 位置编码插值（torchvision 的 ViT 有 `image_size` 断言且无 `interpolate_pos_encoding`，320 输入会直接崩，这是为此新增的）
- `init_from`（配置键）：从本地 `.pth` 加载骨干（用于 MoCo-CXR / torchxrayvision 权重）

**超参（当前主线）**

| 项 | 值 |
|---|---|
| 输入分辨率 | 320（384 只用于少数对照实验） |
| 优化器 | AdamW |
| lr | 1e-4（骨干），head 用 `head_lr_mult=10` → 1e-3 |
| 调度 | warmup 1 epoch + cosine 退火 |
| weight decay | 1e-4 |
| batch size | 32 |
| epoch | 10（Swin 用 14） |
| amp | 启用（fp16 + GradScaler） |
| 梯度裁剪 | 5.0 |

**损失函数**

- 主线：`BCEWithLogitsLoss(pos_weight=来自训练集正负比，clamp 到 20)`
- 可选项：`AsymmetricLoss`（**已验证无效**）、`MultiLabelLoss`（LDAM margin + DRW 类权重，**待验证**）

**checkpoint 选择**

- **按验证集 macro-AUC 取最好的那个 epoch**，保存为 `best.pth`
- 若整轮都没有超过基线，`src/crt.py` 有保护：存为 `crt_no_gain.pth` 并保留原权重

**全量数据重训（当前提交用的方式）**

- 配置键 `valid_official: true` → `src/dataset.py::build_datasets`（第 272 行）走另一条分支：
  train = **train.csv 全部 30,344 图**，valid = **官方 valid.csv**（仅用于挑 best epoch，不参与梯度）
- 这样比 CV 折多 25% 数据，✅ 实测 4/4 同配置对照为正，均值 **+0.0030**

**集成的推理与融合**

- `src/make_submission.py::predict`（第 46 行）：多个 checkpoint 各自推理 → **概率等权算术平均**
- study 级聚合：`max`
- ✅ 实测：等权算术平均是最优融合方式，rank 平均 −0.0024、几何平均 −0.0050、每类最优权重 −0.0034、每类最优子集 −0.0065（5 折 CV，见 `CODE_AUDIT_TARGETS.md`）

### 2.3 评估部分

**两套完整流程**

| 口径 | 命令 | 规模 | 适用 |
|---|---|---|---|
| fold-0 | `python src/train.py --config …`（训练时自动评）或 `src/calibrate.py` | 3,703 study | CV 折训练的模型 |
| 官方 valid | `python src/eval_official_valid.py --ckpt … --cache-dir …` | 859 study | **全量训练模型的唯一干净口径** |

**Macro-AUC 的实现**

- `src/calibrate.py::per_class_auc`：逐类 `sklearn.metrics.roc_auc_score`
- `src/calibrate.py::macro_of`：10 类算术平均（**不是加权平均**，所以弱类增益与强类同等重要）

**bootstrap 置信区间**

- 做法：对 study 索引有放回重采样 1000~2000 次，每次重算 macro-AUC，取 2.5/97.5 分位
- 用途：`paired bootstrap`（同一批重采样索引下比较两个模型）判断某改进是否显著
- ✅ 实测：官方 valid 上 A 类（24 个正例）的 AUC 95% CI 半宽 **±0.0947**，I 类（260 正例）±0.0198

**折扣校准**

见 `CURRENT_STATE.md` 第四节。公式 `线上 = 等效 fold-0 × 100 − 5.22`，三个校准点。

**多实验比较的统计准则**

- 差异 **< 0.005** 一律视为噪声，不做动作
- 方法对比要求 **≥3 个 seed**；集成成员对比用 paired bootstrap
- ⚠️ **本项目的实际执行并不严格**：大量结论是单 seed 单折得出的，只能算「方向性证据」。这一点在 `CODE_AUDIT_TARGETS.md` 里列为待审问题。

**集成选型是否存在选择偏差**

- **存在，且已量化**：34 个 fold-0 模型全池穷举出的「最优 4 个组合」，在随机抽 5 个模型的 1000 次分布中位于第 100 百分位 —— 说明「挑过」的成分存在
- 缓解：优先选**架构多样性**的组合而不是纯按分数挑；`CURRENT_STATE.md` 里那 4 个模型覆盖 ConvNeXt / Swin / ResNet 三族
- ⚠️ 仍未解决：官方 valid 只有 859 study，用它做最终选型同样有过拟合风险

---

## 三、运行环境

### 3.1 本机（L0，写代码 + 轻量验证）

| 项 | 值 |
|---|---|
| OS | Windows |
| Python | **3.12.4** |
| torch | **2.10.0+cpu** |
| torchvision | **0.25.0+cpu** |
| GPU | **无**（`torch.cuda.is_available() == False`） |
| 真实模型权重 | **没有**。只有一个 2 epoch / 240 图的 smoke 测试权重 |
| 可用资产 | 缓存 `cache/v1_320`（33,984 图）、`splits/cv5.json`、`tmp/vp/*.npz`（8 个 fold-0 预测）、`weights/`（268MB 胸片权重） |

> ⚠️ 本机 `python` 命令 PATH 上有 WindowsApps 存根会返回 exit 9009，实际解释器在
> `C:\Users\86180\AppData\Local\Programs\Python\Python312\python.exe`

### 3.2 服务器（L2，正式训练）

| 项 | 实测 |
|---|---|
| 集群 | 208 张卡（120 × RTX 5090 32GB + 88 × A100-80GB） |
| 调度 | Slurm（`sbatch --array`） |
| 可用分区 | **只有 `Students`** |
| **实际可用算力** | 🔴 **每个用户同时只能占 1 张 GPU**（`qos_stu_default` 的 `MaxTRESPU` 是每用户总量） |
| 单作业时限 | 4 小时（`MaxWall`） |
| 单次提交上限 | `--array` 最多 10 个 |
| 登录节点 | Python 3.12.3 / git 2.43.0 |
| 预算 | 串行约 **9~14 run/天** |

> 🔴 **这条最容易被误判**：名义上有 208 张卡，实际只能串行用 1 张。
> 任何「一次发几十个并行」的规划都是错的。

### 3.3 评测环境（复赛时主办方的验证机）

| 项 | 规格 |
|---|---|
| GPU | **NVIDIA T4 16GB × 1** |
| CPU | 8 核 |
| 内存 | 32 GB |
| CUDA/cuDNN | 12.8 / 9 |
| Python | 3.12 |
| 框架 | **PyTorch 2.10.0 + torchvision 0.25.0** |

**这直接决定两件事：**

1. **`timm` 用不了** —— 只能用 torchvision 里的模型
2. **100ms 延迟约束极宽松** —— `PROJECT.md` 1.6 / 2.9 的原话是「T4 上极宽松，不构成瓶颈（估算 1.5–6 ms）」

### 3.4 提交与产物位置

| 物 | 位置 |
|---|---|
| 训练产物 | 服务器 `results/<batch_id>/<run_id>/`：`best.pth`、`metrics.json`、`val_pred.npz`、`train.log` |
| 回传约定 | **只传后三个，不传 `best.pth`**（每个 run 不到 200 KB；权重留在服务器） |
| 提交 CSV | 本地 `10.1x作业/提交_*/` |
| 提交前必做 | `python src/submission.py` 格式校验（行数 = study 数 × 10、表头、唯一性） |

---

## 四、官方规则与实现约束

### 4.1 已明确的规则

| 项 | 内容 | 来源 |
|---|---|---|
| 指标 | **Macro-AUC**；Macro-F1 仅当主指标打平时启用 | 排行榜页面 |
| 提交频率 | **每天 1 次**（成功出分后当天不可再交）；报错当天可再交，最多 2 次 | 排行榜页面 |
| 出分延迟 | **5–15 小时** | 排行榜页面 |
| 成绩计算 | **取该团队最高分**，不是最后一次 | 排行榜说明 |
| 提交格式 | `submission.csv`，UTF-8；列 `Subject_id, Study_id, Predict_class, Probability` | 官方群通知 |
| 行数 | **每个 study 必须输出全部 10 类 = 固定 10 行**，共 14,140 行 + 表头 | 官方群通知 |
| 允许的数据 | **仅主办方提供的训练数据集** | 官网 |
| 外部标注数据 | **不允许** | 官网 |
| 模型体积 | **压缩前 ≤ 500 MB** | 官网 |
| 单张延迟 | **≤ 100 ms**（含读图解码，不计 batch） | 官网 |
| 预训练权重 | **允许，不限制**，官方 FAQ 明确点名 RETFound / torchxrayvision | FAQ |
| 外部无标签胸片 | **允许用于自监督** | FAQ |
| test 用途 | **不得用于训练的任何环节** | FAQ |
| 复赛 | 需同时提交**预测 csv 与模型**供验证 | 官网 |
| 硬限制 | **「上一个作品若没评分成功，后续不可提交」** | 官网 |

### 4.2 🔴 规则不明确的事项

| # | 问题 | 我们的临时处理 | 风险 |
|---|---|---|---|
| 1 | `Gate` 列的确切语义（官方只说「在最后再加一列说明分类阈值」，没说填什么） | 阈值取 0.5 时不输出该列 | 低。AUC 不看阈值 |
| 2 | 100ms 的**计时环境细节**（CPU 还是 GPU、是否含读图解码） | 按 `PROJECT.md` 1.6 的 T4 判断，认为宽松 | ⚠️ **未向主办方确认**。队长决定不再追问，按宽松假设 |
| 3 | 500MB 的**计算方式**（是否含优化器状态、是否按文件大小还是参数量×4） | 按 fp32 参数量估算 | 低。当前 495MB，余量小 |
| 4 | 知识蒸馏是否合规 | ⚠️ **未确认**。判断：teacher 若用我们自己训练的模型，不涉及外部数据；若用外部预训练权重，FAQ 已允许 | 中。开工前应确认 |

> ⚠️ **不要把 4.2 里的任何一条当作正式规定写进代码注释或报告。**

---

## 五、协作边界

### 5.1 三层算力架构与所有权

| 层 | 归属 | 职责 |
|---|---|---|
| **L0** | 队长林子航 + 本项目主力 Agent（春晓） | 写代码、本机轻量验证、批次设计、结果分析、报告 |
| **L1** | 队长自租云 GPU | 快速迭代（当前实际未启用） |
| **L2** | 队友黄建豪（跨校）的 Slurm 集群 | **只跑最终化的批次作业**，不是探针 |

🔴 **铁律：不要拿 L2 做临时/短期验证。** 队长明确要求过：「不要拿黄建豪做短期作业」。
任何要占用卡的实验，必须打包成正式批次（配置 + `submit.sh` + `作业单.md`）。

### 5.2 新 Agent 的权限边界

**可以：**

- 独立做代码审查、架构评估、训练逻辑分析、实验设计复核、结果审计
- 在**独立分支**上修改局部实现、修确定性 bug、加测试、写优化原型、写对照配置、优化推理实现
- 输出技术报告（为什么改 / 改了什么 / 理论收益 / 验证结果 / 风险 / 是否建议合并）

**不可以：**

1. 不直接改 `main`
2. 不覆盖已有 checkpoint / 实验结果 / 配置 / 日志
3. 不修改正在执行的实验配置
4. **不擅自启动占用团队 GPU 的大规模训练**（L2 一天只有 9~14 个 run 的预算）
5. 不擅自提交官方比赛
6. 不与主线任务重复或冲突（当前主线：LDAM 验证 → TTA → 蒸馏）
7. 重大架构调整 / 路线变更 / 高风险修改，先提方案
8. 没有真实运行证据时，只能说「静态检查通过」或「理论可行」，**不能宣称已验证涨分**
9. 合并权在主力团队

### 5.3 禁止事项（数据合规）

🔴 **不要把训练数据、`train.csv`、任何图像、任何提交 CSV 上传到任何公共仓库或社交媒体。**

官网原文：「本次大赛提供的全部数据、信息等，未经允许，任何人不可以任何形式使用、传播、披露、授权他人使用。」

本项目的 git 仓库是**私有仓库**，且 `.gitignore` 已排除 `cache/`、`weights/`、`tmp/`。

### 5.4 交付纪律（历史事故后补写）

曾经出现过「口头说创建了文件，实际没调用工具」的事故。因此：

- 配置必须**真的写进文件**并 commit，不能只在对话里贴
- 每个批次必须自带 `submit.sh`（含前置检查）和 `作业单.md`
- 配置进入 git 后**冻结**，改动必须新开批次

---

## 六、希望新 Agent 优先接手的三件事

按投入产出比排序（详细理由见 `CODE_AUDIT_TARGETS.md`）：

1. **验证体系的可信度审计** —— 我们的大量结论建立在单 seed 单折、859 study 的小验证集上，到底哪些结论站得住、哪些是噪声，需要独立复核
2. **TTA 的可行性实测** —— 我们曾错误地认为 TTA 被延迟卡死而搁置，现判断可行但**没有实测过**；这是当前最便宜的潜在增益
3. **知识蒸馏的原型实现与收益评估** —— teacher 不受 500MB 限制，这是绕开体积上限的唯一路径，我们完全没有代码
