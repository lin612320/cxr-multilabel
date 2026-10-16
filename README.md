# NCCcu 2026 · 人工智能挑战赛 · 胸部 X 光片多标签分类

2026 第八届全国高校计算机能力挑战赛 · 人工智能挑战赛参赛仓库。

| 角色 | 姓名 | 负责 |
|---|---|---|
| 队长 / 技术负责人 | 林子航 | 技术方案、代码、实验迭代、最终提交 |
| 队员 / 算力负责人 | 黄建豪 | GPU 调度、运行环境、数据安全 |
| 指导老师 | 贺佩兰 | 方案评审、合规判断、官方通道 |

---

## 任务

胸部 X 光片**多标签分类**：一张胸片可同时存在多种异常征象。

- **10 个类别**（CheXpert 标签体系）：纵隔心影增大 / 气胸 / 肺部实变 / 肺炎 / 肺水肿 / 心影扩大 / 肺不张 / 肺部阴影 / 胸腔积液 / 无异常发现
- **主要指标**：Macro-averaged AUC（辅助 Macro-F1，仅用于同分排序）
- **提交限制**：每日最多 **2 次**
- **提交文件**：`submission.csv`（UTF-8），字段 `Study_id` / `Predict_class` / `Probability`

## 关键时间节点

| 阶段 | 时间 |
|---|---|
| 区域赛 / 省赛 | 2026-10-15 15:00 — **2026-11-13 23:59** |
| 晋级国赛公示 | 2026-11-18 |
| 国赛 / 决赛 | 2026-11-19 17:00 — 11-24 |

## 复赛运行环境（硬约束）

| 项 | 规格 |
|---|---|
| GPU | NVIDIA T4 16GB × 1 |
| Python / 框架 | Python 3.12 · **PyTorch 2.10.0 + torchvision 0.25.0** |
| CUDA / cuDNN | 12.8 / 9 |
| 模型文件大小 | **≤ 500 MB**（压缩前总大小） |
| 单图端到端延迟 | **≤ 100 ms** |

> ⚠️ 因为复赛要提交模型到官方容器验证，**本仓库不使用 timm 等额外模型库**，只依赖 `torchvision` 原生实现。

---

## ⚠️ 合规声明

**本仓库不包含任何比赛数据。** 所有影像、标注、元数据均在 `.gitignore` 中排除。

官网原文：

> 本次大赛提供的全部数据、信息等，未经允许，任何人不可以任何形式使用、传播、披露、授权他人使用。
> 须保证原创性，不侵犯任何第三方知识产权。禁止抄袭他人代码和方案。一经发现违规行为，主办方将直接取消其参赛资格。

因此：

- ❌ 禁止提交任何 `.jpg` / `.png` / `test.csv` / `train.csv` / 模型权重
- ❌ 禁止把本仓库转为 Public
- ❌ 禁止在公开平台分享数据统计结果中的原始样本
- ✅ 允许提交**派生的统计结论**（如尺寸分布、格式普查），不包含样本本身

---

## 目录结构

```
.
├── README.md               本文件
├── PROJECT.md              ★ 春晓工作协议（比赛约束 / 实测事实 / 分工 / 循环范式 / 行为规则）
├── requirements.txt        依赖
├── .gitignore              含数据与权重的排除规则
├── .gitattributes
│
├── docs/                   文档
│   ├── 样本格式说明.md      实测：容器 / 目录 / JPEG 头 / 几何 / 像素 / 黑边 / 元数据
│   ├── 黄建豪Agent团队搭建提示词.md  L2 执行侧三个角色的提示词与验收清单
│   ├── RUNBOOK.md          给执行侧 agent 的操作手册与禁令清单（待写）
│   └── 分工说明.md          三方分工说明（待写）
│
├── reports/                自动生成的测量报告（不含原始数据）
│   ├── sample_measurements.json    25 张样本的逐张实测数据
│   └── jpeg_header_census.json     全量 2218 张测试图的 JPEG 文件头普查
│
├── src/                    训练与推理代码（待实现）
├── configs/                实验配置（每个 run 一个 yaml，进 git 后冻结）
├── experiments/            上行给 L2 的实验包（batch_YYYYMMDD_x/）
├── ops/                    ★ L2 执行侧运维包（门卫 / 执行员 / 审计员 / 汇总员 + 自检）
└── scripts/                数据与归档处理工具
    ├── cxr_zip.py              从「下载未完成」的 zip 直读条目（无需中央目录）
    ├── jpeg_header_census.py   批量读 JPEG 文件头，不解码
    ├── inspect_samples.py      分层抽样 + 逐张格式测量
    ├── probe_zip.ps1           全量解析 local file header，导出索引
    └── zip_extract.ps1         按名称/正则从不完整 zip 抽取文件
```

---

## 数据获取说明

比赛数据从官方渠道下载。归档在下载未完成时**没有中央目录**，`zipfile.ZipFile` 无法打开。
本仓库的 `scripts/cxr_zip.py` 通过顺序解析 zip local file header 解决这个问题，可在下载过程中提前读取。

```bash
# 导出归档索引
python scripts/cxr_zip.py "D:\cxr_first-xxxx.zip.qkdownloading"

# 分层抽样并测量样本格式
python scripts/inspect_samples.py

# 全量普查 JPEG 文件头（不解码，快）
python scripts/jpeg_header_census.py
```

---

## 环境准备

```bash
# 本地开发（无 GPU，用于逻辑验证）
pip install -r requirements.txt

# 有 GPU 时安装对应 CUDA 版本的 torch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

> 本地无 NVIDIA GPU 时安装 CPU 版 torch 即可。**任何发往 GPU 侧的代码，必须先在本地端到端跑通一次。**

---

## 工作循环

| 层 | 位置 | 谁操作 | 跑什么 |
|---|---|---|---|
| **L0** | 本地笔记本（无 GPU） | 林子航 | 写代码、逻辑验证、提交文件生成 |
| **L1** | 免费 / 自购云 GPU | 林子航 | 快速试错，10 分钟一轮 |
| **L2** | 黄建豪的 GPU | 黄建豪 + agent | 定稿的批量任务，一次 6–8 个 run |

详细分工、决策机制、禁令清单见 **[PROJECT.md](PROJECT.md)**。

---

## 赛事信息

- 官网：http://www.ncccu.org.cn/index/Paper/case1.html
- 赛事咨询 QQ 群：419749778
