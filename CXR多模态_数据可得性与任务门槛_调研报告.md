# 胸部 X 光（CXR）多模态研究：数据可得性与下游任务门槛

> 调研对象：中国大陆高校学生团队，已有 10 类 CheXpert 标签体系分类器；比赛数据集受 NDA 约束不可用于论文，需另找公开数据做视觉-语言对齐研究。
> 证据纪律：所有审批/准入结论均附来源链接；凡未能从原始文档确认的，标注「未确认，需实证」。

---

## 0. 结论先行（TL;DR）

1. **最关键的坏消息**：MIMIC-CXR / MIMIC-CXR-JPG 目前对**中国大陆 IP 是地区封锁**状态，不是"申请难"，而是**申请通过也拿不到文件**。本次调研直接实测到 PhysioNet 页面返回 `Data is not available in your region due to legal or policy restrictions.`（见 §1.2）。
2. **最优替代**：**CheXpert Plus**（斯坦福 AIMI）——22.3 万图 / 18.8 万份分段报告 / 3 千万级 token，是目前唯一能在规模上对标 MIMIC-CXR 的公开图文对，且走 Redivis 分发、非商业研究免费。
3. **必须调整任务选型**：报告生成、短语接地这两类"必用 MIMIC"的 benchmark 要降权；零样本分类、图文检索、医学 VQA 可以用非 MIMIC 数据撑起来。
4. **NDA 数据红线**：比赛数据不能出现在论文的任何位置——包括"数据集统计表""示例图""致谢中的数据来源"，哪怕一行。这是撤稿级风险，不是格式问题。

---

## 1. MIMIC-CXR / MIMIC-CXR-JPG

### 1.1 标准访问流程（三步，官方口径）

| 步骤 | 内容 | 官方时限 |
|---|---|---|
| ① PhysioNet 账号 | physionet.org 注册，**必须填机构邮箱**，学生/博后**必须填导师作为 reference**（不能填自己或同学） | — |
| ② Credentialing + CITI 培训 | CITI 课程选 **"Data or Specimens Only Research"**，affiliation 选 **"Massachusetts Institute of Technology Affiliates"**（这样免费，并让 PhysioNet 能直接核验记录）。**上传 Completion Report，不是 certificate** | 官方称 1–2 周，**不提供加急**，按提交顺序审 |
| ③ 签 DUA | 每个数据集**单独签**（MIMIC-CXR、MIMIC-CXR-JPG、MIMIC-IV…各签一次） | 云端访问签完即通 |

来源：[MIMIC 官方访问指南](https://mimic.mit.edu/docs/faq/how-to-get-access.html)、[PhysioNet CITI 课程指引](https://physionet.org/about/citi-course/)、[PhysioNet FAQ](https://physionet.org/about/faqs/)。

⚠️ 常见被拒原因（官方原文）：CITI 课程选错、只交证书不交 Completion Report、没有有效机构邮箱、reference 填了自己或同学。

### 1.2 中国大陆研究者能否申请？—— 实测结论：能注册，但拿不到数据

这是本次调研最需要讲清楚的一点，分三层证据：

**（a）直接观测（本次实测）**
抓取 `physionet.org/content/mimic-cxr/2.0.0/` 与 `physionet.org/content/mimic-cxr-jpg/2.1.0/` 时，两页面的 Files 区块均显示：

> **Data Not Available** — Data is not available in your region due to legal or policy restrictions.

**（b）机制证据（官方代码库）**
PhysioNet 构建仓库的 [`GEOGRAPHIC_RESTRICTIONS.md`](https://github.com/MIT-LCP/physionet-build/blob/dev/GEOGRAPHIC_RESTRICTIONS.md) 明确记载：地区封锁由项目级 `georestricted` 开关 + `BLOCKED_REGIONS` 环境变量控制，示例配置为 `BLOCKED_REGIONS=localhost,RU,CN,IR,NK`，"Common Region Codes" 一栏直接列出 `CN - China`。文件同时说明封锁生效时用户看到的就是上面那句提示语——与实测完全对应。

**（c）时间线与现状（行业报道）**
[行业媒体记录](https://www.statray.cn/pages/read/detail?id=100719)：2025 年 7 月 9–10 日起，国内常规 IP 无法下载 MIMIC 数据，登录后即见地区限制提示；同期 SEER 也一度被禁（后解封）。多篇中文报道与小红书实测帖（[1](https://www.xiaohongshu.com/discovery/item/686e2cbb000000000b02d63a)、[2](https://www.xiaohongshu.com/discovery/item/689d5c5e000000001d022659)）结论一致。

**（d）关键对照证据**
同一时段抓取 `physionet.org/content/vindr-cxr/1.0.0/` 时，页面显示的是**正常**的 restricted-access 提示（要求 credentialing + CITI + 签 DUA），**没有**地区封锁提示。这证明：封锁是**逐项目开关**，不是"整个 PhysioNet 对中国关闭"。

**（e）对团队的直接含义**

- ✅ 注册账号、做 CITI、提交 credentialing 大概率能通过（这是身份核验，不查 IP）。
- ❌ 通过后**下载环节会被 IP 地区拦截**。账号权限 ≠ 能取到文件。
- ⚠️ 用代理/境外节点绕过，属于规避平台明示的 "legal or policy restrictions"。DUA 正文没逐字禁止，但一旦在论文里留下可追溯的访问方式描述，或审稿人/编辑追问数据可得性，很难自证清白。**不建议把这套流程写进论文方法学**，更不建议作为主路径。
- 📌 **未确认，需实证**：封锁是否会解除、是否有机构级白名单/合作通道、通过海外合作者代取数据是否合规——这三条本次均未找到官方说明，需团队自行向 `credentialing@physionet.org` 发信确认，别信二手经验。

### 1.3 数据规模

| 项目 | 图像 | 报告/研究 | 患者 | 备注 |
|---|---|---|---|---|
| MIMIC-CXR v2.0.0 | 377,110（DICOM） | 227,835 studies | ~65,379 | 2011–2016，BIDMC，HIPAA Safe Harbor 去标识 |
| MIMIC-CXR-JPG v2.1.0 | 377,110（JPG） | 227,827 有标签 studies | 同上 | 附带 CheXpert + NegBio 两套结构化标签、官方 train/val/test split、以及 2.1.0 新增的**人工标注 test set**（单放射科医生，14 类） |

来源：[MIMIC-CXR v2.0.0](https://physionet.org/content/mimic-cxr/2.0.0/)、[MIMIC-CXR-JPG v2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/)。

### 1.4 能否用于发表、附加限制

**可以发表**，但 DUA（[PhysioNet Credentialed Health Data Use Agreement 1.5.0](https://physionet.org/content/mimic-cxr/view-dua/2.0.0/)）有 10 条，对论文影响最大的是三条：

- **第 3 条（再分发禁令）**：*"I will not share access to PhysioNet restricted data with anyone else."* 官方 FAQ 进一步写明：*"each user must obtain individual access rights. Sharing data within teams or classes is not permitted."* → **团队里每个人各自申请，不能一人拿到后共享给全组**，更不能上传到网盘/组内服务器给未授权者。
- **第 9 条（代码开源义务）**：*"If I openly disseminate my results, I will also contribute the code used to produce those results to a repository that is open to the research community."* → **发论文 = 必须开源生成结果的代码**。这一点要现在就写进项目计划，别等投稿前才发现。
- **论文配图禁令**（官方 FAQ）：*"individual MIMIC images or clinical notes cannot be published in papers without explicit patient consent."* → **不能把 MIMIC 真实图像或报告原文放进论文插图/附录**，建议用合成图或示意重绘。

另外，PhysioNet 对 LLM 有单独政策：要求 zero data retention，**本地模型可用，API 服务受限**（[LLM responsible use](https://physionet.org/news/post/llm-responsible-use/)）。如果团队打算把 CXR 报告喂给在线大模型 API，这条要先读。

---

## 2. 其他 CXR 图文数据集横向对比

| 数据集 | 规模 | 有报告文本？ | 许可 / 审批 | 大陆可得性 | 判断 |
|---|---|---|---|---|---|
| **MIMIC-CXR / -JPG** | 377,110 图 / 227k 报告 | ✅ 自由文本 + 结构化标签 | PhysioNet DUA + CITI + credentialing | ❌ 地区封锁（实测） | 生态最全但拿不到 |
| **CheXpert Plus** | 223,462 图 / 187,711 报告 / 64,725 患者 | ✅ 36.5M token，报告切成 11 个 section；含 RadGraph 标注 | Stanford AIMI，**非商业研究免费**；商业授权 $70k/年 | 需实测（走 Redivis） | ⭐ **首选替代** |
| CheXpert 1.0 | 224,316 图 / 65,240 患者 | ❌ 无文本 | Stanford AIMI 免费注册 | 低门槛 | 只适合做图像分类 |
| **IU X-Ray (OpenI)** | 7,470 图 / 3,955 报告 / 3,955 患者 | ✅ Findings + Impression 等 4 段 | 开放（OpenI / Kaggle 镜像） | ✅ 直接下 | 小但零门槛，报告生成入门标配 |
| NIH ChestX-ray14 | 112,120 图 / 30,805 患者 | ❌ 仅 14 类弱标签 | NIH 公开 | ✅ | **不适合 V-L 对齐** |
| PadChest | 160,861 图（109,931 studies） | ✅ 但为**西班牙语** | BIMCV 研究用途协议 | 需申请 | 语言障碍，慎选 |
| **PadChest-GR** | 4,555 studies；7,037 正句 + 3,422 负句；每正句最多 2 组独立 bbox | ✅ 英/西双语，**接地报告** | BIMCV 按申请 | 需申请 | 🎯 短语接地首选替代 |
| VinDr-CXR | 18,000 图（15k train / 3k test），28 类标签，22 类带 bbox | ❌ 仅 bbox + 标签，无报告 | PhysioNet：credentialing + CITI + DUA | ✅ 未见地区封锁（实测） | 有定位无文本，可做检测/定位 |
| MIMIC-NLE | >38,000 条自然语言解释 | ✅ 解释性文本 | 派生自 MIMIC-CXR，**继承同一套 DUA** | ❌ 随 MIMIC 一起被锁 | MICCAI 2022，做可解释生成用 |

**无需复杂审批即可下载的（白名单）**：IU X-Ray、CheXpert 1.0（图像部分）、NIH ChestX-ray14。这三个是团队**今天就能开始跑 baseline** 的数据。

**CheXpert Plus 的三个硬优势**（对"视觉-语言对齐"这个选题尤其关键）：
1. 报告**已切好 section**（Impression 13.35M token、Findings 4.85M token），做句级/段级对齐不用自己解析模板；
2. 自带 **RadGraph 标注**（Impression 400 万实体 / 277 万关系），意味着 **RadGraph-F1 这个指标你算得出来**，不用额外跑标注模型；
3. 图像是 **DICOM + PNG 双格式**，且与 CheXpert 1.0 像素完全一致——**已有的 10 类分类器可以直接复用做初始化/对照实验**，这是这个团队最大的杠杆。

来源：[CheXpert Plus 官方页](https://aimi.stanford.edu/datasets/chexpert-plus)、[CheXpert Plus 论文](https://ar5iv.labs.arxiv.org/html/2405.19538)、[AIMI 商业使用条款](https://aimi.stanford.edu/datasets-commercial-use)、[IU X-Ray 数据集卡](https://raw.githubusercontent.com/openmedlab/Awesome-Medical-Dataset/refs/heads/main/resources/IU-Xray.md)、[PadChest-GR 论文](https://arxiv.org/abs/2411.05085)、[VinDr-CXR](https://physionet.org/content/vindr-cxr/1.0.0/)、[MIMIC-NLE 论文](https://arxiv.org/abs/2207.04343)。

---

## 3. 下游任务 benchmark 与门槛

| 任务 | 主数据集 | 主指标 | 当前大致水平 | MIMIC 依赖 |
|---|---|---|---|---|
| 零样本/少样本分类 | **CheXpert 5×200**、RSNA、SIIM-ACR | AUROC（14 类中 5 类"competition tasks"或 13 类均值） | 强零样本 CXR-CLIP 类方法在 5×200 上 AUROC 约 0.8 量级 | ❌ 不需要 |
| 报告生成 | IU X-Ray、MIMIC-CXR | BLEU-4 / METEOR / ROUGE-L / CIDEr + **RadGraph-F1 / RadCliQ** | IU 上 BLEU-4 约 0.1 量级；MIMIC 上 CIDEr 约 0.3–0.4、RadGraph-F1 约 0.2–0.4 | ✅ 强依赖 |
| 图像-文本检索 | MIMIC-CXR、CheXpert Plus | P@K / Recall@K / nDCG | 常用 P@1 / P@5 报告，绝对值依赖划分 | ⚠️ 可用 CheXpert Plus 替代 |
| 医学 VQA | VQA-RAD、SLAKE、PathVQA、OmniMedVQA | 闭式/开放题准确率 | OmniMedVQA 上通用 LVLM 与专用模型互有胜负，整体准确率不高 | ❌ 不需要 |
| 短语接地 | MS-CXR、PadChest-GR、Chest ImaGenome | mIoU、Acc@0.5 | BioViL-T 一类方法 mIoU 约 0.2–0.3 | ✅ MS-CXR / ImaGenome 均在 PhysioNet |

### ⚠️ 关于 "CheXpert 5×200" 的口径澄清（必须写对，否则审稿人一眼看出没读原文）

原始 [CheXpert 论文](https://ar5iv.labs.arxiv.org/html/1901.07031) 实际有两套人工评测集：

- **验证集**：200 studies / 200 patients，**3 位**放射科医生独立标注，多数票为 ground truth；
- **测试集**：500 studies / 500 patients，**8 位**放射科医生标注，其中 **5 位的多数票作为 ground truth**，剩下 3 位用于和模型做人机对比。

社区说的 "5×200" 是**把"5 位读者"和"200 studies"拼在一起的简写**，不同论文口径并不统一（有的指 500-study test set，有的指 200-study 子集）。**团队写论文时必须明确写清"我们用的是哪一份、GT 由几位读者多数票确定"**，并注明依据的是 CheXpert 原文而非二手引用。

### 指标的现实门槛

- **报告生成**：纯 BLEU/METEOR 已经卷不动了（且与临床正确性相关性差），现在主流要求同时报 **RadGraph-F1** 或 **RadCliQ**。CheXpert Plus 自带 RadGraph 标注，所以这条门槛对你们**可跨**。
- **检索**：CXR 域内没有公认的单一标准 benchmark，多数论文自建划分。这**反而是机会**——你们可以定义划分并开源，但要说明划分理由。
- **VQA**：VQA-RAD / SLAKE 都很小（千级问答），容易过拟合且 SOTA 已接近饱和；OmniMedVQA 覆盖 **73 个医学数据集、12 种模态、20+ 解剖区域**，是当前更能体现泛化性的评测（[CVPR 2024](https://arxiv.org/abs/2402.09181)）。**OmniMedVQA 对 CXR 覆盖有限**，做 CXR 专用结论时要把 CXR 子集单独拆出来报。

> 上表"SOTA 水平"是量级参考，**具体数字未逐一核对原文，需实证**：投稿前必须按你最终选定的指标、划分和评测脚本，把每个 baseline 的数字在原文表格中逐条核对，不要引用二手综述。

---

## 4. 合规与伦理红线

### 4.1 用公开数据发论文，需不需要 IRB？

**一般不需要新的 IRB**，因为原始采集方已完成伦理审查并获豁免知情同意，论文里引用即可：

- MIMIC-CXR-JPG 的 Ethics 段：*"reviewed by the Institutional Review Board at the Beth Israel Deaconess Medical Center, who granted a waiver of informed consent and approved the data sharing initiative."*
- VinDr-CXR：*"approved by the Institutional Review Board (IRB) of the HMUH and H108... waived because this retrospective study did not impact clinical care."*

**但必须做两件事**：
1. **Methods 里写清**：数据名称 + 版本号 + DOI + 许可/DUA 名称与签署日期 + credentialing 状态。
2. **若涉及本校师生参与标注**（例如你们自己标了一个小测试集），那部分**需要本校伦理审查或至少书面豁免**。这条常被忽略。

### 4.2 MIMIC 再分发禁令，具体说了什么

原文（DUA 第 3 条）：
> *"I will not share access to PhysioNet restricted data with anyone else."*

配套 FAQ：
> *"For credentialed access data such as MIMIC and eICU, each user must obtain individual access rights. Sharing data within teams or classes is not permitted."*

因此三条衍生禁令：
- ❌ 不能把 MIMIC 数据拷给队友/学弟/合作者（**每人各自申请**）；
- ❌ 不能上传到组内共享盘、GitHub、HuggingFace（哪怕私有仓库）；
- ❌ 不能把真实图像/报告原文放进论文、附录、补充材料。

### 4.3 比赛 NDA 数据的红线（针对本团队的具体风险）

比赛数据在论文里出现的**任何形式**都构成违约，包括：
- 数据集统计表里的样本数/类别分布；
- 方法示意图里的样例 X 光片；
- "数据来源"致谢里提到赛事名称；
- 附录里的 prompt 示例截图。

**处置**：所有实验重跑在公开数据上；比赛数据只用于**内部验证思路**，不进入任何可投稿材料。若已有模型权重是在比赛数据上训的，论文里必须声明预训练数据来源，或改用公开数据重训——**这一点建议在动手前就和导师对齐**。

---

## 5. 给这个团队的建议路径

**Path A（推荐）：以 CheXpert Plus 为主干**
1. 本周：注册 PhysioNet 并提交 CITI + credentialing（**即使 MIMIC 拿不到，credentialing 状态对 VinDr-CXR、MS-CXR、Chest ImaGenome 等其它 PhysioNet 项目通用**，是低成本的前置投资）。
2. 同时：申请 CheXpert Plus（Redivis），实测大陆网络是否可下——**这是第一个必须验证的关口**。
3. 用现成的 10 类分类器做视觉编码器初始化，在 CheXpert Plus 上做图-文对比学习，下游挂：零样本分类（CheXpert 500-study test set）+ 检索。
4. 这套组合**完全不需要 MIMIC**，且指标可对齐主流论文。

**Path B（补充接地能力）：IU X-Ray + PadChest-GR**
IU X-Ray 零门槛先跑通报告生成 pipeline；PadChest-GR 提供双语接地报告（4,555 studies、1 万余句、双读者 bbox），做 phrase grounding 比 MS-CXR 更现实（MS-CXR 在 PhysioNet 上，同样受地区限制）。

**Path C（若坚持 MIMIC）：先实证再投入**
书面联系 `credentialing@physionet.org` 确认地区限制的适用范围与是否有机构通道；或寻找境外合作者（但注意 DUA 的"个人访问权"原则，合作不能变成共享）。**在拿到明确答复前，不要把 MIMIC 写进研究计划的必需依赖。**

---

## 6. 未确认项清单（需实证）

| # | 待确认问题 | 建议验证方式 |
|---|---|---|
| 1 | CheXpert Plus 的 Redivis 分发是否对中国大陆 IP 有额外限制 | 用校园网 + 家庭宽带各试一次，记录报错原文 |
| 2 | PadChest / PadChest-GR 的 BIMCV 申请表对中国机构是否有额外要求 | `bimcv.cipf.es` 本次抓取 DNS 失败，需重试或邮件询问 |
| 3 | MIMIC 地区封锁是否会解除 / 是否有机构级白名单 | 邮件 `credentialing@physionet.org`，保留回复原文 |
| 4 | 各 benchmark 的精确 SOTA 数字与评测脚本版本 | 逐条核对原文表格，不用综述二手数字 |
| 5 | 已有 10 类分类器的权重是否涉比赛数据 | 与导师确认后再决定是否重训 |

---

## 引用汇总

**MIMIC / PhysioNet 准入**
- [How do I access MIMIC?（MIT-LCP 官方）](https://mimic.mit.edu/docs/faq/how-to-get-access.html)
- [PhysioNet CITI Course Instructions](https://physionet.org/about/citi-course/)
- [PhysioNet FAQs（credentialing / 团队共享 / LLM / 论文配图）](https://physionet.org/about/faqs/)
- [PhysioNet Credentialed Health Data Use Agreement 1.5.0](https://physionet.org/content/mimic-cxr/view-dua/2.0.0/)
- [GEOGRAPHIC_RESTRICTIONS.md（地区封锁机制与 CN 代码）](https://github.com/MIT-LCP/physionet-build/blob/dev/GEOGRAPHIC_RESTRICTIONS.md)
- [MIMIC-CXR v2.0.0](https://physionet.org/content/mimic-cxr/2.0.0/) ｜ [MIMIC-CXR-JPG v2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/)
- [国内访问受限的行业记录（2025-07）](https://www.statray.cn/pages/read/detail?id=100719)

**数据集**
- [CheXpert Plus（官方）](https://aimi.stanford.edu/datasets/chexpert-plus) ｜ [论文](https://ar5iv.labs.arxiv.org/html/2405.19538)
- [AIMI 商业使用与许可说明](https://aimi.stanford.edu/datasets-commercial-use)
- [CheXpert 原始论文（含 200/500 studies 评测集定义）](https://ar5iv.labs.arxiv.org/html/1901.07031)
- [IU X-Ray 数据集卡](https://raw.githubusercontent.com/openmedlab/Awesome-Medical-Dataset/refs/heads/main/resources/IU-Xray.md)
- [PadChest-GR 论文（arXiv:2411.05085）](https://arxiv.org/abs/2411.05085)
- [VinDr-CXR（PhysioNet）](https://physionet.org/content/vindr-cxr/1.0.0/)
- [Chest ImaGenome（PhysioNet）](https://physionet.org/content/chest-imagenome/1.0.0/)
- [MIMIC-NLE 论文（arXiv:2207.04343）](https://arxiv.org/abs/2207.04343)

**评测**
- [OmniMedVQA（CVPR 2024，arXiv:2402.09181）](https://arxiv.org/abs/2402.09181)
