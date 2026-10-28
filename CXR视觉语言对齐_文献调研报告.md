# 胸部X光片视觉-语言对齐（Vision-Language Alignment）：技术范式与代表工作调研

**检索日期**：本次检索会话内
**口径说明**：下文所有「零样本」数字，凡标注来自 [MedKLIP (ICCV 2023, Table 1)](https://arxiv.org/abs/2301.02228) 的，均为该论文在同一套 MIMIC-CXR 预训练设置、同一批测试集上对基线方法的**统一复现结果**，不是各原论文自报的最优数字。凡我未能在一手页面核实到的数字，一律写明「未找到」或「未核实」。

---

## 一、CLIP 式对比学习对齐

| 工作 | 年份/发表处 | 核心方法 | 预训练数据量 | 公开零样本指标 |
|---|---|---|---|---|
| **CheXzero** | 2022, Nature Biomedical Engineering | 在 MIMIC-CXR 图文对上微调现成 CLIP（双塔+InfoNCE），推理时用类别 prompt 做图文相似度 | MIMIC-CXR 图文对（论文以「无需人工标注」为卖点） | RSNA Pneumonia AUC **0.8579**；SIIM-ACR Pneumothorax **0.6879**；ChestX-ray14 14 类宏平均 **0.7296**（均转引自 MedKLIP Table 1） |
| **BioViL** | 2022, ECCV | 自研 CXR-BERT（领域词表+MLM+Findings/Impression 段匹配），ResNet-50 图像塔，全局对比 + MLM 联合 | MIMIC-CXR v2 前位片，**146.7k 训练对 / 22.2k 验证** | RSNA AUC **0.8280**；SIIM **0.7079**；CXR14 **0.6912**（MedKLIP Table 1） |
| **BioViL-T** | 2023, CVPR | CNN-Transformer 混合多图编码器，显式利用「当前片+历史片」时序结构，支持缺图与位姿不对齐 | MIMIC-CXR，**174.1k 对**（118.8k 多图 + 55.3k 单图） | 论文自报在进展分类、短语接地、报告生成三项 SOTA；零样本 AUC 具体数字本次未从正文表格核到 |
| **MGCA** | 2022, NeurIPS | 三级粒度对齐：实例级 InfoNCE + 双向 cross-attention 的 token 级对齐 + 疾病（原型，K=500，Sinkhorn）级簇分配一致 | MIMIC-CXR 2.0.0 (JPG)，约 **217k** 图文对；ViT-B/16 或 ResNet-50；2×RTX3090 训 50 epoch | 覆盖 7 个下游集；论文强调**仅用 1% 训练数据**仍稳定优于同期 VLP；CheXpert 5 类具体 AUC 因正文表格抓取截断未核实 |
| **MedFILIP** | 2025, IEEE TMI | GPT-3.5 抽取「严重度+部位+类别」细粒度三元组；图像特定知识注入器（IKI）把类别展开为视觉属性描述；语义相似度矩阵（SSM）替代 multi-hot 标签 | 基于 MIMIC-CXR 重建，**141,171** 张图 | 零样本 ACC：ChestX-ray14 **85.67**、RSNA **81.23**、MIMIC-multi **71.06**（对照 MedKLIP 86.19 / 80.02 / 64.37） |

- **拥挤程度**：**最拥挤的一条路**。CLIP 双塔+InfoNCE 已是基线常识，2022—2023 年的「我换个文本编码器/加个局部损失」式增量已被占满；MedKLIP 的对照表本身就说明：纯对比学习各家在 CXR14 宏 AUC 上挤在 0.69—0.73 的窄带里，靠对齐结构本身很难再拉开差距。
- **数据规模要求**：**必须 MIMIC-CXR 级别**。BioViL 14.7 万对、MGCA 21.7 万对、MedFILIP 14.1 万张，没有一个是小数据集能复现的。小数据集只出现在**下游微调/线性探针**环节（MGCA 的 1% 数据实验即此意）。
- **典型创新点位置**：已从「对齐目标」转向「**文本侧怎么建模**」（BioViL 的领域词表与段匹配）与「**监督信号怎么结构化**」（MGCA 的疾病级原型、MedFILIP 的三元组+SSM）。
- **2024 年后趋势**：单纯的 CXR 对比学习 AUC 竞赛基本收敛，新工作要么走向**接地/定位**（第四节），要么走向**大模型评测与生成式范式**（第三、四节）。

---

## 二、知识增强 / 结构化对齐

| 工作 | 年份/发表处 | 核心方法 | 知识注入形式 |
|---|---|---|---|
| **MedKLIP** | 2023, ICCV | 三元组抽取（RadGraph NER）→ 实体经医学知识库（Wikipedia/UMLS）翻译成描述句 → Transformer 融合模块以实体为 query、图像 patch 为 key/value，在 **patch 级**做实体-视觉对齐 | 疾病/部位/存在性三元组 + 知识库实体描述 |
| **KAD** | 2023, Nature Communications | 两阶段：先用 UMLS 知识图谱（概念-关系-概念三元组 + 概念-定义对）对比学习训练知识编码器；再以三种方式抽取报告实体（规则 / RadGraph / ChatGPT）指导视觉表征；下游用 Disease Query Network，把疾病名当 query | UMLS 知识图谱 |
| **MedFILIP** | 2025, IEEE TMI | 见上 | LLM 抽取 + 视觉属性解释 |
| **MAVL** | 2024, CVPR | 多侧面（multi-aspect）视觉-语言预训练，把疾病描述分解为多个侧面做对齐 | 疾病描述分解（代码库：[hieuvmphan/CVPR2024_MAVL](https://github.com/hieuvmphan/CVPR2024_MAVL)）；具体指标本次未核到 |

**知识注入到底带来多少提升**（同一口径，MedKLIP Table 1，零样本）：

| 数据集 | CheXzero | MedKLIP | 差值 |
|---|---|---|---|
| RSNA Pneumonia AUC | 0.8579 | **0.8694** | +1.15 pt |
| SIIM-ACR Pneumothorax AUC | 0.6879 | **0.8924** | **+20.45 pt** |
| ChestX-ray14 宏 AUC | 0.7296 | **0.7676** | +3.80 pt |

**关键事实**：知识注入的收益**极不均匀**——在训练分布内的常见病（RSNA 肺炎）只值 1 个点，在**分布外/罕见病**（气胸跨数据集）值 20 个点。KAD 的可比结论是：零样本表现在 PadChest **193 个**病种上显著优于同期 VLP，在 CheXpert 上与全监督模型相当，且在 **5 个病种中的 3 个**上以统计显著优势超过三位放射科医生的平均值。

- **拥挤程度**：**中等偏挤**。三元组抽取 + 知识库查询这条主干已被 MedKLIP/KAD 占死；但「**知识的形式**」仍有空间（MAVL 的描述分解、MedFILIP 的 LLM 抽取都是 2024—2025 的新变异）。
- **数据规模要求**：预训练仍需 MIMIC-CXR；但 KAD 的 UMLS 知识编码器阶段**不依赖图文对**，只依赖公开知识库，这是它对小团队最友好的部分。
- **2024 后趋势**：抽取工具从 RadGraph 换成 **LLM**（KAD 已把 ChatGPT 作为三种抽取方式之一并列比较，MedFILIP 直接以 GPT-3.5 为抽取器），「用 LLM 把报告编译成结构化监督」取代了人工规则。

---

## 三、生成式 / 报告驱动

- **BioViL**：把 **MLM 作为联合训练的辅助损失**（`L_joint = λ·L_GA + L_MLM`），并在联合训练中维持文本编码器质量；论文明确指出这能稳定语言理解、防止联合训练把文本塔带崩。
- **BioViL-T**：把**报告生成**做成下游任务，并提出「**以历史报告为 prompt**」的条件生成 —— `p(w_curr | w_prior, v)`，用 `[SEP]` 拼接。论文自报在报告生成上 SOTA；同时指出**前缀历史报告**能显著提升生成质量。其配套基准 MS-CXR-T：1326 个多图-标签对（5 个病种 × 进展三态 Improving/Stable/Worsening）+ 361 个句对（同义/矛盾）。
- **CheXbert 式报告弱监督**：BioViL 与 KAD 均引用了「规则/分类器从报告抽标签再预训练」这条老路，并明确指出其缺点——**规则需大量人工与专家知识，抽出的标签带噪声，模型可能次优**（MGCA 论文的 Related Work 有同样的表述）。
- **冻结扩散模型做下游**：[Zero-Shot Medical Phrase Grounding with Off-the-shelf Diffusion Models (2024, IEEE JBHI)](https://ar5iv.labs.arxiv.org/html/2404.12920) 用 MIMIC-CXR（368,960 张）预训练的 Latent Diffusion Model，**完全不训练**，只抽取 U-Net 中间层 cross-attention map 做病灶定位。

**报告监督 vs 纯标签监督的差异**：本次检索**未找到**「同一模型、同一数据、只换监督信号」的干净消融数字。可间接对应的证据是 MedKLIP/MedFILIP 的路线对比论述：整篇报告做图文匹配会**被报告中并发的多种疾病稀释**（MedFILIP Fig.1 的动机图即为此），因此两家都选择把报告压缩成实体/三元组再做对齐，而非直接用原始报告。

- **拥挤程度**：**报告生成方向很挤**（BioViL-T 之后已有大量后续）；但「**生成式模型当老师/当特征源**」这条（如用扩散模型的 cross-attention 当免费定位器）在 2024 年才刚打开。
- **数据规模要求**：报告生成必须有 MIMIC-CXR；但「冻结生成模型抽取特征」路线**不需要任何图文对标注**，只要有预训练 checkpoint。

---

## 四、短语接地 / 病灶定位（phrase grounding）

| 工作 | 接地机制 | 基准与指标 |
|---|---|---|
| **BioViL** | 全局对比训练，但投影后的 **16×16 局部图像嵌入**直接与文本 prompt 做余弦相似度出热图（无需局部监督） | 发布 **MS-CXR**：1153 个图像-句子-框对，8 个心肺病种，双放射科医生核验 |
| **BioViL-T** | 静态/时序特征分解（`V = P_curr ⊕ P_diff`），时序分支只管位姿变化与跨时 patch 比较，**不做图像配准** | 被后续论文（含 2404.12920）认定为 phrase grounding 的 **SOTA** |
| **MGCA** | 双向 cross-attention 学视觉 token 与文本 token 的软匹配，再做 token 级 InfoNCE（per-token，而非 GLoRIA 的实例级聚合） | 下游含检测/分割，1% 数据设定 |
| **MedKLIP** | 融合模块各层 cross-attention map 求平均即得热图，**训练时对该图不加任何损失**（零样本接地） | ChestX-Det10 上用 Pointing Game 评测 |
| **免训练 LDM (2024, JBHI)** | 冻结 LDM + DDIM inversion，只取中间层/中间时间步的 cross-attention | MS-CXR（1158 对）；论文自报在 **8 个病种平均的 mIoU 与 AUC-ROC 两项上达到 SOTA**，优于 BioViL、BioViL-T、MedRPG、OmniFM-DR |

- **拥挤程度**：**中等，且门槛正在下降**。有监督接地（MedRPG、OmniFM-DR）与自监督对比接地（BioViL 系）两条线都已成熟；但 2024 年出现「**冻结基础模型、零训练接地**」并直接打到 SOTA，说明这个出口的护城河不在训练技巧，而在**基准与评测协议**。
- **数据规模要求**：MS-CXR 只有 1153—1158 对，**是所有五条路里数据门槛最低的**（且它是评测集，可用 MIMIC 预训练模型直接跑）。
- **典型创新点**：从「更好的对齐损失」转向「**不训练也能对齐**」以及「**新基准/新评测维度**」（MS-CXR-T 的时序语义就是靠新基准立住的）。

---

## 五、参数高效 / 蒸馏到小模型

| 工作 | 年份/发表处 | 做法 | 关键数字 |
|---|---|---|---|
| **Less Could Be Better** | 2024, MIDL | 系统比较 LoRA 与全参微调（FFT），对象是两个 CXR 自监督基础模型（MAE、MRM），三个数据集（NIH ChestX-ray14 / CheXpert / RSNA），三档标注比例 | LoRA 在 **18 个迁移任务中的 13 个**优于 FFT；NIH 1% 标注下 MRM+LoRA **80.6** vs FFT 80.1；MAE 上 **77.1 vs 74.2（+2.9）**，仅调 **0.3%** 参数；100% 数据时以 1.5% 参数持平 |
| **CARZero** | 2024, CVPR | Cross-Attention Alignment：在**冻结的 CLIP 图像编码器**之上加交叉注意力对齐模块做放射学零样本分类 | 具体 AUC 本次未从正文核到；[CVF 论文页](https://openaccess.thecvf.com/content/CVPR2024/papers/Lai_CARZero_Cross-Attention_Alignment_for_Radiology_Zero-Shot_Classification_CVPR_2024_paper.pdf) |
| **BioViL 的文本初始化技巧** | 2022, ECCV | 少样本线性探针时，把分类头权重 **β 初始化为类文本嵌入 [t¹,…,t^C]**、偏置置零 | 论文称该初始化「提升性能并进一步减少人工标注需求」（未给单独增量数字） |

- **拥挤程度**：**最不拥挤的一条**。CXR 上的 PEFT 研究到 2024 年仍以「LoRA vs FFT 谁更好」的经验性对比为主（MIDL 这篇本身就是 empirical study），尚未形成方法论饱和。
- **数据规模要求**：**可以完全绕开 MIMIC-CXR 预训练**——直接用公开 CXR 基础模型（MAE/MRM/BioViL 权重）在 CheXpert/RSNA 上做 LoRA。
- **2024 后趋势**：把 PEFT 与「冻结大模型」组合（CARZero 的冻结 CLIP + 注意力头、JBHI 的全冻结扩散模型），即**训练参数越少、越依赖现成对齐能力**。

---

## 六、专节：「已有强分类器 + 接入语言对齐」学界怎么做

### 6.1 有没有「在已有监督分类器上做语言对齐」的先例？

**未找到。** 本次检索覆盖的 10 余篇代表工作（CheXzero / BioViL / BioViL-T / MGCA / MedKLIP / KAD / MedFILIP / MAVL / CARZero / LDM-grounding），**全部从零做视觉-语言预训练**（MIMIC-CXR 图文对），没有一篇的起点是「一个已训练好的 10 类 CheXpert 监督分类器」。也就是说，这条具体路径在公开文献中**尚无占位者**。

### 6.2 但存在四种「保留已有视觉塔、只加对齐侧」的近似形态

| 形态 | 代表 | 冻结的是什么、训练的是什么 |
|---|---|---|
| **编码器 + 语言 query 头** | KAD（DQN）、MedKLIP（Transformer 融合模块） | 视觉编码器与语言 query 解耦：推理时把**疾病名当 query** 输入，换病种只需换 query，不需重训编码器 |
| **冻结 CLIP 编码器 + 交叉注意力对齐模块** | CARZero (CVPR 2024) | 图像编码器冻结，只训练对齐模块 |
| **文本嵌入初始化分类头** | BioViL 少样本协议 | 分类头权重由类文本嵌入初始化（β = [t¹…t^C]），本质是「把语言先验塞进已有分类头」 |
| **全冻结基础模型 + 零训练** | LDM phrase grounding (JBHI 2024) | 权重全不动，只取中间层注意力 |

### 6.3 一个必须注意的数字对照

若以 RSNA Pneumonia 这一个二分类任务为共同参照：BioViL 零样本 **0.8280**、CheXzero 零样本 **0.8579**、MedKLIP 零样本 **0.8694**（MedKLIP Table 1）。也就是说，**已发表的「零样本」VLP 在该任务上已高于本项目的 10 类多标签集成 AUC 0.82**。
**重要限定**：两者任务口径不同（RSNA 是单病种二分类，CheXpert 10 类是跨类别宏平均多标签），**不可直接比较优劣**；此处只陈述文献数字，不构成任何性能判断。

---

## 七、检索局限（必须声明）

1. **CheXzero 的一手指标未核实**：Nature Biomedical Engineering 原文页（s41551-022-00936-9）与 PMC 镜像均因跨域重定向/reCAPTCHA 无法抓取，其「CheXpert 5 类零样本平均 AUC 81.1%」这一广为引用的数字**本次未从一手页面确认**；上表中 CheXzero 数字全部来自 MedKLIP 的统一复现口径。
2. **MGCA、BioViL-T、CARZero、MAVL 的具体 AUC**：正文表格在抓取中被截断，未取到，已逐处标注「未核到」，未做估计。
3. **「报告监督 vs 纯标签监督」的干净消融数字**：未找到。
4. 部分出版方（Nature 系）整站拦截自动抓取，故 KAD 的逐病种 AUC 表未能逐格核对，仅采用其摘要与结论性表述。

---

## 参考链接

- MedKLIP (ICCV 2023): https://arxiv.org/abs/2301.02228
- KAD (Nature Communications 2023): https://arxiv.org/abs/2302.14042
- BioViL (ECCV 2022): https://ar5iv.labs.arxiv.org/html/2204.09817
- BioViL-T (CVPR 2023): https://ar5iv.labs.arxiv.org/html/2301.04558
- MGCA (NeurIPS 2022): https://ar5iv.labs.arxiv.org/html/2210.06044
- MedFILIP (IEEE TMI): https://ar5iv.labs.arxiv.org/html/2501.10775
- CheXzero (Nature BME 2022): https://www.nature.com/articles/s41551-022-00936-9 ; 代码 https://github.com/rajpurkarlab/CheXzero
- Zero-Shot Medical Phrase Grounding with Off-the-shelf Diffusion Models (JBHI 2024): https://ar5iv.labs.arxiv.org/html/2404.12920
- Less Could Be Better: PEFT for Medical Vision Foundation Models (MIDL 2024): https://ar5iv.labs.arxiv.org/html/2401.12215
- CARZero (CVPR 2024): https://openaccess.thecvf.com/content/CVPR2024/papers/Lai_CARZero_Cross-Attention_Alignment_for_Radiology_Zero-Shot_Classification_CVPR_2024_paper.pdf
- MAVL (CVPR 2024): https://github.com/hieuvmphan/CVPR2024_MAVL
- CheXpert Plus (2024): https://arxiv.org/abs/2405.19538
