# 医学 AI 顶级 outlet 研究热点与可解释性方向现状调研

> 检索时间：本次会话。数据以 MICCAI 官方 Open Access 论文集（papers.miccai.org）与其公开评审记录为准，辅以社区聚合站 MICCAI Explorer（最后更新 2026-10-25）。**凡"官方统计"与"个人/社区整理"会逐条标注。**

---

## 0. 一句话结论

**可解释性不是冷门，但它不是增长引擎。** 在 MICCAI，可解释性有官方 subject-area 标签、有稳定录用，但绝大多数落在 3–4 分区间、靠 rebuttal 过关；能进 Top-20 的从来不是"我加了可解释性"，而是"可解释性作为手段解决了另一个硬问题"（OOD 泛化、concept leakage、faithfulness 可定量）。对"胸片多标签 + 概念瓶颈 + 知识约束"这个选题，**赛道成立、有直接先例，但必须先跨过 CBM 已被公开证伪的三个坑。**

---

## 1. MICCAI 近年规模与热点

### 1.1 规模（社区聚合统计，源数据为官方论文集）

| 年份 | 录用论文数 | 带代码比例 | 平均评审分 |
|---|---|---|---|
| 2021 | 531 | 51.0% | — |
| 2022 | 573 | 58.6% | — |
| 2023 | 730 | 64.0% | — |
| 2024 | 856 | 67.9% | — |
| 2025 | 1,027 | 69.1% | 3.89 / 6 |
| 2026 | 1,165 | 73.5% | 3.84 / 6 |

来源：[MICCAI Explorer 总览](https://miccai-explorer.github.io/)。**注意这是社区整理，不是 MICCAI Society 官方发布的统计**；单篇论文与评审原文可在 [papers.miccai.org](https://papers.miccai.org) 核验。

两条可读信号：（a）规模六年翻倍，但**平均分从 3.89 微降到 3.84**，说明扩刊没有放宽标准；（b）**带代码比例升至 73.5%**，复现性已从加分项变成默认项——你们的 baseline 若不开源，会在起评分上吃亏。

### 1.2 ⚠️ 一个必须先说的方法学警告

MICCAI Explorer 明确标注：**2025 年起 MICCAI 大改 subject-area 分类体系**，改为"六组各选一个 tag"，其中一组是身体部位，导致 2025 年中位论文 tag 数从 3 涨到 5。原文举例："Abdomen" 在 2024 年是可选 tag（31 篇），2025 年变成必选组后变成 174 篇；2023→2024 最大涨幅仅 2.6 个百分点，而 2024→2025 高达 16.8 个百分点。**因此任何"某主题 2025 年暴涨"的说法，先要排除标签改版假象。** 来源：同上 [总览页](https://miccai-explorer.github.io/)。

### 1.3 可解释性在 MICCAI 的占比与走向

**官方没有发布"可解释性论文占比"的统计数字——此项「未确认」。** 但可确认三件事：

1. **可解释性是 MICCAI 官方承认的一级 subject area**，标签为 `Machine Learning -> Interpretability / Explainability`（见任意可解释性论文页面底部的 Topic 列表，如 [CRL, MICCAI 2025](https://papers.miccai.org/miccai-2025/0482-Paper1569.html)）。
2. **我自行统计（非官方）**：MICCAI 2025 Top-20 高分论文中含 explainable/interpretable 主题的仅 2 篇（[An Anatomical Significance-Aware Architecture for Explainable Myocardial Infarction Prediction](https://papers.miccai.org/miccai-2025/0061-Paper3121.html)，5.00，Oral；[CRL](https://papers.miccai.org/miccai-2025/0482-Paper1569.html)，5.00，Poster）；MICCAI 2026 Top-20 中仅 1 篇（[Low-Rank-Modulated Functa ... for Interpretable Ultrasound Video Analysis](https://papers.miccai.org/miccai-2026/0599-Paper1186.html)，5.33，Oral）。**即约 5–10% 的头部席位，稳定但非主流。**
3. **走向判断（推断，非官方）**：从 2026 年标题密度看，增长最快的是 foundation model / 扩散生成 / MoE / agent / digital twin（如 [Top-20 中 Oral 大量集中于 foundation model 适配与生成式建模](https://miccai-explorer.github.io/year/2026.html)）。可解释性**不是增长赛道，是被视为"基础议题"的存量赛道**。

### 1.4 三个真实案例：可解释性论文在 MICCAI 到底怎么被打分

这是本次调研最有价值的部分——MICCAI 公开全部评审原文。

**案例 A（最好情况）：CRL, MICCAI 2025，均分 5.00，Top-20**
[Learning Concept-Driven Logical Rules for Interpretable and Generalizable Medical Image Classification](https://papers.miccai.org/miccai-2025/0482-Paper1569.html)
- 摘要第一句就把自己钉在 CBM 的已知缺陷上："these models often suffer from **concept leakage**"。
- 三位评委给 4 / 5 / 6；R2 写"**The paper does not exhibit major weaknesses**"；R3 写"spotless"。
- **唯一实质批评（R1）**："While the paper qualitatively describes the interpretability of CRL, **it lacks quantitative metrics to assess its effectiveness**."
- 成功要素：可解释性 + **OOD 泛化提升** + 明确针对 concept leakage + 开源。

**案例 B（典型情况）：B-cos 胸片, MICCAI 2026，均分 3.00，靠 rebuttal 三票全转 Accept**
[Faithful, Interpretable Chest X-ray Diagnosis with Artifact-Free B-cos Networks](https://papers.miccai.org/miccai-2026/0372-Paper3915.html)
- 与你们选题最像（胸片、多标签、内在可解释）。评分 4 / 3 / 2。
- R2（3 分）："The proposed method **did not achieve a balance between interpretability and accuracy**."
- R3（2 分）三条硬批评：① "**Lack of Statistical Rigor** ... reporting minimal statistical significance—such as p-values, Cohen's d, or E-values—is essential"；② "**Inadequate Localization Validation** ... Providing a single case is not acceptable as representative evidence"；③ 图 3 折线重叠，"relying solely on a performance comparison chart is insufficient"。
- 作者用 rebuttal 补了全测试集 mIoU + paired t-test（max p=7.0e-3），三票全部翻转为 Accept。

**案例 C：AdaCBM, MICCAI 2024，R1 打 2 分后翻盘**
[AdaCBM: An Adaptive Concept Bottleneck Model for Explainable and Accurate Diagnosis](https://papers.miccai.org/miccai-2024/045-Paper3895.html)
- R1 原文："**Lack of novelty** ... It is **not clear to me how this approach is explainable** and the results from the proposed method are not easily understandable."（Reject, 2）→ rebuttal 后 Weak Accept (4)。

**模式总结**：可解释性论文在 MICCAI **能中，但起评分普遍偏低**（3.00–5.00），且高度依赖 rebuttal 补救。R1 那种"你到底哪里可解释了"的质问是**结构性高频质疑**，不是个例。

---

## 2. 其他关键 outlet 的偏好

### 2.1 MLHC / CHIL / MIDL / ISBI

| Venue | 偏好 | 依据 |
|---|---|---|
| **CHIL**（AHLI） | 最明确欢迎**评估/审计/benchmark 类**工作 | 官方 CFP 原文列三大类，其中第二类即"**Applied and evaluative research: applying, characterizing, auditing, evaluating, and benchmarking ML approaches to healthcare problems**"。8–10 页；强制 Data&Code / IRB / AI 使用声明，缺失可 desk-reject；评审维度含 Reproducibility、Ethical Data Handling。[CFP](https://chil.ahli.cc/submit/call-for-papers/) |
| **MIDL** | 深度学习×医学影像的**专门论坛**，open review，接受 dataset 与 software demo；明确关注 noisy reference standards、高维数据 | [Aims and scope](https://2026.midl.io/aims-and-scope) |
| **MLHC** | research papers + clinical abstracts **双 track**，偏临床问题驱动 | [官网](https://www.mlforhc.org/)（有 [2026 accepted research papers](https://www.mlforhc.org/2026-accepted-research-papers) 与 [clinical abstracts](https://www.mlforhc.org/2026-accepted-clinical-abstracts) 两个列表） |
| **ISBI** | 4 页短文，覆盖面极广（成像/重建/分割/分类/临床转化），录用门槛低于 MICCAI，适合**先落地一篇** | [ISBI 2026 CFP](https://biomedicalimaging.org/2026/contributors/papers/)。*具体 topic 清单本次未能抓取到正文，标「未确认」。* |

**结论：如果你们想做"benchmark / 评估 / 大规模审计"型工作，CHIL 是四个里最对口的；ISBI 是最容易的第一站；MIDL 适合方法+数据并重。**

### 2.2 期刊

- **Nature Medicine**：连续两篇 editorial 把标准说得极硬——[Show us the evidence for the value of medical AI](https://www.nature.com/articles/s41591-026-04389-4)、[For trustworthy AI, keep the human in the loop](https://www.nature.com/articles/s41591-025-04033-7)。取向是**临床价值证据与前瞻性/人机协同验证**，纯方法可解释性基本不在射程内。
- **npj Digital Medicine**：有明确的报告规范导向文章 [Best practices for authors of healthcare-related artificial intelligence manuscripts](https://www.nature.com/articles/s41746-020-00336-w)；同时大量发表 benchmark（如 [AgentClinic 多模态临床 agent benchmark](https://www.nature.com/articles/s41746-026-02674-7)）→ **benchmark 类在 npj DM 有稳定位置**。
- **IEEE TMI**：2025 年有专门 editorial 把录用标准写成四条——[Editorial Criteria for TMI Papers—Significance, Innovation, Evaluation, and Reproducibility](https://ieeexplore.ieee.org/document/11224871)。**"Evaluation" 与 "Reproducibility" 被单列为标准**，这对你们的实验设计要求极高。
- **Medical Image Analysis**：范围宽（方法+验证+临床转化），见 [Guide for authors](https://www.sciencedirect.com/journal/medical-image-analysis/publish/guide-for-authors)。

---

## 3. 可解释性研究现状：CBM 已被系统性质疑

### 3.1 CBM 近年落在哪些 venue

- **医学落地在 MICCAI**：[AdaCBM (2024)](https://papers.miccai.org/miccai-2024/045-Paper3895.html)、[Learning a Clinically-Relevant Concept Bottleneck for Lesion Detection in Breast Ultrasound (2024)](https://papers.miccai.org/miccai-2024/449-Paper4008.html)、[CRL (2025)](https://papers.miccai.org/miccai-2025/0482-Paper1569.html)、[Testable Concept Bottlenecks for Pretreatment pCR Prediction in Breast DCE-MRI: Faithfulness and Reliability (2026)](https://papers.miccai.org/miccai-2026/paper/4538_paper.pdf)。
  → 注意 2026 那篇标题里直接写了 **Faithfulness and Reliability**，说明"仅声称可解释"已不够，必须证明忠实性。
- **方法/理论在 NeurIPS / ICLR / ECCV**：见下。

### 3.2 ⭐ 对 CBM 的批评性工作（这是你们必须读的一组）

| 批评点 | 论文 | Venue |
|---|---|---|
| **概念没学到你以为的语义** | [Do Concept Bottleneck Models Learn as Intended?](https://browse.arxiv.org/abs/2105.04289) | arXiv 2105.04289（Margeloiu 等） |
| **概念泄漏 concept leakage**（软概念里夹带任务信息，瓶颈形同虚设） | [Addressing Leakage in Concept Bottleneck Models](https://proceedings.neurips.cc/paper_files/paper/2022/hash/944ecf65a46feb578a43abfd5cddd960-Abstract.html) | NeurIPS 2022 |
| **泄漏与可解释性的系统分析** | [Leakage and Interpretability in Concept-Based Models](http://export.arxiv.org/abs/2504.14094) | arXiv 2504.14094 |
| **概念标注噪声会摧毁 CBM 声称的优势** | [An Analysis of Concept Bottleneck Models: Measuring, Understanding, and Mitigating the Impact of Noisy Annotations](https://browse-export.arxiv.org/abs/2505.16705v2) | NeurIPS 2025（Park & Mun） |
| **⭐干预效果不如预期，需"概念重对齐"才能救** | [Improving Intervention Efficacy via Concept Realignment in Concept Bottleneck Models](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03805.pdf) | ECCV 2024 |
| **黑箱可干预性的替代路线（暗示 CBM 不是唯一解）** | [Beyond Concept Bottleneck Models: How to Make Black Boxes Intervenable?](https://www.research-collection.ethz.ch/bitstream/handle/20.500.11850/655272/Beyond_Concept_Bottlenecks_arXiv.pdf) | ETH（arXiv） |
| **生成式 CBM 的可行性** | [Concept Bottleneck Generative Models](https://proceedings.iclr.cc/paper_files/paper/2024/file/9149fc44c95ce58e3ca529a1e34c2691-Paper-Conference.pdf) | ICLR 2024 |
| **关系型 CBM（概念间关系建模）** | [Relational Concept Bottleneck Models](https://neurips.cc/media/neurips-2024/Slides/95923.pdf) | NeurIPS 2024 |

**这组文献的含义很明确**：CBM 的三个原始卖点（概念可解释、可干预、精度不掉）**在 2022–2025 年被逐条检验并部分推翻**。审稿人现在大概率知道 concept leakage 这个词——CRL 就是靠"显式解决 leakage"拿到 5.00。

---

## 4. "知识约束/结构化先验"在医学影像的现状

**有人做过，而且能进顶会，但主流做法是"知识当监督信号"，不是"知识硬约束网络连接"。**

- [Fine-tuning Vision Language Models with Graph-based Knowledge for Explainable Medical Image Analysis](https://papers.miccai.org/miccai-2025/0339-Paper3192.html)（MICCAI 2025，评分 3/4/5，Provisional Accept）：用生物先验构造视网膜血管图 → GNN + Integrated Gradients → 蒸馏成文本 → 指令微调 VLM。评委 R1 的关键质疑是"**pipeline 复杂度未被证明优于更简单的可解释方案**"。
- [CRL](https://papers.miccai.org/miccai-2025/0482-Paper1569.html)（MICCAI 2025，5.00）：在二值概念上加**布尔逻辑层**学规则——这就是"结构化先验约束"最成功的一种形态，因为它同时给出 local + global 可解释性。
- [Knowledge Tree Driven Contextualized Instruction Tuning of Foundation Models for Epilepsy Drug Recommendation](https://papers.miccai.org/miccai-2025/0473-Paper2254.html)（MICCAI 2025）：知识树做结构化先验。
- [FARSIGHT: ... Prior Knowledge Guided Vision Language Model](https://papers.miccai.org/miccai-2026/0373-Paper0806.html)（MICCAI 2026）。
- [Case-Aware Medical Image Classification with Multimodal Knowledge Graphs and Reliability-Guided Refinement](https://export.arxiv.org/abs/2605.22547)（arXiv）：多模态知识图谱路线。

**判断**：把"知识图谱"直接接到网络结构上、并证明其优于"知识作为辅助 loss / teacher 信号"的**干净对照实验，我没有检索到**——这既可能是空白，也可能是审稿人已经厌倦的方向。**建议你们把"知识约束"设计成可消融、可量化收益的机制，并必须与"无知识的同架构"和"知识仅作辅助 loss"两条 baseline 对比。**

---

## 5. 审稿人对可解释性工作的真实质疑模式（均为评审原文）

| # | 质疑模式 | 原文出处 |
|---|---|---|
| 1 | **可解释性没有定量指标** | CRL R1："lacks quantitative metrics to assess its effectiveness" — [链接](https://papers.miccai.org/miccai-2025/0482-Paper1569.html) |
| 2 | **单例定性图不算证据，要全测试集指标** | B-cos R3："Providing a single case is not acceptable as representative evidence" — [链接](https://papers.miccai.org/miccai-2026/0372-Paper3915.html) |
| 3 | **缺统计显著性检验** | B-cos R3："reporting minimal statistical significance—such as p-values, Cohen's d, or E-values—is essential" |
| 4 | **可解释 vs 精度 trade-off 没讲清** | B-cos R2："did not achieve a balance between interpretability and accuracy" |
| 5 | **没证明比更简单的可解释方案更好** | GFT R1："not sufficiently justified against potentially simpler explainability approaches" — [链接](https://papers.miccai.org/miccai-2025/0339-Paper3192.html) |
| 6 | **解释与决策不一致（因果性存疑）** | GFT R2："There is a situation where the VLM explanation and the GNN result are inconsistent ... the explanation given by VLM seems unreliable" |
| 7 | **专家评估规模小、评分者偏差** | GFT R1："only two experts assessing 48 responses ... using a 'teacher' VLM for automated scoring introduces potential bias" |
| 8 | **"可解释"本身没被定义，novelty 不足** | AdaCBM R1："not clear to me how this approach is explainable"；"Lack of novelty" — [链接](https://papers.miccai.org/miccai-2024/045-Paper3895.html) |

**这 8 条几乎可以当作你们实验章节的 checklist 反向写。**

---

## 6. 对"胸片多标签 + 概念瓶颈 + 知识约束"选题的判断

**可行的部分**
1. 赛道真实存在且有官方 tag，MICCAI/MIDL/ISBI/CHIL 都可投。
2. 胸片 + 内在可解释有直接先例（B-cos, MICCAI 2026），说明"胸片多标签"不是问题。
3. 概念+规则+泛化的组合已在 MICCAI 拿到 5.00（CRL），**说明"知识约束"是当下被认可的可解释性 formulation**。

**必须补的四件套（否则会落到 3.00 那一档）**
1. **定量可解释性指标**：不能只给热图。至少要有概念级 faithfulness（如 concept 删除/插入曲线、EPG、全测试集 mIoU）+ 显著性检验（paired t-test / 多 seed）。
2. **显式处理 concept leakage**：参照 NeurIPS 2022 与 CRL 的做法，证明瓶颈里没有夹带任务信息（如 concept 仅泄漏可预测性、concept→label 映射的线性 probe 检验）。
3. **干预实验要做真**：ECCV 2024 那篇已证明朴素干预效果不如预期。你们的干预实验必须给出"干预前/后精度变化曲线 + 与随机干预的对照"。
4. **OOD 泛化**：CRL 能上 5.00 很大程度靠 OOD 提升。胸片跨数据集（NIH ↔ CheXpert ↔ RSNA）是现成的 OOD 场景。

**不建议**
- 不要把"我们用了知识图谱"当 novelty。审稿人会问第 5 条（比简单方案好在哪）。
- 不要在没有临床合作的情况下声称临床可用性——GFT 那篇的专家评估被质疑规模，你们若做不了专家研究，就老老实实做定量+OOD，别硬凑。

---

## 7. 明确标注为「未确认」的项

- MICCAI 官方发布的**可解释性论文占比**数字：未找到，官方未发布。
- MICCAI 2025/2026 各 subject-area 的**完整论文数表**（页面图表由 JS 渲染，本次未取到数值）：未确认。上文 1.3 的 Top-20 占比为我按公开榜单人工统计，非官方统计。
- **ISBI 2026 完整 topic 清单**：页面正文未抓取成功，未确认。
- **MLHC 官方 CFP 原文**：官网 mlforhc.org 的 CFP 子页 404，仅确认其存在 research papers 与 clinical abstracts 双 track，具体评审标准未确认。
- 是否存在"知识图谱硬约束网络连接"并给出干净对照实验的医学影像工作：**未检索到**，不能断言不存在。

---

## 参考链接汇总

**会议统计与论文集**
- MICCAI Explorer（社区聚合，2021–2026）: https://miccai-explorer.github.io/
- MICCAI 2025 年度页: https://miccai-explorer.github.io/year/2025.html
- MICCAI 2026 年度页: https://miccai-explorer.github.io/year/2026.html
- MICCAI 官方 Open Access 论文集: https://papers.miccai.org

**评审原文（可逐条核验）**
- CRL, MICCAI 2025: https://papers.miccai.org/miccai-2025/0482-Paper1569.html
- B-cos 胸片, MICCAI 2026: https://papers.miccai.org/miccai-2026/0372-Paper3915.html
- GFT 图知识+VLM, MICCAI 2025: https://papers.miccai.org/miccai-2025/0339-Paper3192.html
- AdaCBM, MICCAI 2024: https://papers.miccai.org/miccai-2024/045-Paper3895.html

**CBM 批评文献**
- https://browse.arxiv.org/abs/2105.04289
- https://proceedings.neurips.cc/paper_files/paper/2022/hash/944ecf65a46feb578a43abfd5cddd960-Abstract.html
- http://export.arxiv.org/abs/2504.14094
- https://browse-export.arxiv.org/abs/2505.16705v2
- https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03805.pdf
- https://proceedings.iclr.cc/paper_files/paper/2024/file/9149fc44c95ce58e3ca529a1e34c2691-Paper-Conference.pdf

**Outlet 政策**
- CHIL CFP: https://chil.ahli.cc/submit/call-for-papers/
- MIDL Aims & Scope: https://2026.midl.io/aims-and-scope
- MLHC: https://www.mlforhc.org/
- ISBI 2026 CFP: https://biomedicalimaging.org/2026/contributors/papers/
- IEEE TMI Editorial Criteria: https://ieeexplore.ieee.org/document/11224871
- MedIA Guide for Authors: https://www.sciencedirect.com/journal/medical-image-analysis/publish/guide-for-authors
- Nature Medicine editorial (evidence): https://www.nature.com/articles/s41591-026-04389-4
- Nature Medicine editorial (human in the loop): https://www.nature.com/articles/s41591-025-04033-7
- npj Digital Medicine best practices: https://www.nature.com/articles/s41746-020-00336-w
