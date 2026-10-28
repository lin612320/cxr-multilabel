# 医学影像 + 视觉语言模型（CXR 方向）投稿出口分层与录用门槛

> 调研对象：中国大陆本科生团队（有 GPU、无临床合作方、无大厂背景），CXR 视觉-语言对齐 + 下游任务。
> 数据时点：2026-10。凡标注「需核实」的数字，本次未能从一手页面取得，请勿直接引用。

---

## 0. 结论速览（先看这 5 条）

1. **最可能命中的会议层是 MIDL（full paper 录用率 54%）与 ISBI / MICCAI workshop**，不是 MICCAI 主会（约 30%）。
2. **最可能命中的期刊层是 Elsevier 中档刊**（CBM / CMPB / BSPC / C&EE），不是 TMI / MIA / npj DM。
3. **APC 不是必须花的钱**：TMI、MIA、CBM、CMPB、BSPC、JBHI 全是混合 OA，走订阅模式对作者 **0 费用**；真正烧钱的是 Sci Rep（$2,850）、PLOS ONE（$2,290）这类全 OA。
4. **「加对齐」这类工作最致命的批评是 incremental**（MICCAI 审稿指南原文列为独立问题项），必须把「对齐」证明成一个可测量的机制，而不是「接上就涨点」。
5. **无临床合作方 ≠ 不能投**，但会失去 MICCAI 指南里「临床价值可抵方法新颖性不足」这条豁免，只能在方法新颖性上硬卷。

---

## 1. 会议梯队

| 会议 | 截稿规律 | 录用率（来源） | 偏好 | 本科生一作 |
|---|---|---|---|---|
| **MICCAI**（CCF-B） | 每年 2–3 月截稿，5 月 rebuttal，6 月通知，10 月开会 | 2024：2,869 投稿，形式录用 ~11%，35% 早期拒，54% 进 rebuttal [官方](http://conferences.miccai.org/2024/en/Update-on-MICCAI-2024-Paper-Reviews.html)；2025：3,677 投 / 1,014 录 = **29%** [南通大学](https://ai.ntu.edu.cn/2025/0618/c9858a268454/page.htm)；审稿指南自述「typically ~30%」 | 方法新颖性 OR 临床价值二者之一足够强即可（指南原文承认临床影响可抵方法创新不足） | **有先例**。南通大学 2023 级本科生一作中稿 MICCAI'25 [链接](https://ai.ntu.edu.cn/2025/0618/c9858a268454/page.htm) |
| **IPMI** | 单轨、约两年一届（奇数年），2025 年有独立 CFP [ipmi2025.org](https://ipmi2025.org/call-for-papers.html) | 需核实（无官方公开统计） | 方法/理论深度 > 临床；篇幅长、评审极硬 | 少见 |
| **CVPR / ICCV / ECCV 主会** | CVPR 11 月、ICCV/ECCV 3 月 | 需核实（近年主会约 20–25%） | 视觉任务新颖性；医学属小众 track | 可能但需强视觉贡献 |
| **CVPR/ICCV 医学 workshop（MED 系列）、MICCAI workshop** | 随主会，通常 3–6 月 | 需核实（workshop 普遍 50%+，且多为非 archival） | 应用落地、初步结果即可 | **很常见**，适合作为第一次中稿 |
| **NeurIPS 及 Medical Imaging meets NeurIPS workshop** | 主会 5 月截稿；workshop 约 8–9 月 | 主会需核实；workshop 需核实（多为非 archival、可挂 arXiv） | workshop 看重「有意思的问题」而非完整故事 | 常见 |
| **AAAI** | 每年 8 月截稿 | 需核实 | 方法完整、ablation 齐全 | 较少（周期长、体量大） |
| **ACL 生物医学 track / BioNLP workshop** | ACL 2 月；workshop 3–4 月 | 需核实 | 语言侧建模、报告生成、评测设计 | 可能，但需 NLP 味 |
| **MIDL**（医学影像深度学习） | 每年约 1–2 月截稿，7 月开会 | **full paper 54%**（217 篇送审，117 接收：36 oral + 81 poster），short paper 105/170 [PMLR v250 前言](http://proceedings.mlr.press/v250/burgos24a.html) | OpenReview 公开评审、单盲，重视可复现与诚实评测 | 常见 |
| **ISBI**（IEEE 生物医学成像） | 每年约 11–12 月截稿 | 需核实 | 工程性、应用性友好，门槛显著低于 MICCAI | 常见 |

**关键提醒**：MICCAI 2024 有 **91 篇 desk reject，最常见原因是篇幅不合规**（官方原文）。这是零成本的坑，务必先按模板排页。

---

## 2. 期刊梯队（重点）

> IF 一栏：本次未能从 JCR 一手页面取到数值（Clarivate 付费墙、ScienceDirect 返回 403），只给出可核查的分区/相对位置；具体 IF 请以投稿时最新 JCR 为准。

### 2.1 一区 / 顶刊

| 期刊 | 分区与难度（来源） | 审稿周期 | APC | 对小改进友好度 |
|---|---|---|---|---|
| **IEEE TMI** | Q1，多小类前 10；LetPub 标注「Very difficult」 [链接](https://www.letpub.com/cn/index.php?page=journalapp&view=detail&journalid=3401) | 约 5.4 个月 | 混合 OA，LetPub 记 N/A（订阅模式不收费） | 低 |
| **Medical Image Analysis** | Q1；LetPub 标注录用率 **约 25%** [链接](https://www.letpub.com/journal-selector/journal/5790) | 约 5.0 个月 | 混合 OA（订阅模式不收费） | 低 |
| **IEEE JBHI** | Q1，LetPub 列出 IF 6.800（2025–2026 周期） [链接](https://www.letpub.com/index.php?page=journalapp&view=detail&journalid=9464) | 需核实 | 混合 OA | 中低；医工交叉里相对宽容 |
| **npj Digital Medicine** | Q1，Medical Informatics 2/54 [链接](https://www.letpub.com/journal-selector/journal/11136) | 约 15 周 | **全 OA：USD 3,790**（GBP 2,790 / EUR 3,090） | 很低：偏临床落地与政策 |
| **Nature Communications** | Q1 综合 | 需核实 | 全 OA，约 $6,000+ 量级（需核实） | 极低 |

### 2.2 中档（**性价比与命中率的最佳区间**）

| 期刊 | 说明 | APC | 友好度 |
|---|---|---|---|
| **Computers in Biology and Medicine (CBM)** | Elsevier，医学+计算交叉，发文量大 | 混合 OA，订阅模式 **0 费用**；选 OA 约 $3,000+ 量级（需核实） | **高**：接受「扎实实验 + 中等创新」 |
| **Computer Methods and Programs in Biomedicine (CMPB)** | 偏方法+系统实现 | 同上 | 高 |
| **Biomedical Signal Processing and Control (BSPC)** | 偏信号/图像处理工程 | 同上 | 高 |
| **Computers & Electrical Engineering (C&EE)** | 更工程化，门槛更低 | 同上 | 很高 |
| **Artificial Intelligence in Medicine (AIIM)** | 偏 AI 方法论，比 CBM 挑 | 同上 | 中 |

> 这 5 本都是混合 OA：**不选 OA 就不交 APC**，是学生团队最该走的路。审稿周期普遍 2–4 个月一审（需核实具体刊）。

### 2.3 开源 / 快发

| 期刊 | APC（来源） | 周期（来源） | 备注 |
|---|---|---|---|
| **Scientific Reports** | **USD 2,850**（GBP 2,290 / EUR 2,490）[LetPub](https://www.letpub.jp/index.php?page=journalapp&view=detail&journalid=8695) | 投稿→首决定 56 天，→接收 133 天（出版方数据，同上） | JIF Q1 21/141；对「小改进」相对宽容，但 $2,850 |
| **PLOS ONE** | **USD 2,290** [LetPub](https://www.letpub.tw/index.php?page=journalapp&view=detail&journalid=6775) | 约 2.6 个月 | JIF Q2 49/141；重方法正确性、轻新颖性 |
| **PeerJ Computer Science** | 需核实（约 $1,000–1,500 量级） | 需核实 | 便宜，但医学认可度一般 |
| **Frontiers 系列** | 需核实（约 $2,000–3,500 量级，逐年上调） | 需核实 | 快，但国内评价体系争议大 |
| **Bioengineering (MDPI)** | **CHF 2,700** [LetPub](https://www.letpub.com/journal-selector/journal/26166) | 首决定约 15.9 天 | ⚠️ 仅 Scopus/DOAJ 收录、**无 WoS 分区**，国内考核可能不认 |

---

## 3. 现实可行的发表路径

对「强分类器 baseline + 加语言对齐 + 若干下游任务」这个形态，按命中概率排序：

**第一梯队（现实主力）**
- **会议**：MIDL full paper、ISBI、MICCAI/CVPR 医学 workshop。要求：1–2 个公开数据集（NIH-CXR14 / CheXpert / MIMIC-CXR 任一 + 1 个跨机构集做外部验证）、3–5 组消融、与 2–3 个 baseline 同条件对比。**不需要临床医生**。
- **期刊**：CBM / CMPB / BSPC / C&EE。要求：2–3 数据集、5–8 组消融、校准或不确定性分析、统计显著性检验。

**第二梯队（需一次「叙事升级」）**
- MICCAI 主会、AIIM、JBHI。必须在下列三条里占一条：(a) 提出新的对齐目标/正则并给出机制解释；(b) 证明对齐带来的**可测量新能力**（少样本迁移、零样本、跨数据集泛化、报告生成事实性提升）；(c) 有放射科医生参与的 reader study。

**第三梯队（现阶段不建议投入）**
- TMI、MIA、npj DM、Nature Communications。这三类要么要求 ≥3 数据集 + 多中心外部验证 + 与最新 SOTA 全面公平对比 + 强机制创新，要么要求真实临床部署证据。无临床合作方时，缺的正是「临床价值」这条豁免通道。

**实验量红线（经验归纳，非官方标准）**
- 顶会/一区：≥3 数据集（含跨机构）、≥8–12 组消融、多种子 + 95% CI、p 值、失败案例分析；医生参与虽非硬性，但外部验证集几乎默认要求。
- 中档期刊：2–3 数据集、4–6 组消融、1 次外部验证。
- 保底 OA：1–2 数据集、3–4 组消融，但会把「overclaim」当主要攻击点。

---

## 4. 审稿人最常拒稿的理由（有据可依的部分）

MICCAI 官方审稿指南把评审拆成固定问题清单 [原文](http://conferences.miccai.org/2024/en/REVIEWER-GUIDELINES.html)，其中直接对应这类工作软肋的是：

1. **「Does the work make a substantial contribution… or is it mostly incremental over previous work?」** —— incremental 是被写进评审表的独立判据，不是印象分。
2. **「是否报告了足够多的性能指标？是否带不确定性（误差棒/标准差）？」** —— 只报一个 AUC 单项、不做多种子，是常见扣分点。
3. **「是否做了正确的统计分析（如 p 值）？」** —— 「涨了 0.8 个点」若无显著性检验，等于没涨。
4. **「数据是否覆盖了患者与疾病表现的多样性与范围？」** —— 单中心/单数据集 = 泛化性存疑，这是「只在单数据集验证」被拒的官方依据。
5. **「数据采集、处理与划分方法是否说明清楚？」** —— 划分不透明会被疑数据泄漏。
6. 指南同时写明：审稿人若认为方法不新颖，**必须给出前人工作引证**。所以「incremental」通常伴随「你就是把 CLIP 接上去」这类具体指控。

其他高频模式（领域共识，非官方统计，标注为推断）：
- **baseline 不公平**：换 backbone、换预训练数据、自己复现 baseline 时削弱对手。
- **缺乏临床验证**：无外部集、无 reader study，却宣称「临床可用」。
- **对齐的增益来源不明**：把分类器涨点归因于对齐，但没做「冻结图像编码器 / 去掉文本分支 / 随机文本」的受控消融。
- **desk reject**：超页、匿名违规（MICCAI 明确写「violating the guidelines for anonymity may be rejected without further consideration」）。

---

## 5. 中文期刊 / 会议兜底

| 出口 | 门槛与周期 | 费用 |
|---|---|---|
| **中国图象图形学报** | 一周内出审理费通知；**5 个月内未收到退稿通知可自行处理**（即最长约 5 个月）[官方处理流程](http://txtx.publish.founderss.cn/zh/info/13447/) | **400 元/页（2026 年起），无彩图费**；无课题经费可申请减免（同上） |
| **计算机辅助设计与图形学学报（JCAD）** | 需核实（CCF 推荐中文刊，周期通常 3–8 个月） | 需核实 |
| **软件学报** | 需核实（国内顶刊，审稿长、要求完整理论/系统贡献） | 需核实 |
| **EI 会议（国内各类）** | 门槛低、周期短（1–3 个月），但认可度取决于学校认定 | 通常 2,000–4,000 元（需核实） |

> 优势：中文刊**不要求英文写作与 rebuttal 战**，且 400 元/页约合 ¥3,000 上下，远低于任何 OA 期刊。

---

## 6. APC 与成本汇总

| 类型 | 代表 | 费用（美元量级） |
|---|---|---|
| **完全免费（作者侧）** | MIDL / PMLR 论文集、MICCAI/ISBI 论文本身 | **$0**（只交会议注册费，学生约 $500–800，需核实） |
| **混合 OA 不选 OA** | TMI、MIA、JBHI、CBM、CMPB、BSPC、C&EE、AIIM | **$0** |
| **中文刊** | 中国图象图形学报 | 约 ¥3,000（400 元/页） |
| **低价全 OA** | PeerJ CS（需核实） | 约 $1,000–1,500 |
| **中价全 OA** | PLOS ONE **$2,290**；Bioengineering **CHF 2,700** | $2,300–3,300 |
| **高价全 OA** | Scientific Reports **$2,850**；Frontiers（需核实） | $2,800–3,500 |
| **顶刊全 OA** | npj Digital Medicine **$3,790**；Nature Communications（需核实，$6,000+） | $3,800–7,000 |

**省钱结论**：先投「混合 OA 不选 OA」的期刊，或投 MIDL/ISBI 会议——这两条路把 APC 压到 0。只有在中稿无望、需要保底时，才考虑自费 $2,290–2,850 的 Sci Rep / PLOS ONE。

---

## 7. 纪律说明

- **已有一手来源**：MICCAI 2024/2025 投稿与录用数、MIDL 2024 录用率、各刊 APC 与审稿周期（LetPub 汇总的出版方数据）、中国图象图形学报版面费与审稿时限。
- **需核实**：IPMI 录用率、CVPR/NeurIPS/AAAI/ACL 各 track 录用率、Elsevier 中档刊 OA 选项的具体金额（ScienceDirect 返回 403）、Frontiers/PeerJ/Nat Commun APC、全部期刊的最新 IF 数值、JCAD 与软件学报的周期与版面费。
- 本报告**不构成「一定能中」的判断**。录用率是群体统计，个体差异极大；且 VLM + CXR 赛道 2025 年后投稿量增长很快，历史录用率会低估当期难度。
