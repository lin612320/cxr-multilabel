# 大模型（LLM）在医学领域：研究方向图谱与准入评估

> 面向对象：有 GPU、无临床合作方、无大厂背景、现有积累为胸部 X 光多标签分类的本科生团队
> 编制方式：公开文献与权威页面检索，所有数字附来源链接；未取到原文的写「未确认」，不做推测填充。

---

## 0. 总览矩阵（先看这张表）

| 方向 | 拥挤程度 | 数据门槛 | 需临床合作方 | 小团队空间 |
|---|---|---|---|---|
| 1 临床推理与诊断辅助 | 极高（Google/OpenAI/上海 AI Lab） | 中（可用公开病例报告） | 做「方法」需要；做「基准」不需要 | 低，仅剩评测/失败分析 |
| 2 医学报告生成 | 极高（Google、Microsoft） | 高（MIMIC-CXR 需 DUA） | 弱需要 | 中，仅在「指标与可解释性」侧 |
| 3 医学问答与知识 | 已饱和（选择题类） | 低（全公开） | 不需要 | 低；多模态 VQA 尚有缝 |
| 4 医学 Agent/工具调用 | 高但未饱和 | 中（模拟 EHR 公开可跑） | 不需要 | **中高，最现实** |
| 5 电子病历/结构化 | 高 | **极高（MIMIC-IV 受控）** | 强需要 | 极低 |
| 6 医学教育/考试类 | 已卷死 | 低 | 不需要 | 几乎为零 |
| 7 评估与安全 | 高但在扩散 | 低—中 | 弱需要 | **中高** |

---

## 1. 临床推理与诊断辅助

**代表工作**

- **Med-PaLM（Nature 2023）**：Flan-PaLM + 医学指令微调 + 提示策略，MedQA 达 67.2%，是首个越过「及格线」的模型（[arXiv:2305.09617 摘要](https://arxiv.org/abs/2305.09617)；[Nature 原文](https://www.nature.com/articles/s41586-023-06291-2)）。
- **Med-PaLM 2（2023, arXiv）**：换 PaLM 2 基座 + 领域微调 + ensemble refinement，MedQA **86.5%**，较 Med-PaLM 提升 19 个百分点以上；在 1066 道消费者医学问题的成对人工评比中，医生在 9 个临床效用维度中的 8 个更偏好 Med-PaLM 2 的回答（p<0.001）（[arXiv:2305.09617](https://arxiv.org/abs/2305.09617)）。
- **GPT-4 on Medical Challenge Problems（2023, arXiv）**：无任何专用提示工程即**超出 USMLE 及格线 20 分以上**，且优于医学微调的 Med-PaLM；同时校准性显著优于 GPT-3.5（[arXiv:2303.13375](https://arxiv.org/abs/2303.13375)）。
- **DiagnosisArena（ACL 2026 Findings）**：1113 组「分段病例—诊断」对，覆盖 28 个专科，全部取自 10 种顶级医学期刊的病例报告；o3 / o1 / DeepSeek-R1 分别只有 **51.12% / 31.09% / 17.79%**（[arXiv:2505.14107](https://arxiv.org/abs/2505.14107)）。

**评估**：知识型问答已被大厂封顶（86.5% 且医生更偏好人机对比结果），但「真实诊断推理」远未解决——最先进模型在 DiagnosisArena 上仅过半。注意 DiagnosisArena 的作者是上海交大 / 上海 AI Lab 体系，说明**这条缝已经被中国学术团队自己占了**，迟到者要么换数据源（如中文病例报告、罕见病病例库），要么换任务粒度（分步诊断、鉴别诊断排序）。

**典型论文形态**：新基准 / 系统评估；「新方法」已被大厂算力锁死。

---

## 2. 医学报告生成（影像→报告）

**代表工作**（数字均取自 BJR Artificial Intelligence 2026 系统综述表 1，[PMC13045517](https://pmc.ncbi.nlm.nih.gov/articles/PMC13045517/)）

- **CXR-RePaiR（2021）**：CLIP 式双塔检索，CheXbert macro-F1 0.540，F1-14 为 0.352（CheXpert 外部）/0.274（MIMIC-CXR），生成时间比自回归模型少约 70%，但 BLEU-4 仅约 0.1。
- **BioViL-T（2023）**：对比学习 + 掩码语言建模，CheXbert F1 0.317、**RadGraph F1 0.495**。
- **MAIRA-1（2024, Microsoft）**：RAD-DINO 编码器 + Vicuna-7B + MLP adapter，报告 CheXbert F1-5/F1-14、RadGraph F1 与 **RadCliQ**，含人工评审；少量标注（约 1000 张 CXR）即可恢复全量微调 95% 以上性能。
- **Med-PaLM-M（2023, Google）**：84B LLM + LoRA，**40.5% 的报告被评为人偏好优于原始报告**。
- **Flamingo-CXR（2023, Google）**：多中心 47.2 万张 CXR；逐例比较中「与人类持平或更好」占 43%（美国）/60%（印度）。

**关键结构性事实**：该系统综述纳入的 14 项研究中，**11 项只用胸片、且主要只用 MIMIC-CXR**；作者明确结论是「现有模型仍不能稳定产出高质量报告，且**缺乏标准化评估指标**」——RadCliQ 正是为融合 BLEU/BERTScore/CheXbert/RadGraph 而提出的复合指标。

**评估**：模型侧被 Google（Med-PaLM-M、Flamingo-CXR）与 Microsoft（MAIRA-1）正面占据，且训练成本从 2×RTX 3090 到 1536 张 TPUv4 不等，小团队在「刷指标」上无胜算。**但「指标本身不标准化」是综述白纸黑字承认的公开空白**，属于评测侧而非模型侧的机会。

**典型论文形态**：新方法（大厂）/ 新指标与可解释性分析（小团队可进）。

---

## 3. 医学问答与知识

**当前水位**：MedQA 公开最高报道为 Med-PaLM 2 的 86.5%（2023）；到 2025 年，MedHELM 直接把「LLM 在执照考试上接近满分」当作**立论前提**来批评（[arXiv:2505.23802](https://browse-export.arxiv.org/abs/2505.23802)）。即选择题型 benchmark 已饱和，其学术价值从「测能力」退化为「背景陈述」。

**多模态 VQA** 尚未饱和：GMAI-MMBench（NeurIPS 2024 D&B）由 284 个数据集、38 种影像模态、18 类任务、18 个科室构成，测 50 个 LVLM，**GPT-4o 仅 53.96%**（[arXiv:2408.03361](https://browse-export.arxiv.org/abs/2408.03361)）。VQA-RAD、SLAKE、PathVQA 仍是 2025—2026 年论文主表常客（如 [CVPR 2026 医学 VLM 论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Nejatimanzari_Sparse_Spectral_LoRA_Routed_Experts_for_Medical_VLMs_CVPR_2026_paper.pdf)），但**各数据集的具体 SOTA 数字本次未取到表格原文，标注为未确认**。

**评估**：文本问答赛道关闭；多模态 VQA 仍开放但已进入「拼数据集规模」阶段（GMAI-MMBench 级别），单个本科生团队拼不过。真正可行的是**在既有小数据集上做细粒度错误分析**（如开放/封闭式问题差异、答案粒度、否定与方位表述），属评估型论文。

---

## 4. 医学 Agent 与工具调用

**代表工作**

- **MedAgentBench（2025, Stanford）**：300 个医生撰写的患者级任务、10 个类别、100 个虚拟患者、70 万+ 数据元素、**FHIR 兼容的交互式环境**，代码公开；最强模型 Claude 3.5 Sonnet v2 成功率 **69.67%**，作者自述为「unsaturated benchmark」（[arXiv:2501.14654](https://arxiv.org/abs/2501.14654)）。
- **MedAgentBench v2**：存在后续版本，本次未取到全文，具体指标**未确认**（[PubMed 41758153 条目](https://pubmed.ncbi.nlm.nih.gov/41758153/)）。
- **MedGemma（2025, Google）**：4B/27B 医学视觉-语言基座，在 agentic 评测上比基座模型提升 **10.8%**，微调后 EHR 信息检索错误率降低 **50%**（[arXiv:2507.05201](https://arxiv.org/pdf/2507.05201)）。这提示「Agent 能力可由开源小模型承载」，不必然依赖闭源大模型。
- **RAG 方向**：本次检索到多篇 2026 年会议工作（如 MICCAI 2026 MedAgent  track 的 [CLAP-4-QnA：SNOMED-CT 图 RAG 流水线](https://papers.miccai.org/miccai-2026-sat/MedAgent_002.html)），说明「医学知识图谱 + RAG」仍是活跃投稿方向。

**评估**：这是全文七节中**唯一明确自述「未饱和」**且**环境完全公开、无需真实 EHR** 的方向。60—70% 的成功率意味着有大量可解释的失败模式可供挖掘（工具参数错误、多步规划崩塌、单位与时间换算错误）。且它与「有 GPU」直接相关：可以本地跑 4B—27B 开源模型做多轮工具调用实验。

**典型论文形态**：系统评估 / 失败模式分析 / 小规模新方法（如受限工具集下的规划改进）。

---

## 5. 电子病历与结构化数据

**数据门槛（本节最重要）**

- MIMIC-IV 访问策略为 **Database Credentialed Access**：只有通过认证、签署 DUA、并完成 CITI「Data or Specimens Only Research」培训的用户才可访问（[PhysioNet MIMIC-IV](https://physionet.org/content/mimiciv/3.1/)）。
- 本次访问 PhysioNet 时，MIMIC-IV 与 MIMIC-CXR 的 Files 区均显示：**"Data is not available in your region due to legal or policy restrictions."**（同链接）。这意味着中国大陆团队即便完成认证，也可能在下载环节被区域策略拦截；具体适用范围**未确认**，但已构成硬门槛。
- 结论：**EHR 预测方向对中国大陆本科生团队基本不可进入**，除非能拿到国内医院数据（即必须有临床合作方）。

**方法侧事实**：JAMIA 2025 的一项研究结论是「LLM 在临床预测任务上**不如本地训练的机器学习模型**」（JAMIA 2025;32(5):811-822, doi:10.1093/jamia/ocaf038，[PubMed 40056436](https://pubmed.ncbi.nlm.nih.gov/40056436/)）。这削弱了「用 LLM 做 EHR 预测」的新颖性论证——审稿人会直接引用这条。

**评估**：高拥挤 + 极高数据门槛 + 强临床依赖，三重封闭。不建议作为主赛道。

---

## 6. 医学教育 / 考试类

**事实**：MedQA 已从 67.2%（2023 年初）到 86.5%（2023 年中）再到被 MedHELM 描述为「接近满分」；HealthBench 明确把选择题/短答题型列为「不足以反映真实临床」的旧范式，改用 5000 段多轮对话 + 262 名医生编写的 48,562 条 rubric（[arXiv:2505.08775](https://browse-export.arxiv.org/abs/2505.08775)）。

**评估**：以「模型在某医学考试上得多少分」为核心贡献的论文，2025 年后已无发表价值——天花板被击穿、增量是小数点。唯一残余空间是**非英语/非美式考试**（如中国执业医师、日本医师国试）的跨语言迁移研究，但这属区域性小题目，且同类工作已多。

---

## 7. 评估与安全

**代表工作**

- **HealthBench（OpenAI, 2025）**：5000 段多轮医患/医-专业对话，262 名医生撰写 48,562 条会话专属 rubric；分数演进 GPT-3.5 Turbo 16% → GPT-4o 32% → o3 60%；HealthBench Hard 当前最高仅 **32%**（[arXiv:2505.08775](https://browse-export.arxiv.org/abs/2505.08775)）。
- **MedHELM（Stanford, 2025）**：5 大类 22 子类 **121 个任务**的临床验证分类法（29 名临床医生参与）、35 个 benchmark（17 旧 + 18 新）；发现模型在「临床决策支持」（0.56—0.72）与「行政与工作流」（0.53—0.63）上明显弱于「病历生成」（0.73—0.85）；其 **LLM-jury 自动评分与医生评分一致性 ICC=0.47，高于医生-医生一致性 0.43**（[arXiv:2505.23802](https://browse-export.arxiv.org/abs/2505.23802)）。
- **校准与幻觉**：GPT-4 的校准性显著优于 GPT-3.5（[arXiv:2303.13375](https://arxiv.org/abs/2303.13375)）；CXR-RePaiR 系列通过肺部分割 + CLIP 检索把幻觉降低约 15%（综述表 1）。
- **公平性/不确定性**：本次未定位到可引用的代表论文，标注**未确认**。

**评估**：这是**方法论门槛最低、最不依赖算力与数据**的一节。HealthBench 的核心创新是「rubric 而非标准答案」，MedHELM 的核心创新是「任务分类法 + LLM 评审」，两者都不需要新模型。空位在于：**中文语境、特定专科、特定失效模式（如数值推理、单位换算、指南时效性）的细粒度评估**。

---

## 8. 没有临床合作方的团队，最现实的三条路

以下三条均由上文事实推出，按「证据强度 × 进入难度」排序。

### 路线 A：用「公开文献二次加工」造窄口径基准（首选）

**事实依据**：DiagnosisArena 的数据来源是**已发表的期刊病例报告**，不是 EHR、不是医院内部数据，却做出 ACL 2026 Findings 级工作，并把 o3 打到 51.12%（[arXiv:2505.14107](https://arxiv.org/abs/2505.14107)）。GMAI-MMBench 的数据来源是 **284 个公开数据集**，被 NeurIPS 2024 D&B 接收（[arXiv:2408.03361](https://arxiv.org/abs/2408.03361)）。

**理由**：这条路完全不触碰受控数据、不需要临床签字、不需要大算力（评测只需 API 或小模型推理），唯一成本是数据清洗与专家/规则校验。**风险也明确**：通用型基准已密集出现（HealthBench、MedHELM、GMAI-MMBench、DiagnosisArena 均在 2024—2026 落地），必须选「细到别人不愿做」的切口——例如中文病例报告、单一专科（如儿科/急诊）、或单一能力维度（数值与单位推理）。

### 路线 B：站在「指标不标准化」这个公开缺口上做评测与可解释性

**事实依据**：报告生成系统综述的结论原文是「still unable to consistently produce high-quality reports」，且把「缺乏能反映临床相关性与实用性的标准化评估指标」列为首要待改进项；RadCliQ 之所以被提出，正是因为它需要把 BLEU、BERTScore、CheXbert、RadGraph 四个互不一致的指标融合（[PMC13045517](https://pmc.ncbi.nlm.nih.gov/articles/PMC13045517/)）。同时该综述显示 14 项研究中 11 项只用胸片、主要只用 MIMIC-CXR。

**理由**：团队已有胸部 X 光多标签分类积累，能直接复用 CheXbert/RadGraph 的标签体系与推理脚本，不需要训练新模型。**制约**：MIMIC-CXR 同样是 Credentialed Access 且页面显示区域限制（[PhysioNet MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.1.0/)），所以只能落在「公开替代数据集 + 指标分析」，无法复现大厂的全量训练。因此这条路的天花板是**评测/分析型论文**，不是刷 SOTA。

### 路线 C：在公开模拟环境里做医学 Agent 的失败模式分析

**事实依据**：MedAgentBench 环境是 FHIR 兼容的**模拟**环境、100 个虚拟患者、代码公开，最强模型仅 69.67%，作者自述 unsaturated（[arXiv:2501.14654](https://arxiv.org/abs/2501.14654)）；MedHELM 发现「临床决策支持」是模型最弱的一类任务（0.56—0.72）（[arXiv:2505.23802](https://browse-export.arxiv.org/abs/2505.23802)）；MedGemma 显示 4B—27B 开源模型已具备可用工具调用能力，agentic 评测提升 10.8%（[arXiv:2507.05201](https://arxiv.org/pdf/2507.05201)）。

**理由**：不需要真实 EHR、不需要临床合作方、不需要训练基座模型；「有 GPU」恰好对应「本地跑 27B 级开源模型做多轮工具调用实验」。69.67% 与 100% 之间的 30 个百分点是可被系统归类的错误（工具参数错、多步规划断、时间/单位换算错），这类分析型工作对算力要求低、对洞察要求高。**风险**：API 多轮调用成本随实验规模线性增长，需要提前估算预算；同时 MedAgentBench v2 已在迭代，需确认版本与指标口径（v2 具体数字本次**未确认**）。

---

## 9. 未确认事项（不编造）

1. VQA-RAD / SLAKE / PathVQA 各数据集**当前具体 SOTA 数值**——未取到原始表格。
2. **MedAgentBench v2** 的任务规模与成功率——仅见 PubMed 条目，未取到全文。
3. PhysioNet「Data is not available in your region」的**精确适用范围**（是否覆盖全部中国大陆用户、是否可申诉）——仅观察到页面提示。
4. 医学 LLM **公平性/不确定性**方向的代表性论文与指标——本轮检索未定位到可引用来源。
5. Med-PaLM 在 Nature 正式版中的 MedQA 数值（本报告统一采用 arXiv 摘要口径 67.2%）。
6. JAMIA 2025 临床预测对比研究的**具体效应量**——仅取到标题与卷期页码。

---

## 附：核心链接清单

- Med-PaLM 2 / Med-PaLM 系：<https://arxiv.org/abs/2305.09617>
- GPT-4 医学能力：<https://arxiv.org/abs/2303.13375>
- 报告生成系统综述（含 14 项工作指标表）：<https://pmc.ncbi.nlm.nih.gov/articles/PMC13045517/>
- DiagnosisArena：<https://arxiv.org/abs/2505.14107>
- MedAgentBench：<https://arxiv.org/abs/2501.14654>
- HealthBench：<https://arxiv.org/abs/2505.08775>
- MedHELM：<https://browse-export.arxiv.org/abs/2505.23802>
- GMAI-MMBench：<https://arxiv.org/abs/2408.03361>
- MedGemma：<https://arxiv.org/pdf/2507.05201>
- MIMIC-IV 访问政策：<https://physionet.org/content/mimiciv/3.1/>
- MIMIC-CXR 访问政策：<https://physionet.org/content/mimic-cxr/2.1.0/>
