# 队长代理接手入口：截至 2026-11-01 Round Q 收尾

本文件是最新接手入口，优先于旧 HANDOVER_GPT 中过时的“尚未尝试”和部署体积结论。目标仍未达成：最后已知线上最好 **77.71**。本次只交接资料和代码，不授权重开训练、自动化或代队长提交。

## 先读顺序

1. [最终状态及实验表](results/gpt_20261101_q/agent_handoff/01_RESULTS_CN.md)
2. [经验、反证与方法改进](results/gpt_20261101_q/agent_handoff/02_EXPERIENCE_CN.md)
3. [环境、文件定位和复现](results/gpt_20261101_q/agent_handoff/03_RUNBOOK_CN.md)
4. [测试与执行状态](results/gpt_20261101_q/agent_handoff/04_TEST_STATUS_CN.md)
5. [接手优先级与未完成项](results/gpt_20261101_q/agent_handoff/05_NEXT_STEPS_CN.md)
6. `results/gpt_20261101_q/agent_handoff/SOURCE_EVIDENCE_INDEX.json`：按路径和SHA检索N/O/P/Q原始结果、日志、协议、代码。`LARGE_ARTIFACTS.json`定位107大文件；`LOCAL_IMPORT_MANIFEST.json`核验新增交接文件。

## 可交付的两份真实候选

首选 `q_prior_ls`；备选 `q_control_backup`。两CSV和完整模型包已经真实生成、原图独立复现和本地SHA/CRC核验。它们是**弱证据探索候选**，不是两种已成功提分的新机制。患者区间均跨零、等患者增量略负，尚未证明突破77.71；T4<=100ms未验证。

CSV及小型审计副本在 `results/gpt_20261101_q/agent_handoff/candidates/`。完整内层模型包在107的 `results/gpt_20261101_q/deploy_v1/DEPLOY_q_prior_ls.zip` 和 `DEPLOY_q_control_backup.zip`；大权重不进Git，位置、大小、SHA入库。外层队长交接包在用户电脑 `D:/Matchs/ncccu/gpt_delivery_20261101_q/CAPTAIN_HANDOFF_20261101_Q_FINAL.zip`，775452809字节，SHA256 `80e0d751b3d369274475b2bb783a87c434fec85319ff123ac111d1478e818b50`。外层是两模型交接容器，不应当作单个比赛提交包。

## 已停止的状态

用户因额度不足要求提前结束。17:44:44真实队列为空；最后125695头Dropout完整结果为负，未继续OOF/部署。`round-q-20`已实际PAUSED并本地核验，聊天保留。旧round-l-18已结束删除。不要依据旧心跳重提作业；各runner的旧绝对截止日期已经属于历史，不能不审阅就改日期强跑。

最后实验收尾提交 `fd19699df2893c7af203ffd0c0e5fa42eae60256`；这次资料交接提交位于其后，具体以该文件所属HEAD和远端ref为准。仓库 `lin612320/cxr-multilabel`，分支 `results/gpt-20261029-a`。
