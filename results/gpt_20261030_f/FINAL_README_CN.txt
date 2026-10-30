2026-10-30 Round F 最终交接（本文件为本轮最终入口）

本轮唯一推荐线上探索候选：17号。没有代为提交；已知线上最高仍77.71，用户确认没有新回分。未证实78，更未证实82。15/16继续HOLD。
首选推理包：DEPLOY_ROUND_F_17_pool20_c1_FAST.zip
相同CSV：candidates/17_pool20_c1/submission.csv
CSV SHA256：4ef5f49be323f2d9aea34a7f714f57a862dee64eb43cb7a788fa12d3b0dbccb9
最终提交清单包：SUBMISSION_FOCUSED_ROUND_F_FINAL_20261030.zip
完整证据包：HANDOVER_CODEX_20261030_ROUND_F.zip
原版无FAST后缀推理包保留审计用途，不是本轮首选执行版本。最终Git提交号见证据ZIP内MANIFEST_SHA256.json。

核心成绩（全部study级macro-AUC）
历史w02门卫锚点仍0.821252588854024；旧w01的0.8223656不用于本轮比较。
同一RTX5090、FP16、batch1复评：原七成员 0.821223315831；17号 0.824622374320；完整增益 +0.003399058489。
c1：0.75129741 → 0.77205589；c8：0.73062378 → 0.73418822。
患者配对bootstrap区间 [-0.0015683085339202668, 0.00887721305674543] 仍跨零，而且官方valid被历史选择反复使用。不能把本地+.003399换算成线上必涨.34分，也不能提供可靠的破78概率。
建议只用一次名额试17号并等待回分；不要同时提交15/16或把同一CSV的不同推理包算成不同候选。

方案和验证
恢复既有fuse20全量成员表；c1固定k02=1/2、k01=t02=v02=1/6，其余九类保持该历史表。成员g04/i04/k01/k02/m01/t02/v02/w02；排除q01/q02。
w02矩阵权重按输出通道int8存储、加载时还原，其他Conv/Linear以FP16存储、归一化保留精度。未使用测试统计或任何校准数据。存储压缩使保留k01并加入k02成为可能。
量化后完整macro相对未量化仅差约-0.00000547。首选执行代码提前把Conv/Linear放为GPU FP16，共享相同归一化输入，CPU线程设为1。
八个成员在完整valid上的预测逐位一致，融合结果逐位一致；2218原图→1414study→14140行CSV逐字节一致，最大误差0。
原版和首选包模型权重、candidate.json、提交CSV保持同一SHA；仅执行代码不同。predict.py与cost.py共用infer_shared。
channels-last最终判定：速度无收益（FAST对照134.767ms，布局版135.141ms），在性能门槛退出；未运行完整valid或生成新CSV，保留FAST包。参考 https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html ，文献/文档不能代替项目实测。
最终57项回归全部通过；源码均在tests/并git ls-files确认。CSV Git索引与磁盘字节一致，CRLF/六位小数保持原样。

部署约束
首选完整部署ZIP解压实际 471709197 字节（471.709 MB），低于500000000。
首选RTX5090实测平均 136.851 ms，batch1，5张预热、100张、3轮，读原图至写预测文件。实际T4未测。
当前实测仍超过100ms目标，不能称延迟合规。原版RTX5090为168.443ms；FAST的配对原版170.160ms、FAST136.851ms。不要把RTX5090计时冒充T4或推断决赛免测。
来源证据见source_provenance.json。六个成员metrics确认30344图片；t02/v02原目录缺原始训练日志，checkpoint的valid_official=true与全量路径一致，此限制如实保留。

工作交接
共享仓库git@github-cxr:lin612320/cxr-multilabel.git，分支results/gpt-20261029-a。
结果目录/home/scc/pb24010438/projects/cxr-multilabel/results/gpt_20261030_f。
运行器/home/scc/pb24010438/projects/cxr-venv/bin/python；训练/评估均Slurm，gpu1/cpu4/mem16G。没有占用第二GPU，没有在登录节点训练。
本轮新增训练机制（参数平均、冻结特征头）的正负结果在analysis.json、EXPERIENCE_CONSOLIDATED_CN.txt。没有把单模OOF增益冒充完整七成员增益；联合特征头OOF负，已关闭。
调度与未确诊复现进程问题保留在job_audit.json和日志。原17验证后独立原图作业恢复成功；不冒称已定位系统故障根因。
用户l2_paths.env的原修改SHA保持不变；原77.71的submit/code/utils.py逐类表未覆盖。不要直接运行原submit/predict.py来代替17号独立包。
所有本轮计算在17:35保护截止前结束；18:00为交付期限。未来重跑必须重新设置已过期的截止保护。
