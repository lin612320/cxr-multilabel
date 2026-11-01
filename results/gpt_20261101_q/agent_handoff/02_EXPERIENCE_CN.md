# 对推进比赛最有用的经验与反证

## 模型不只看单模分数，要看替换后的完整生产融合

原表是先各成员study内图像概率平均，再逐类固定成员概率等权平均。训练配置agg=max不能直接覆盖生产逻辑。七成员/固定终点依次：g04 DenseNet201 epoch4，i05 EfficientNetV2-S epoch6，k01 ConvNeXt-tiny epoch7，k04 ConvNeXt-small epoch7，m02 SSL ConvNeXt-tiny epoch5，t02 EfficientNetV2-S epoch6，w02 ConvNeXt-base epoch6。fixed endpoint不是best.pth。

每类表：c1[k01,t02,w02]；c2[g04,i05]；c3[g04,k01,k04]；c4[k04,t02,w02]；c5[g04,k01,m02,w02]；c6[k04,m02,t02,w02]；c7[g04,m02,w02]；c8[i05,k04,m02,t02]；c9[g04,w02]；c10[g04,k01,w02]。实际权威文件`ops/perclass_w02.json`及包model/candidate.json，不凭文档手工重建覆盖。

w02覆盖7类，g04覆盖6类；k04只覆盖4类。很多O/P实验选择k04是速度/无BN便利，不证明其它成员同样无改进空间。预测系数权重不是AUC梯度，不能线性外推。原生重训本身也可能破坏互补性，所以需同配方新control和原生产两条比较。

## OOF与生产反转已经出现，不能再把OOF正面当上线保证

M3 uniform OOF约+.004261，全量officialvalid约-.005384，线上18号77.47；M4 half OOF约+.003244，全量约-.001599，线上20号77.69。N1/N2统一归一化/FP32/cache/raw/batch后反转仍在；int8作用约+.0000492，不足解释它。

训练子集、实际成功更新曝光、成员与终点选择仍混杂。O3固定更新预算迁移也为负，但这不证明“更多数据有害”。旧H按batch重建步数不等于真实非零LR成功optimizer步。新的训练应记录尝试/成功/AMPskip及跳步位置；同尝试数不保证LR有效曝光一致。

Q改用少量固定机制先全30344、同设备原7/新control/候选完整officialvalid，方向好再补完整患者OOF。这样更早排除生产反转，但officialvalid也被反复使用，仍是探索。不要声称独立检验或对筛选偏差已校正。CI跨零、EQ反向必须如实呈现；不把排序第一说成证明成功。

## 审计要匹配数据、RNG、初始化与推理口径

patient split交集0、train-only统计、图数/访问量、initial/order、source/config/pred/ckpt SHA需同时保存。原H与N2基线应逐元素复现，不能只比较AUC近似相同。设置hook不耗RNG不等于候选训练轨迹相同：数值变化会改变梯度/AMP跳步；O5关随机深度还取消mask抽样。

模型state_dict不变、eval恒等、关闭机制forward/梯度/optimizer/RNG严格恒等是有意义的机制测试；只做一个有限loss不够。真实GradScaler inf跳步也应验证。GPU实际batch32/320 smoke与正式训练循环保持一致。

O5原smoke逐参数finite检查造成GPU到CPU同步，把约.055秒/正常步错算成2.3秒/步，触发522分钟假估时。只修smoke计时，保留三步诊断，另5步预热+两组10步正常循环取较慢组；不要为跑作业直接放宽时间门槛。首次AdamW初始化也不能混进稳定态步时。

O1初次漏必需--data-split，模型/数据/优化前即失败；保留失败回执后仅修接口唯一重试。不要把执行失败当机制负结果，不覆盖半成品，不盲目重提。

## 部署经验和实际风险

十进制500000000字节不是500MiB。原七FP16总507203589字节，旧479.11“MB合规”说法过时。训练ckpt字节不等于部署总文件；配置、缓存engine等也须按实际规则口径算。Q两包真实总解压约421.18MB通过体积检查。

w02逐输出通道int8仅储存压缩，解量化后推理。应分别核对full→raw、FP16→packed、round6dp；排序ties可能在6dp后改变，不能只审未舍入AUC。CSV需要结构唯一性/固定顺序/有限值，以及独立入口实际raw输出字节相同，而不只是从缓存拷贝。

旧七CUDA Graph在固定shape/batch1/raw预处理/逐类表上全部1422图logits/prob/study/fusion/CSV/RNG精确一致，5090约110.79→63.58ms；是运行时改进证据，不是新的准确率候选。新w02权重尚未做同样验证，不能直接继承速度或移植未经测的代码进已发布包。graph冷启动capture约8.38秒，需和热态计时分开。

5090/A100快不证明T4<=100ms；当前两包5090原runtime106.42/111.33ms，本身有正式测速风险。官方100–150ms再测通道属于实现优化，不是借机改权重/排序。接手应优先补实际T4证据。

## 历史和文献排雷

MIL/study_equal、SupCon/Jaccard、冻结头预热、LLRD、MixStyle、R-Drop、pos_weight→1、BCE/GCE、Lookahead、AUC、标签图、空间头、SAM、权重汤、BN策略、pixelMixup等已有记录。先git grep文本和协议，再认为是“新方向”；检索-I避免二进制误命中。训练过的固定机制负面不靠扫强度/层/LR重新命名。

不简单叠加多个小正/负机制：AUC不线性，互补性会变；Q LS+Lion实际更差。只有各自完整生产证据支持、事先固定组合和配对对照，才值得新实验。

论文仅支持机制假设。ZLPR/FZLPR/DB-focal/DR loss/投影对抗/学习标签质量均有领域、全零标签、正例稀疏、采样或真实标注来源问题；具体主文/官方实现链接和未优先理由在Q_DIRECTION_LEDGER_CN。不要用热门论文名称代替本项目证据。

2026-10-27正式补充允许仅官方TRAIN图像SSL；m02已有TRAIN-only源码与日志支持。不要仅按10-23原规则或模型名字判违规，也不要隐瞒SSL：声明ImageNet→官方TRAIN自监督→官方TRAIN监督。外部医学数据和test参与训练仍不允许。此次未重新建完整旧SSL大权重逐字节来源链，边界见Q_RULES_SSL_CLARIFICATION_CN。
