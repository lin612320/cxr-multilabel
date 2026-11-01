# 测试、执行和证据等级

以下历史PASS来源于实际回执/日志/JSON，不表示这次资料交接重新跑了GPU。

| 项目 | 已执行验证 | 未执行部分 |
|---|---|---|
| Q四臂full125623 | 7项真实tensor测试，四臂batch32/320 GPU smoke；完整4训练与原7同设备N2逐元素再现，初始化/顺序/患者/实际AMP更新审计 | Q机制OOF未准入，无OOF训练 |
| Q旧7runtime125646 | 1422 raw logits/prob/study/fusion、CSV、RNG bitwise；valid固定105图warm/100×3测速 | 两个新w02权重runtime派生没运行，T4没测 |
| Q3逆映射125666 | 7纯测试；source/config/checkpoint审计，原full/H融合精确再现；全量+完整三折，28成员rank/AUC恒等 | 负面不做Q3 deployment |
| Q125679/125689交付 | raw/packed/6dp比较；14140行结构；独立子进程原图CSV字节同；实际文件体积；ZIP全entry CRC/SHA；两候选预测确实不同 | 没有线上回分，不证明T4 |
| Q4 full125695 | 6 pure+8 Torch测试和真实batch32GPU smoke PASS；训练10.65163分钟，完整评价12.10630分钟；原/control逐元素同、initial/order同、source与mask审计 | full负，不做OOF/原图生产/CSV |
| Q4 OOF准备 | 8 pure policy+static与H配置审阅；固定p0fold0 identity再3候选完整fold | 0正式OOF run，历史截止18:30；不因代码存在就重跑负面Q4 |
| Q4单包交付准备 | 7 pure policy/static+两次审阅 | 0prepare-valid/release |
| Q4单包Graph准备 | 7 pure policy/static+两次只读审阅 | 0GPU/0CSV/0速度证据 |
| 两父Graph准备 | 9 pure policy+独立审阅，真实parent review已建立 | 0派生作业；review不是完成 |

Q4 mask独立CUDA RNG，setup不改state/RNG，关闭forward/grad/update可等价，eval恒等；smoke .077973775秒/步、峰9800869888B仅执行证据。O4 PCGrad6单测+双反向实际smoke；P1 6测试+smoke；P2/P3/P4各7测试+smoke；O5修复后4测试+smoke；详细记录见各原轮source/测试log，不能将新套件数量混入历史。

这次交接本身额外做：全部新增Python AST静态检查、Q4 OOF与单包runtime纯policy测试、manifest逐文件SHA、JSON加载、受保护源未改、git ls-files及push一致性。确切本次检查输出由HANDOFF_VALIDATION.json记录；不是新实验收益。

N/O/P部分checkpointSHA是在训练完成runner计算，后续metadata审阅未再读大checkpoint；Q生产/交付按自己的proof重读绑定源。不可将本交接文件索引哈希描述成所有大checkpoint再次审阅。
