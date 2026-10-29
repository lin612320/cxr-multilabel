"""Round-B handoff, bounded artifacts, hashes and source revision."""
import json,csv,subprocess,zipfile,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_b'
def read(p): return json.load(open(O/p))
epoch=read('epochs/summary.json'); spatial=read('spatial/summary.json'); branch=read('branch/summary.json'); dep=read('deployment/manifest.json'); candidates=read('spatial_candidates/summary.json'); old=read('candidate_1122a/manifest.json')
assert dep['status'].startswith('PASS:'),dep['status']
with (O/'epoch_member_class_auc.csv').open('w',newline='') as f:
    wr=csv.writer(f); wr.writerow(['member','epoch','macro']+['c'+str(j+1) for j in range(10)]+['i05_replacement_macro'])
    for row in epoch['rows']: wr.writerow([row['member'],row['epoch'],row['macro']]+row['per_class_auc']+[row['i05_global_replacement_macro']])
text=f'''2026-10-29 Codex 第二轮交接（接续第一轮 FINAL_HANDOVER_CN.txt）

当前线上最高仍只确认 77.71。本轮没有比赛账户提交，没有新线上成绩。
共享分支：results/gpt-20261029-a。ZIP 内 SOURCE_COMMIT.txt 为打包时提交号。
原交付 submit/ 代码与旧最高分 CSV 未覆盖。原 l2_paths.env 脏改动 SHA256 保持 673fdff64ae2f4ae62033a5b7d027d450fb079964e2928171e5a9b85e3282a15。
57 项回归在本轮实验前全通过，日志为 logs/gate.log、labels.log、submit.log。
所有执行脚本放 tests/ 并 git ls-files 核验。算力作业均单 A100 / 4 CPU / 16G / <=1小时。

1. 逐轮权重筛选
预先限定 i04、i05、i08 各6轮，共18份；全量30344图、859 valid study。
完整每成员每轮每类 AUC：epoch_member_class_auc.csv。
c8 最好仍为 i04 epoch05 = 0.7316597841，没有发现大幅强于当前融合的隐藏检查点。
i08 epoch06 c1=0.7665918164，优于其 macro 最优的epoch05(0.7612275449)，略低于上一轮k02专家0.7669660679。
没有为这轮筛选追加大量近似CSV，避免占用每日两次验证名额。q01/q02未参与。
t02保留8个epoch，但原目录缺metrics.json/train.log，本次18轮筛选未纳入。不能把缺失元数据写成已从文件验证全量。

2. c8空间查询头（主新方向）
原i05骨干及分类头冻结，使用全局池化前4x4空间特征，训练1280参数查询向量。
alpha=0.5，query零初始化，L2在[0.01,0.001]中按训练集患者分组留出选择，固定6轮后全量重拟合。
30344图/18513 study，官方valid不用于本头选正则/早停；但原骨干和成员表曾用valid选过，不能称独立OOF。
零初始化最大差{spatial['identity_max_abs']:.9g}，i05原始输出复现最大差{spatial['member_reproduction_max_abs']:.9g}。
替换i05的c8贡献后：c8 0.7306744911 -> {spatial['replacement_c8']:.10f}；macro {spatial['replacement_macro']:.10f}。
其余九类逐值不变。推理另行复现最大差{candidates[0]['valid_inference_max_abs']:.9g}。
患者配对bootstrap c8增益95%区间 {candidates[0]['c8_subject_bootstrap_delta_ci95']}，跨零；未校正模型搜索，不能承诺线上涨分。

3. c8独立末层分支（已做完的扩展）
冻结原骨干/BN/其他九类，只额外训练最终卷积及query，共{branch['parameters']}参数。
训练集分组选择anchor正则[0.1,0.01]，固定6轮全量重拟合；与独立OOF的区别同上。
c8={branch['replacement_c8']:.10f}，macro={branch['replacement_macro']:.10f}，与小头近似，没有明显额外收益。
模型/缓存留在 branch/；暂不额外制造一份近似提交。它不是大幅提分失败后隐藏的实验，完整日志和summary均保留。

4. 三份新增/补全提交件（原1—6号身份不变）
7：candidate_1122a/submission.csv，SHA256 {old['csv_sha256']}。
它是历史重新搜索成员表，和已经77.68的固定m02->m01不是同一份。LF原件SHA为{old['source_lf_sha256']}。
本地macro={old['macro']:.10f}，相对真实w02增益{old['delta_vs_current_w02']:.10f}；原报告写的gain_full用了旧基线，不能照搬。
原报告cv_gain={old['original_report_cv_gain']}，只作诊断，未用其作硬门槛。体积{old['fp16_total_bytes']}字节，超保守500000000字节界。
8：spatial_candidates/c8_spatial_only/submission.csv，SHA256 {candidates[0]['csv_sha256']}。
只改c8，保留作研究对照；继承原7模型保守十进制体积超限问题，容量口径解决前暂缓提交，不应误称最终合规包。
9：spatial_candidates/c1_k02_plus_c8_spatial/submission.csv，SHA256 {candidates[1]['csv_sha256']}。
与上一轮5号k02专家比只增加c8空间头；相对77.71改c1/c3/c5/c8/c10（c3/c5/c10变化来自移除k01以控制体积）。
macro={candidates[1]['macro']:.10f}，c1={candidates[1]['per_class_auc'][0]:.10f}，c8={candidates[1]['per_class_auc'][7]:.10f}。
新CSV均14140数据行/1414study/10类/6位小数/CRLF，原队长未提交状态需在实时账户确认，不能重复提交。
优先完成原1—4既定队列；新增的5与9可组成隔离c8影响的线上对照。不要把编号理解为本地AUC排名。

5. 9号可运行交付包与精度坑
服务器目录：{O/'deployment'}
实际必要模型+norm+成员表+空间头：{dep['total_model_bytes']}字节 = {dep['decimal_MB']:.6f} MB，低于500000000字节。
只把Conv/Linear权重存FP16，归一化/LayerScale保留FP32，运行CUDA autocast；不调用整个model.half()。
历史g04 valid缓存batch=64；用batch=32原权重也会产生0.00048828125差异。精度对照确认同batch原/紧凑权重逐值一致，64与旧缓存逐值一致。
test七个成员均batch=32，与历史test缓存逐值一致；原图按Study_id、Dicom_id排序。固定half logits sigmoid、study mean转float32再float64融合。
完整原始test图片推理复现：{json.dumps(dep['raw'],ensure_ascii=False)}
运行命令（须sbatch，登录节点无GPU）：
~/projects/cxr-venv/bin/python results/gpt_20261029_b/deployment/code/spatial_predict.py --data-root ~/projects/cxr-data/extracted --model-dir results/gpt_20261029_b/deployment/model --out results/gpt_20261029_b/deployment/recheck.csv --expected-csv results/gpt_20261029_b/spatial_candidates/c1_k02_plus_c8_spatial/submission.csv
重建权重/复核用 tests/gpt_build_spatial_deploy.py。7份大权重留在107，不塞进Git/轻量交接ZIP。
实际T4延迟没有测试，A100数值复现不等于T4<=100ms合规；不可沿用“历史提交有效所以不用管延迟”的推断。

6. 下一步
需要线上成绩才能辨别哪些变化有效。记录提交时间、CSV SHA256、在线分数、是否采用；低分不覆盖最高分。
如果9优于5，再考虑围绕空间注意力做独立种子/训练患者分组检验；目前不扩大同类超参搜索来刷官方valid。
不要重复已关闭的Graph/全局特征头/全局专项微调；第一轮交接列有全部负结果。
无测试集训练、伪标签、统计拟合或调参。所有新头只用官方train标签训练。
'''
(O/'HANDOVER_ROUND_B_CN.txt').write_text(text,encoding='utf-8')
print('HANDOVER_READY',flush=True)
