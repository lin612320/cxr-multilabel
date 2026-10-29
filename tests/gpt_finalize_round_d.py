"""Archive auditable Round D evidence, preserving large weights on 107."""
import sys,json,hashlib,subprocess,zipfile,re
from pathlib import Path
from datetime import datetime
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_d'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def paths():
    ps=[p for p in O.rglob('*') if p.is_file() and p.suffix in ['.json','.jsonl','.txt','.log','.csv','.npz','.py'] and p.stat().st_size<=5000000 and p.name not in ['delivery_paths.json','MANIFEST_SHA256.json'] and '__pycache__' not in p.parts]
    return sorted(set(ps+[R/'.gitattributes']+list((R/'tests').glob('gpt*.py'))+list((R/'tests').glob('gpt*_20261029.json'))+[R/'tests'/n for n in ['test_gate_1124a.py','test_label_caliber.py','test_submit_perclass.py']]))
if '--pack' in sys.argv:
    ps=paths(); manifest=dict(created=datetime.now().astimezone().isoformat(),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),files=[dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p)) for p in ps]); dest=O/'HANDOVER_CODEX_20261029_ROUND_D.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in ps: z.write(p,str(p.relative_to(R)))
        z.writestr('MANIFEST_SHA256.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    print('PACKED',dest,dest.stat().st_size,sha(dest),len(ps)); raise SystemExit(0)
assert sha(R/'experiments/batch_20261019_a/l2_paths.env')=='673fdff64ae2f4ae62033a5b7d027d450fb079964e2928171e5a9b85e3282a15'
for n in ['gate_final.log','labels_final.log','submit_final.log']: assert '[OK]' in (O/'logs'/n).read_text()
jobs=set(['120649','120659','120668','120672','120678','120683','120707'])
if (O/'job_ids.json').exists(): jobs.update(json.load(open(O/'job_ids.json')))
for p in (O/'logs').glob('*.log'):
    m=re.search(r'-(\d+)\.log$',p.name)
    if m: jobs.add(m.group(1))
queue=subprocess.check_output(['squeue','-h','-u','pb24010438','-o','%i %T %j'],text=True); assert not any(line.split()[0] in jobs for line in queue.splitlines() if line.strip()),queue
(O/'final_queue.txt').write_text(queue or 'No active jobs for user at final audit.\n'); (O/'job_accounting.txt').write_text(subprocess.check_output(['sacct','--starttime=2026-10-29T00:00:00','--endtime=2026-10-31T00:00:00','-j',','.join(sorted(jobs)),'--format=JobID,JobName,State,Elapsed,ExitCode,AllocTRES%90','--parsable2'],text=True))
head='''2026-10-29/30 Round D 交接

线上：仍只确认历史最高77.71；本轮未提交比赛，未确认78或82。不要把valid/OOF小数换算为线上分数。比赛提交仍由队长执行，不需要用户逐阶段转述。
固定基线：w02 valid macro=.821252588854024；.8223656属于旧w01。q01/q02均未参与候选；cv_gain未用于门槛。
本轮依次完成/记录全网络AUC与同预算BCE、仅恢复原训练BN统计量的消融、原图局部细节与低清裁剪对照。是否完成以各比较JSON的complete_oof和job_accounting为准。
全网络20190298参数全部可训练；三折真正患者隔离、固定epoch06热启动、各3轮同学习率/同批次/同随机序列。全量30344图18513study断言；网络梯度及权重变化已记录。AUC是归一化population-v1加AdamW/辅助变量projected GDA，不是官方PESG复现。实验失败不能概括为所有AUC优化无效。
BN消融只将running_mean/running_var/num_batches_tracked恢复为各自训练骨干的原值，没有重新拟合、更没有使用test统计量。这是观察到下降后的探索性跟进。
局部细节：同一EffV2S共享全局和左右两个局部视图，局部残差头零初始化，仅增加25600参数；固定BN统计量，两轮、全骨干可训练。raw从原JPEG裁剪，low从320缓存裁剪，其他设置相同。原图缓存有抽样global逐像素一致性与native/low差异检查。模型多了前向视图，真实T4延迟未测。
所有OOF折都固定终轮，没有按heldout挑epoch。pooled分数可能受到跨折标定差异影响，同时看逐折配对；当前方向筛选有探索性，不把重复验证当完全独立证据。
固定候选形式：在5号k02专家表中替换i05；或0.8融合+0.2新模型全类混合。两者在结果前登记，不是网格搜索最佳混合。5号与77.71存在c1/c3/c5/c10旧差异，不把其增益归因本轮。具体交付与推荐看DECISIONS_CN.txt及各manifest；HOLD不进入推荐提交队列。
部署脚本tests/gpt_d_export.py与gpt_d_predict_raw.py。每份交付独立code/model目录，predict.py即实际入口；以manifest的raw_reproduction确认原图再现，不把仅缓存输出称为已交付。精确模型+配置字节须<=500000000，未证明T4<=100ms。CSV为CRLF、14140行、1414study×10，类别数字1..10、6位小数；SHA见manifest，勿Excel重存。
原77.71 submit/code成员表保持；改动前后57项回归日志在logs/，包含test_submit_perclass。新增可执行脚本全部tests/并git ls-files核实。共享私有仓库git@github-cxr:lin612320/cxr-multilabel.git，分支results/gpt-20261029-a。
资源：gpu1/cpu4/mem16G，训练均sbatch。anode21和22启动即signal53，0秒，无Python日志；排除后anode23正常，CPU缓存anode16。失败日志保留。绝对计算截止2026-10-30 00:45 +08:00，用户截止01:00；重跑需显式更新过期保护，不能直接复制旧截止。
保留原l2_paths.env未提交修改及其他实验，未清理他人文件。大权重/原图缓存留107，轻包逐文件SHA在MANIFEST_SHA256.json。
资料：LibAUC https://docs.libauc.org/api/libauc.losses.html ; Deep AUC https://arxiv.org/abs/2012.03173 。没有引入外部医学预训练/教师/分割器，也没有测试集拟合。
'''
text=head+'\n生成时间：'+datetime.now().astimezone().isoformat()+'\n'
for family in ['fullnetwork','bn_reset','detail','detail_global_only']:
    p=O/(family+'_comparison.json')
    if p.exists(): text+='\n'+family+'完整比较：\n'+json.dumps(json.load(open(p)),ensure_ascii=False,indent=2)+'\n'
if (O/'DECISIONS_CN.txt').exists(): text+='\n最终决策：\n'+(O/'DECISIONS_CN.txt').read_text()
(O/'HANDOVER_ROUND_D_CN.txt').write_text(text,encoding='utf-8'); (O/'large_artifacts_inventory.json').write_text(json.dumps([dict(path=str(p.relative_to(R)),bytes=p.stat().st_size) for p in O.rglob('*') if p.is_file() and p.stat().st_size>5000000 and p.suffix!='.zip'],indent=2)); ps=paths(); (O/'delivery_paths.json').write_text(json.dumps([str(p.relative_to(R)) for p in ps],indent=2)); print('PREPARED',len(ps),sum(p.stat().st_size for p in ps))
