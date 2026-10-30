"""Final human handover and one-CSV queue, preserving all earlier evidence."""
import os,sys,json,csv,hashlib,subprocess,zipfile,math
from pathlib import Path
from datetime import datetime
R=Path(__file__).resolve().parents[1];O=R/'results/gpt_20261030_f';S=O/'candidates/17_pool20_c1'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def run(a):return subprocess.check_output(a,cwd=R,text=True)

assert sha(R/'experiments/batch_20261019_a/l2_paths.env')=='673fdff64ae2f4ae62033a5b7d027d450fb079964e2928171e5a9b85e3282a15'
queue=run(['squeue','-h','-u','pb24010438','-o','%i %T %j']);assert not any(k in queue for k in ['gpt_f_','roundF_audit']),queue
(O/'final_queue.txt').write_text(datetime.now().astimezone().isoformat()+'\n'+(queue or 'No user jobs active except this CPU closeout if listed.\n'))
choice=json.load(open(O/'selected_delivery.json'));mapping={'DEPLOY_ROUND_F_17_pool20_c1_FAST.zip':('runtime_fast_manifest.json','17_pool20_c1_fast'),'DEPLOY_ROUND_F_17_pool20_c1_CHANNELS_LAST.zip':('runtime_channels_last_manifest.json','17_pool20_c1_channels_last')}
manifest_name,label=mapping[choice['deployment_file']];report=json.load(open(O/manifest_name));D=O/'deployment'/label
assert report['raw_reproduction']['byte_identical'] and report['valid_bitwise_audit']['fusion_identical']
assert all(v['bit_identical'] for v in report['valid_bitwise_audit']['members'].values())
assert sha(O/choice['deployment_file'])==choice['sha256'] and choice['uncompressed_bytes']<=500000000
for f in report['files']:assert sha(D/f['path'])==f['sha256'],f['path']
csv_sha=sha(S/'submission.csv');assert csv_sha==choice['csv_sha256']=='4ef5f49be323f2d9aea34a7f714f57a862dee64eb43cb7a788fa12d3b0dbccb9'
rows=list(csv.DictReader((S/'submission.csv').open(newline='')));assert len(rows)==14140 and len({r['Study_id'] for r in rows})==1414
assert (S/'submission.csv').read_bytes().count(b'\r\n')==14141 and all(math.isfinite(float(r['Probability'])) and 0<=float(r['Probability'])<=1 for r in rows)
for i in range(0,len(rows),10):assert [int(r['Predict_class']) for r in rows[i:i+10]]==list(range(1,11))
reg=[]
for name in ['test_gate_1124a.py','test_label_caliber.py','test_submit_perclass.py']:
    p=subprocess.run([sys.executable,str(R/'tests'/name)],cwd=R,text=True,capture_output=True);text=p.stdout+p.stderr;(O/'logs'/(name+'_closeout.log')).write_text(text)
    assert p.returncode==0 and '[OK]' in text;reg.append(dict(script=name,exit_code=0,checks=text.count('✅')))
assert sum(x['checks'] for x in reg)==57;save(O/'regression_closeout.json',dict(passed=True,checks=57,scripts=reg))
for p in (D/'code').glob('*.py'):compile(p.read_text(),str(p),'exec')
cfg=json.load(open(D/'model/candidate.json'));assert len(cfg['members'])==8 and not any(m['id'].startswith(('q01_','q02_')) for m in cfg['members'])
assert all(abs(math.fsum(ws)-1)<1e-12 for ws in cfg['weights'])
blob=subprocess.check_output(['git','show',':'+str((S/'submission.csv').relative_to(R))],cwd=R);assert blob==(S/'submission.csv').read_bytes()
save(O/'git_csv_byte_audit.json',dict(path=str((S/'submission.csv').relative_to(R)),sha256=csv_sha,git_index_identical=True,CRLF_lines=14141))
tracked=run(['git','ls-files','--','tests/gpt_f_*.py']);(O/'tracked_scripts.txt').write_text(tracked);assert 'tests/gpt_f_closeout.py' in tracked
layout='未完成或未采用'
jobs=json.load(open(O/'job_audit.json'))
if jobs.get('channels_last_cancelled_before_start'):layout='未执行；取消排队，优先完成已验证FAST版本的复现与交付'
p=O/'runtime_valid_bitwise_channels_last.json'
if p.exists():
    x=json.load(open(p));layout='逐位一致检查通过' if x['fusion_identical'] and all(v['bit_identical'] for v in x['members'].values()) else '预测未完全一致，已拒绝；不生成新提交候选'
elif (O/'runtime_timing_comparison_channels_last.json').exists():
    t=json.load(open(O/'runtime_timing_comparison_channels_last.json'))
    layout=f"速度无收益（FAST对照{t['original']['mean_ms']:.3f}ms，布局版{t['fast']['mean_ms']:.3f}ms），在性能门槛退出；未运行完整valid或生成新CSV，保留FAST包"
b=report['baseline_same_device'];c=report['candidate_same_device'];ms=report['latency']['mean_ms'];ci=report['patient_bootstrap']['macro_ci95']
head=f'''2026-10-30 Round F 最终交接（本文件为本轮最终入口）

本轮唯一推荐线上探索候选：17号。没有代为提交；已知线上最高仍77.71，用户确认没有新回分。未证实78，更未证实82。15/16继续HOLD。
首选推理包：{choice['deployment_file']}
相同CSV：candidates/17_pool20_c1/submission.csv
CSV SHA256：{csv_sha}
最终提交清单包：SUBMISSION_FOCUSED_ROUND_F_FINAL_20261030.zip
完整证据包：HANDOVER_CODEX_20261030_ROUND_F.zip
原版无FAST后缀推理包保留审计用途，不是本轮首选执行版本。最终Git提交号见证据ZIP内MANIFEST_SHA256.json。

核心成绩（全部study级macro-AUC）
历史w02门卫锚点仍0.821252588854024；旧w01的0.8223656不用于本轮比较。
同一RTX5090、FP16、batch1复评：原七成员 {b['macro']:.12f}；17号 {c['macro']:.12f}；完整增益 +{report['delta_macro']:.12f}。
c1：{b['per_class'][0]:.8f} → {c['per_class'][0]:.8f}；c8：{b['per_class'][7]:.8f} → {c['per_class'][7]:.8f}。
患者配对bootstrap区间 {ci} 仍跨零，而且官方valid被历史选择反复使用。不能把本地+.003399换算成线上必涨.34分，也不能提供可靠的破78概率。
建议只用一次名额试17号并等待回分；不要同时提交15/16或把同一CSV的不同推理包算成不同候选。

方案和验证
恢复既有fuse20全量成员表；c1固定k02=1/2、k01=t02=v02=1/6，其余九类保持该历史表。成员g04/i04/k01/k02/m01/t02/v02/w02；排除q01/q02。
w02矩阵权重按输出通道int8存储、加载时还原，其他Conv/Linear以FP16存储、归一化保留精度。未使用测试统计或任何校准数据。存储压缩使保留k01并加入k02成为可能。
量化后完整macro相对未量化仅差约-0.00000547。首选执行代码提前把Conv/Linear放为GPU FP16，共享相同归一化输入，CPU线程设为1。
八个成员在完整valid上的预测逐位一致，融合结果逐位一致；2218原图→1414study→14140行CSV逐字节一致，最大误差0。
原版和首选包模型权重、candidate.json、提交CSV保持同一SHA；仅执行代码不同。predict.py与cost.py共用infer_shared。
channels-last最终判定：{layout}。参考 https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html ，文献/文档不能代替项目实测。
最终57项回归全部通过；源码均在tests/并git ls-files确认。CSV Git索引与磁盘字节一致，CRLF/六位小数保持原样。

部署约束
首选完整部署ZIP解压实际 {choice['uncompressed_bytes']} 字节（{choice['uncompressed_bytes']/1e6:.3f} MB），低于500000000。
首选RTX5090实测平均 {ms:.3f} ms，batch1，5张预热、100张、3轮，读原图至写预测文件。实际T4未测。
{'当前实测仍超过100ms目标，不能称延迟合规。' if ms>100 else '这一GPU的实测低于100ms，但仍不能据此称T4合规。'}原版RTX5090为168.443ms；FAST的配对原版170.160ms、FAST136.851ms。不要把RTX5090计时冒充T4或推断决赛免测。
来源证据见source_provenance.json。六个成员metrics确认30344图片；t02/v02原目录缺原始训练日志，checkpoint的valid_official=true与全量路径一致，此限制如实保留。

工作交接
共享仓库git@github-cxr:lin612320/cxr-multilabel.git，分支results/gpt-20261029-a。
结果目录/home/scc/pb24010438/projects/cxr-multilabel/results/gpt_20261030_f。
运行器/home/scc/pb24010438/projects/cxr-venv/bin/python；训练/评估均Slurm，gpu1/cpu4/mem16G。没有占用第二GPU，没有在登录节点训练。
本轮新增训练机制（参数平均、冻结特征头）的正负结果在analysis.json、EXPERIENCE_CONSOLIDATED_CN.txt。没有把单模OOF增益冒充完整七成员增益；联合特征头OOF负，已关闭。
调度与未确诊复现进程问题保留在job_audit.json和日志。原17验证后独立原图作业恢复成功；不冒称已定位系统故障根因。
用户l2_paths.env的原修改SHA保持不变；原77.71的submit/code/utils.py逐类表未覆盖。不要直接运行原submit/predict.py来代替17号独立包。
所有本轮计算在17:35保护截止前结束；18:00为交付期限。未来重跑必须重新设置已过期的截止保护。
'''
(O/'FINAL_README_CN.txt').write_text(head,encoding='utf-8')
(O/'HANDOVER_ROUND_F_FINAL_CN.txt').write_text(head+'\n\n阶段决策与故障记录（最终选择以上述入口为准）：\n'+(O/'DECISIONS_CN.txt').read_text(encoding='utf-8'),encoding='utf-8')
focus=O/'SUBMISSION_FOCUSED_ROUND_F_FINAL_20261030.zip'
with zipfile.ZipFile(focus,'w',zipfile.ZIP_DEFLATED) as z:
    z.write(S/'submission.csv','17_pool20_c1/submission.csv');z.write(O/manifest_name,'17_pool20_c1/manifest.json');z.write(O/'FINAL_README_CN.txt','README_先读我.txt');z.write(O/'selected_delivery.json','selected_delivery.json')
out=dict(selected_deployment=choice,focused_submission=dict(file=focus.name,bytes=focus.stat().st_size,sha256=sha(focus)),regression_checks=57,CSV_sha256=csv_sha,online_submitted=False)
save(O/'final_delivery_index.json',out);print('CLOSEOUT_PASS',json.dumps(out,ensure_ascii=False),flush=True)
