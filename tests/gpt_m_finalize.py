"""Audit, archive, and document two verified global-fusion candidates."""
import csv,hashlib,json,os,subprocess,sys,zipfile
from pathlib import Path
from datetime import datetime
R=Path(__file__).resolve().parents[1];O=R/'results/gpt_20261031_m'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def run(args):return subprocess.check_output(args,cwd=R,text=True)
def main():
    assert os.environ.get('SLURM_JOB_ID');D=O/'deploy';assert (D/'RELEASE_COMPLETE.json').exists()
    logs=O/'final_checks';logs.mkdir();results=[]
    for name in ('test_gate_1124a.py','test_label_caliber.py','test_submit_perclass.py','test_gpt_m_resolution.py','test_gpt_m_deploy.py'):
        p=subprocess.run([sys.executable,str(R/'tests'/name)],cwd=R,text=True,capture_output=True);txt=p.stdout+p.stderr;(logs/(name+'.log')).write_text(txt);assert p.returncode==0,(name,txt);results.append(dict(script=name,exit_code=0))
    save(logs/'regression.json',dict(passed=True,scripts=results,job=os.environ['SLURM_JOB_ID']))
    protected={'src/train.py':'62df035432d29ceaf32088f69525eb66abfe382d9c4651f15c105469f41aca29','ops/perclass_w02.json':'7b8d66cb6bb9e477ae45a2d26d71f2f48e7b77d27bda5cb084789e7b1e8ff58a','submit/code/utils.py':'3d376f2e05760d8f79dc2e654ae82dcf2e41acd949adcb02fba18b66e218ae82','submit/code/predict.py':'b6da8924dad1b8a7c54726fa2536ac66b3a472e7cf585f0e74d0e1ab4724a78c','experiments/batch_20261019_a/l2_paths.env':'673fdff64ae2f4ae62033a5b7d027d450fb079964e2928171e5a9b85e3282a15'}
    protected['ops/perclass_w02.json']='7b8d66cb6bb9e477ae45a2d26d71f2f48e7b77d27bda5cb084789e7b1e8ff58a'
    for n,h in protected.items():assert sha(R/n)==h,n
    save(logs/'protected_files.json',protected)
    tracked=run(['git','ls-files','--','tests/gpt_m*.py','tests/test_gpt_m*.py']);assert 'tests/gpt_m_deploy.py' in tracked and 'tests/gpt_m_finalize.py' in tracked;(logs/'tracked_scripts.txt').write_text(tracked)
    reports={};deliveries=[];lines=['2026-10-31 Round M 最终交接：线上最好仍77.71，未代为提交。','提交排序：第一20号，第二18号。两份是本轮完整患者隔离验证支持的探索候选，不保证线上78。建议先取得20号实际回分再安排18号；没有新回分时默认排序不变。','18号=原七成员全类等权，仅w02矩阵逐输出通道int8存储；加载时还原浮点，不做激活量化或测试集校准。20号=原逐类融合与七成员全类等权各50%，同样只w02用int8存储。19号三架构方案保留为HOLD研究对照，不产CSV。两者原图预处理、study均值不变；不修改77.71原逐类表。','关键机制：降低对反复在859-study官方valid上选出的逐类成员表的依赖，18完全替换，20保留50%。此结果提示选表泛化问题，但不是对失败原因的证明。','完整三折为H已训练21骨干的严格患者隔离预测；原320再现逐元素相同，患者交集0；所有模型与概率来源SHA保留。OOF被多轮研究复用，bootstrap未修正方向选择，不是线上成功概率。','']
    for tag in ('half_global_int8','seven_global_int8'):
        root=D/tag;v=json.load(open(root/'manifest.json'));cfg=json.load(open(root/'model/candidate.json'));number=cfg['candidate_id'];p=root/'submission.csv';rows=list(csv.DictReader(p.open(newline='')));assert len(rows)==14140 and len({r['Study_id'] for r in rows})==1414;assert len({(r['Study_id'],r['Predict_class']) for r in rows})==14140;assert all(0<=float(r['Probability'])<=1 for r in rows);assert all([r['Predict_class'] for r in rows[i:i+10]]==[str(x) for x in range(1,11)] for i in range(0,len(rows),10));assert p.read_bytes().count(b'\r\n')==14141
        assert sha(p)==v['sha256']==v['raw_reproduction']['sha256'] and v['raw_reproduction']['byte_identical'];assert v['latency']['batch_size']==1 and v['latency']['samples']==100 and v['latency']['rounds']==3 and v['latency']['warmup_images']==5
        for f in v['files']:assert sha(root/f['path'])==f['sha256']
        paths=[root/f['path'] for f in v['files']];total=sum(q.stat().st_size for q in paths);assert total<=500000000;reports[tag]=v
        oo=v['oof'];lines.extend([f"{number}号 {tag}",f"患者隔离完整融合 mean-fold={oo['mean_fold_macro']:.12f}，对原完整7成员 delta={oo['delta']:+.12f}；三折={oo['fold_deltas']}；95CI={oo['bootstrap']['mean_fold_macro_ci95']}；等患者delta={oo['equal_patient_delta']:+.12f}。",f"同设备原图官方valid：原方案={v['baseline_macro']:.12f}，候选={v['candidate_macro']:.12f}，delta={v['delta']:+.12f}；等患者={v['equal_patient_delta']:+.12f}；患者95CI={v['bootstrap']['macro_ci95']}。这与患者隔离OOF是两项不同评价，不能挑着报。",f"部署code/model/licenses实际总字节={total}；实际{v['latency']['device']} batch1读取至写结果均值={v['latency']['mean_ms']:.4f}ms；T4未测。",f"CSV SHA256={v['sha256']}；1414study×10类，CRLF六位小数。实际predict.py原图再现逐字节相同。",f"107目录：{root}",''])
        dest=O/f'DEPLOY_{number}_{tag}.zip';assert not dest.exists()
        readme=f"Candidate {number}, exploratory, online untested.\npython code/predict.py --data-root /path/to/extracted --model-dir model --out reproduced.csv --expected-csv submission.csv\npython code/cost.py --images-dir /path/to/images100 --warmup-dir /path/to/warmup5 --model-dir model --out latency.json\nActual T4 not measured. Local device latency is not T4 compliance.\nCSV SHA256 {sha(p)}\n"
        with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for q in paths:z.write(q,str(q.relative_to(root)))
            z.write(p,'submission.csv');z.write(root/'manifest.json','candidate_manifest.json');z.writestr('README.txt',readme);z.writestr('FILES_SHA256.json',json.dumps(v['files'],indent=2));size=sum(i.file_size for i in z.infolist());assert size<=500000000,size
        deliveries.append(dict(id=number,file=dest.name,bytes=dest.stat().st_size,uncompressed_bytes=size,sha256=sha(dest),csv_sha256=sha(p)))
    lines.extend(['明确风险：官方10/27补充规则要求T4全链路batch1≤100ms；100–150ms暂不认定仅一次优化机会，>150ms无整改机会且成绩不认定。本次没有T4，不能写延迟达标。CSV初赛接受不代表最终核验合规。','来源：https://ncccu2026.oss-cn-zhangjiakou.aliyuncs.com/ueditor/20261027/b23d6a1f19602da2a9bd4048108175d0.pdf','官网每日两次；比赛由队长处理。未读取队长实时账号，先确认当天剩余名额；不要用Excel重存CSV。','原1-4现已补算完整valid均下降且实际紧凑文件超严格500000000bytes；不再沿用旧优先队列。17已线上77.37，不重复提交。','关闭记录：M全成员384完整三折-.00152312；320/384均值+.00020708但CI跨零；M2仅Eff384负、删除k01接近零；M3固定全局平均才出现三折一致增益。未重跑此前H/I/J/K/L失败训练。','原57项回归和M相关新增测试最终通过，详见final_checks。所有新增可执行脚本tests入库，保护文件SHA未变，原有env改动保留。','M3协议手写18:31时间为误估；实际上传18:22:43、随后Git9f8d9cb预注册再计算。以Git/Slurm时间为准；不覆盖历史协议。',f"打包时Git提交：{run(['git','rev-parse','HEAD']).strip()}；分支results/gpt-20261029-a；共享仓库git@github-cxr:lin612320/cxr-multilabel.git。",'没有向别人发送消息，未提交比赛。后续以真实线上分数更新候选优先级。'])
    lines.append('基线口径：历史w02官方valid锚点为.821252588854024；本次同设备batch1原权重/原表对照为.8212233158309227，差约.00002927，独立列示，不混入旧w01 .8223656。')
    transfer=O/'transfer_audit/summary.json'
    if transfer.exists():
        t=json.loads(transfer.read_text());lines.append('来源迁移诊断（同一official-valid上H折内模型，不是新的OOF增益）：'+json.dumps({k:t[k] for k in ('mean_global_delta','mean_half_delta')},ensure_ascii=False));lines.append('各组折内模型的global/half差：'+str([(r['global_delta'],r['half_delta']) for r in t['reports']])+'。该比较包含训练子集、权重、fold-local归一化、batch32与生产batch1差异，不作单变量因果结论。')
    lines.append('作业依赖变更：CPU123916最初afterok123913，后经scontrol改为afterok123921；123921来源迁移诊断依赖GPU交付123913，资源始终串行GPU1/CPU4。')
    (O/'FINAL_HANDOVER_CN.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8');save(O/'deployment_deliveries.json',deliveries)
    evidence=[p for p in O.rglob('*') if p.is_file() and p.suffix in ('.json','.txt','.log','.csv','.npz','.py') and not any(s in p.parts for s in ('compact_pool','timing_predictions','__pycache__','model','code','licenses')) and p.stat().st_size<15000000]
    evidence += [R/n for n in tracked.splitlines()]
    for tag in reports:
        evidence += list((D/tag/'code').glob('*.*'))+[D/tag/'model/candidate.json']
    evidence=sorted(set(p for p in evidence if p.is_file()))
    manifest=dict(created=datetime.now().astimezone().isoformat(),git_commit=run(['git','rev-parse','HEAD']).strip(),files=[dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p)) for p in evidence])
    dest=O/'HANDOVER_ROUND_M_CANDIDATES_18_20.zip';assert not dest.exists()
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in evidence:z.write(p,str(p.relative_to(R)))
        z.writestr('MANIFEST_SHA256.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    save(O/'handover_delivery.json',dict(file=dest.name,bytes=dest.stat().st_size,sha256=sha(dest),entries=len(evidence)+1));print('FINAL_PACK_READY',dest,sha(dest),flush=True)
if __name__=='__main__':main()




