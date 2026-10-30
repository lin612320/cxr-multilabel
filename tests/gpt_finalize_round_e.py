"""Final audit and self-contained evidence/deployment archives for Round E."""
import sys,json,hashlib,subprocess,zipfile,re,csv
from pathlib import Path
from datetime import datetime
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()
def run(cmd): return subprocess.check_output(cmd,cwd=R,text=True)
def evidence_paths():
    ignored={'deps','pretrained','benchmark_inputs','timing_predictions','__pycache__'}; allowed={'.json','.jsonl','.txt','.log','.csv','.npz','.pdf','.md','.py','.sh'}
    ps=[p for p in O.rglob('*') if p.is_file() and not (set(p.relative_to(O).parts)&ignored) and p.suffix in allowed and p.stat().st_size<=32000000 and p.name not in ['delivery_paths.json','MANIFEST_SHA256.json']]
    tracked=run(['git','ls-files','--','tests','src','ops','submit/code','.gitattributes']).splitlines()
    ps += [R/p for p in tracked if (R/p).is_file() and (R/p).stat().st_size<=2000000 and (Path(p).suffix in {'.py','.json','.txt','.md','.sh'} or p=='.gitattributes')]
    return sorted(set(ps))

if '--pack' in sys.argv:
    assert json.load(open(O/'regression_final.json'))['passed']; ps=evidence_paths(); manifest=dict(created=datetime.now().astimezone().isoformat(),git_commit=run(['git','rev-parse','HEAD']).strip(),files=[dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p)) for p in ps]); dest=O/'HANDOVER_CODEX_20261030_ROUND_E.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in ps: z.write(p,str(p.relative_to(R)))
        z.writestr('MANIFEST_SHA256.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    print('HANDOVER_PACKED',dest,dest.stat().st_size,sha(dest),len(ps)); raise SystemExit(0)

if '--queue' in sys.argv:
    assert json.load(open(O/'regression_final.json'))['passed']; variant=json.load(open(O/'selected_recipe.json'))['selected_variant']; items=[]; paths=[]
    for cid,form in [(16,'integrate_'+variant),(15,'eff_'+variant)]:
        label=str(cid)+'_'+form; S=O/'candidates'/label; r=json.load(open(S/'manifest.json')); assert r['status'].startswith('PASS') and 'latency' in r and r['sha256']==sha(S/'submission.csv'); assert r['raw_reproduction']['max_abs']<=1.01e-6
        items.append(dict(candidate_id=cid,label=label,file=label+'/submission.csv',sha256=sha(S/'submission.csv'),bytes=(S/'submission.csv').stat().st_size,online_status='untested',valid_macro=r['valid_batch1']['macro'],deployment_bytes=r['total_deployment_bytes'],A100_mean_ms=r['latency']['mean_ms'],actual_T4_measured=False,raw_reproduction=r['raw_reproduction'])); paths.append((S/'submission.csv',label+'/submission.csv'))
    readme='本轮只保留两份新候选，未代为提交。已知线上最高仍77.71，用户确认昨晚后无新结果。\n16号优先作一次线上探索；15号是结构变化更大的备用对照，建议等第一份回分后再决定第二次名额。\n两份均有原图复现与实际文件大小记录；T4未实测，A100计时不代表T4达标。尤其16号保留更多成员，延迟风险更高。\n双模型三折提升是相对单Eff，不是相对77.71七成员。官方valid两份均未超过原七成员，不承诺78或82。\n每天2次名额；不要因本地排序把文件误标为线上高分。不要用Excel重存CSV；原样上传CRLF文件。\n旧队列仍保留，7/8/9的HOLD状态不解除，11/12/14不是本轮可交付文件。\n完整推理包为DEPLOY_ROUND_E_<候选目录名>.zip；详细证据为HANDOVER_CODEX_20261030_ROUND_E.zip。\n\n'+json.dumps(items,ensure_ascii=False,indent=2)
    readme += '\n关键限制：16号A100平均129.68ms，已经超过100ms目标，不可标记延迟合规；其线上探索优先级不等于决赛部署通过。T4未实测。\n'
    dest=O/'SUBMISSION_FOCUSED_ROUND_E_20261030.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p,name in paths: z.write(p,name)
        z.writestr('README_先读我.txt',readme); z.writestr('manifest.json',json.dumps(items,ensure_ascii=False,indent=2)); z.write(O/'DECISIONS_CN.txt','详细实验决策.txt')
    print('FOCUSED_QUEUE_PACKED',dest,dest.stat().st_size,sha(dest)); raise SystemExit(0)

if '--bundle' in sys.argv:
    label=sys.argv[sys.argv.index('--bundle')+1]; D=O/'deployment'/label; S=O/'candidates'/label; report=json.load(open(S/'manifest.json')); assert report['status'].startswith('PASS') and 'latency' in report; assert report['raw_reproduction']['max_abs']<=1.01e-6
    for f in report['files']: assert sha(D/f['path'])==f['sha256']
    ps=sorted(p for folder in ['code','model','licenses'] for p in (D/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts); total=sum(p.stat().st_size for p in ps)+(S/'submission.csv').stat().st_size; assert total<=500000000,total
    readme='Round E candidate '+label+'\nOnline untested. Do not infer an online score from validation.\nCommands (from package directory):\npython code/predict.py --data-root /path/to/extracted --model-dir model --out reproduced.csv --expected-csv submission.csv\npython code/cost.py --images-dir /path/to/pictures_100 --warmup-dir /path/to/pictures_5 --model-dir model --out latency.json\nFixed FP16, batch1; cost imports the exact inference functions. No timm or network download required at inference.\nActual T4 timing is not available. The archived A100 timing is not an official T4 result.\nRequired runtime: compatible PyTorch/torchvision, numpy and Pillow (see code/requirements.txt).\nSource permissions and upstream model cards are in licenses/.\nCSV SHA256: '+sha(S/'submission.csv')+'\n'
    readme += '\nMeasured local GPU end-to-end mean: '+str(report['latency']['mean_ms'])+' ms. Target is 100ms; candidate16 exceeds that target on A100 and is not latency-certified. Actual T4 remains unmeasured.\n'
    entries=[dict(path=str(p.relative_to(D)),bytes=p.stat().st_size,sha256=sha(p)) for p in ps]; entries.append(dict(path='submission.csv',bytes=(S/'submission.csv').stat().st_size,sha256=sha(S/'submission.csv'))); dest=O/('DEPLOY_ROUND_E_'+label+'.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in ps: z.write(p,str(p.relative_to(D)))
        z.write(S/'submission.csv','submission.csv'); z.write(S/'manifest.json','candidate_manifest.json'); z.writestr('README.txt',readme); z.writestr('FILES_SHA256.json',json.dumps(entries,indent=2))
        assert sum(i.file_size for i in z.infolist())<=500000000
    print('DEPLOYMENT_PACKED',dest,dest.stat().st_size,sha(dest)); raise SystemExit(0)

assert sha(R/'experiments/batch_20261019_a/l2_paths.env')=='673fdff64ae2f4ae62033a5b7d027d450fb079964e2928171e5a9b85e3282a15'
jobs={str(v) for v in json.load(open(O/'job_ids.json')).values()}
for p in (O/'logs').glob('*.log'):
    m=re.search(r'-(\d+)\.log$',p.name)
    if m: jobs.add(m.group(1))
queue=run(['squeue','-h','-u','pb24010438','-o','%i %T %j']); assert not any(line.split()[0] in jobs for line in queue.splitlines() if line.strip()),queue; (O/'final_queue.txt').write_text(queue or 'No active jobs for user at final audit.\n')
results=[]
for name,log in [('test_gate_1124a.py','gate_final.log'),('test_label_caliber.py','labels_final.log'),('test_submit_perclass.py','submit_final.log')]:
    p=subprocess.run([sys.executable,str(R/'tests'/name)],cwd=R,text=True,capture_output=True); text=p.stdout+p.stderr; (O/'logs'/log).write_text(text); results.append(dict(script=name,exit_code=p.returncode,checkmarks=text.count('✅'))); assert p.returncode==0 and '[OK]' in text,text
(O/'regression_final.json').write_text(json.dumps(dict(passed=True,scripts=results,total_checkmarks=sum(x['checkmarks'] for x in results)),ensure_ascii=False,indent=2))
tracked=run(['git','ls-files','--','tests/gpt_e_*.py','tests/gpt_finalize_round_e.py']); (O/'tracked_scripts.txt').write_text(tracked)
audit=[]
for p in sorted((O/'candidates').glob('*/submission.csv')):
    rel=str(p.relative_to(R)); blob=subprocess.check_output(['git','show',':'+rel],cwd=R); assert blob==p.read_bytes(),rel; rows=list(csv.DictReader(p.open(newline=''))); assert len(rows)==14140 and len({r['Study_id'] for r in rows})==1414; audit.append(dict(path=rel,sha256=sha(p),git_index_identical=True))
(O/'git_csv_byte_audit.json').write_text(json.dumps(audit,indent=2)); accounting=subprocess.run(['sacct','--starttime=2026-10-30T00:00:00','--endtime=2026-10-31T00:00:00','-j',','.join(sorted(jobs)),'--format=JobID,JobName,State,Elapsed,ExitCode,AllocTRES%90','--parsable2'],capture_output=True,text=True); (O/'job_accounting.txt').write_text(accounting.stdout+accounting.stderr); controllers=[]
for job in sorted(jobs):
    p=subprocess.run(['scontrol','show','job',job],capture_output=True,text=True); controllers.append('JOB '+job+'\n'+p.stdout+p.stderr)
(O/'job_controller_snapshot.txt').write_text('\n'.join(controllers)); (O/'large_artifacts_inventory.json').write_text(json.dumps([dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p)) for p in O.rglob('*.pth') if p.is_file()],indent=2))
assert (O/'DECISIONS_CN.txt').exists(); head='2026-10-30 Round E 交接\n\n线上最高已知仍为77.71。用户确认昨晚后无新提交结果。本轮没有代队长提交，没有证实78或82。\nw02基线valid=.821252588854024；不混用w01 .8223656。q01/q02不参与；cv_gain不是门槛。\n共享仓库：git@github-cxr:lin612320/cxr-multilabel.git；分支results/gpt-20261029-a。\n实际推理包独立code/model/licenses目录，不依赖107路径、timm或在线下载。以候选manifest核对模型字节、CSV SHA和原图复现。\n原77.71提交表未改；原l2_paths.env与其他人的文件保留。训练均sbatch，gpu1/cpu4/mem16G；排除anode21/22。\n用户本轮截止12:00，计算绝对截止11:40 +08:00。以后重跑训练须重新按授权设置截止，不能直接使用过期保护。\nOOF是患者隔离的固定终轮评估。旧七成员缺完整OOF，本轮增益参照各折EffV2S；500次患者bootstrap是探索性区间，未校正方向筛选。最终部署FP16且batch1，训练BF16与复评batch32差异单独记录。\n规则和文献见RESEARCH_NOTES_CN.txt与rules/、licenses/原件。A100延迟不是T4实测。\n若sacct返回空白或旧job不再保留，不能称为独立核验退出码；以日志、完成摘要、afterok依赖及最终空队列交叉记录。\n\n'
text=head+(O/'DECISIONS_CN.txt').read_text()+'\n\n最终回归：\n'+json.dumps(results,ensure_ascii=False,indent=2)+'\n生成时源码HEAD：'+run(['git','rev-parse','HEAD']).strip()+'\n'
for file in ['foundation_comparison.json','short_comparison.json','sam_comparison.json','production/comparison.json']:
    path=O/file
    if path.exists():
        r=json.load(open(path)); text+='\n'+file+'\n'; text+=json.dumps({k:v for k,v in r.items() if k in ['paired_patient_bootstrap','bootstrap','valid','caveat','prefix_audit','paired_control_audit']},ensure_ascii=False,indent=2)+'\n'
(O/'HANDOVER_ROUND_E_CN.txt').write_text(text,encoding='utf-8'); ps=evidence_paths(); (O/'delivery_paths.json').write_text(json.dumps([str(p.relative_to(R)) for p in ps],indent=2)); print('FINAL_AUDIT_PASS',len(ps),sum(p.stat().st_size for p in ps),results)
