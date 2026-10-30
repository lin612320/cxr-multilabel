"""Audit and archive Round F without changing the original submit table."""
import sys,json,csv,hashlib,subprocess,zipfile
from pathlib import Path
from datetime import datetime
R=Path(__file__).resolve().parents[1];O=R/'results/gpt_20261030_f';S=O/'candidates/17_pool20_c1';D=O/'deployment/17_pool20_c1'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(args):return subprocess.check_output(args,cwd=R,text=True)
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def evidence():
    blocked={'benchmark_inputs','timing_predictions','__pycache__','packed_legacy'}
    out=[p for p in O.rglob('*') if p.is_file() and p.suffix in {'.json','.txt','.log','.csv','.npz','.md'} and not set(p.relative_to(O).parts)&blocked and p.stat().st_size<8000000]
    out += [R/p for p in run(['git','ls-files','--','tests','src','ops','submit/code','.gitattributes']).splitlines() if (R/p).is_file() and (R/p).stat().st_size<2000000]
    return sorted(set(out))

if '--pack' in sys.argv:
    ps=evidence();manifest=dict(created=datetime.now().astimezone().isoformat(),commit=run(['git','rev-parse','HEAD']).strip(),files=[dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p)) for p in ps])
    dest=O/'HANDOVER_CODEX_20261030_ROUND_F.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in ps:z.write(p,str(p.relative_to(R)))
        z.writestr('MANIFEST_SHA256.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    print('HANDOVER',dest.stat().st_size,sha(dest),len(ps));sys.exit(0)

assert sha(R/'experiments/batch_20261019_a/l2_paths.env')=='673fdff64ae2f4ae62033a5b7d027d450fb079964e2928171e5a9b85e3282a15'
results=[]
for file in ['test_gate_1124a.py','test_label_caliber.py','test_submit_perclass.py']:
    p=subprocess.run([sys.executable,str(R/'tests'/file)],cwd=R,text=True,capture_output=True);text=p.stdout+p.stderr;(O/'logs'/(file+'_final.log')).write_text(text)
    assert p.returncode==0 and '[OK]' in text,text
    results.append(dict(script=file,exit_code=p.returncode,checks=text.count('✅')))
save(O/'regression_final.json',dict(passed=True,scripts=results,checks=sum(r['checks'] for r in results)))
report=json.load(open(S/'manifest.json'));assert report['status'].startswith('PASS') and 'latency' in report and report['sha256']==sha(S/'submission.csv')
assert report['raw_reproduction']['max_abs']<=1.01e-6 and report['delta_macro']>0
rows=list(csv.DictReader((S/'submission.csv').open(newline='')));assert len(rows)==14140 and len({r['Study_id'] for r in rows})==1414
assert (S/'submission.csv').read_bytes().count(b'\r\n')==14141
assert all(0<=float(r['Probability'])<=1 for r in rows)
assert all([int(r['Predict_class']) for r in rows[i:i+10]]==list(range(1,11)) for i in range(0,len(rows),10))
for f in report['files']:assert sha(D/f['path'])==f['sha256'],f['path']
tracked=run(['git','ls-files','--','tests/gpt_f_*.py']);(O/'tracked_scripts.txt').write_text(tracked)
assert 'tests/gpt_f_export.py' in tracked and 'tests/gpt_f_finalize.py' in tracked
queue=run(['squeue','-h','-u','pb24010438','-o','%i %T %j']);(O/'final_queue.txt').write_text(queue or 'No user jobs active at audit.\n');assert 'gpt_f_' not in queue,queue
body=(O/'DECISIONS_CN.txt').read_text(encoding='utf-8')
head='2026-10-30 Round F 交接\n线上最高仍77.71；用户确认没有新提交结果，本轮未代为提交。\n共享仓库 git@github-cxr:lin612320/cxr-multilabel.git，分支 results/gpt-20261029-a。\n57项原回归见 regression_final.json；原submit表和用户l2_paths.env保持原样。\n本轮计算限17:35，交接18:00；重跑需要更新过期截止保护。\n'
(O/'HANDOVER_ROUND_F_CN.txt').write_text(head+'\n'+body+'\n\n最终部署证据：\n'+json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
ps=sorted(p for folder in ['code','model','licenses'] for p in (D/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
readme='Candidate17: recovered historical full-member table + fixed half c1 expert. Online untested.\nRun from this directory:\npython code/predict.py --data-root /path/to/extracted --model-dir model --out reproduced.csv --expected-csv submission.csv\npython code/cost.py --images-dir /path/to/images100 --warmup-dir /path/to/warmup5 --model-dir model --out latency.json\nInference requires PyTorch/torchvision, numpy, Pillow, compatible CUDA; no network download. FP16 batch1. w02 matrix weights int8 storage dequantized on load; this does not accelerate inference.\nTiming device: '+report['latency']['device']+'; measured '+str(report['latency']['mean_ms'])+'ms. Actual T4 unmeasured; not latency certified.\nCSV SHA256 '+sha(S/'submission.csv')+'\n'
entries=[dict(path=str(p.relative_to(D)),bytes=p.stat().st_size,sha256=sha(p)) for p in ps];entries.append(dict(path='submission.csv',bytes=(S/'submission.csv').stat().st_size,sha256=sha(S/'submission.csv')))
dest=O/'DEPLOY_ROUND_F_17_pool20_c1.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p in ps:z.write(p,str(p.relative_to(D)))
    z.write(S/'submission.csv','submission.csv');z.write(S/'manifest.json','candidate_manifest.json');z.write(S/'source_provenance.json','source_provenance.json');z.writestr('README.txt',readme);z.writestr('FILES_SHA256.json',json.dumps(entries,indent=2));actual=sum(i.file_size for i in z.infolist());assert actual<=500000000,actual
deliveries=[dict(file=dest.name,bytes=dest.stat().st_size,uncompressed_bytes=actual,sha256=sha(dest))]
focused=O/'SUBMISSION_FOCUSED_ROUND_F_20261030.zip'
with zipfile.ZipFile(focused,'w',zipfile.ZIP_DEFLATED) as z:
    z.write(S/'submission.csv','17_pool20_c1/submission.csv');z.write(S/'manifest.json','17_pool20_c1/manifest.json');z.write(O/'DECISIONS_CN.txt','README_先读我.txt')
deliveries.append(dict(file=focused.name,bytes=focused.stat().st_size,sha256=sha(focused)))
save(O/'deliveries.json',deliveries);print('FINAL_AUDIT_PASS',json.dumps(deliveries),results)
