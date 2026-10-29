"""Finalize round B only after strict full raw-test reproduction succeeds."""
import sys,json,hashlib,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_b'; D=O/'deployment'
raw=json.load(open(D/'submission_reproduced.reproduction.json')); assert raw['max_abs']<=1.01e-6
assert hashlib.sha256((D/'submission_reproduced.csv').read_bytes()).hexdigest()==raw['sha256']
d=json.load(open(D/'manifest.json')); assert len(d['files'])==7
for f in d['files']:
    p=D/'model'/(f['member']+'.pth'); assert p.stat().st_size==f['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==f['sha256']; assert f['valid_max_abs']==0
probe=json.load(open(D/'test_batch_probe.json')); assert len(probe)==7 and all(r['max_abs']==0 and r['batch_size']==32 for r in probe)
d['total_model_bytes']=sum(p.stat().st_size for p in (D/'model').iterdir() if p.is_file()); assert d['total_model_bytes']<=500000000
d['decimal_MB']=d['total_model_bytes']/1e6; d['raw']=raw; d['test_cached_reproduction']='all seven exactly match, batch=32'; d['raw_order']='sorted Study_id then Dicom_id'; d['status']='PASS: all seven valid member predictions and full raw test CSV reproduced on A100'; (D/'manifest.json').write_text(json.dumps(d,indent=2))
p=R/'tests/gpt_round_b_handoff.py'; s=p.read_text().replace('只改c8，适合作单因素线上试验；继承原7模型体积超限问题，不应误称最终合规包。','只改c8，保留作研究对照；继承原7模型保守十进制体积超限问题，容量口径解决前暂缓提交，不应误称最终合规包。'); p.write_text(s)
subprocess.run([sys.executable,str(p)],check=True)
(O/'.gitattributes').write_text('**/submission*.csv -text\n**/spatial_head.npz -text\n')
files=[p for p in O.rglob('*') if p.is_file() and (p.suffix in ['.json','.txt','.log','.csv','.py'] or p.name in ['.gitattributes','spatial_head.npz'])]
subprocess.run(['git','add','-f','--']+[str(p.relative_to(R)) for p in files],cwd=R,check=True)
subprocess.run(['git','add','--','tests/gpt_finalize_round_b.py','tests/gpt_round_b_handoff.py','tests/gpt_predict_spatial_raw.py','tests/gpt_test_batch_probe.py'],cwd=R,check=True)
print('FINALIZED',len(files),d['total_model_bytes'],raw,flush=True)
