"""Resume verified export after a scheduler time limit; never overwrite a finished CSV.
No-op if both candidates already passed. All immutable model/code hashes rechecked.
"""
import os,sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def run(args): subprocess.run([sys.executable]+list(map(str,args)),cwd=R,check=True)
assert os.getenv('SLURM_JOB_ID')
from gpt_e_export import guard
variant=json.load(open(O/'selected_recipe.json'))['selected_variant']
for cid,form in [(15,'eff_'+variant),(16,'integrate_'+variant)]:
    guard(); label=str(cid)+'_'+form; S=O/'candidates'/label; D=O/'deployment'/label; C=D/'code'; M=D/'model'; path=S/'manifest.json'
    if not path.exists():
        run([R/'tests/gpt_e_export.py','--form',form,'--candidate-id',str(cid)]); continue
    r=json.load(open(path)); assert r['sha256']==sha(S/'submission.csv')
    for f in r['files']: assert sha(D/f['path'])==f['sha256'],f['path']
    if r['status'].startswith('PASS') and 'latency' in r:
        print('ALREADY_VERIFIED',label,flush=True); continue
    if form.startswith('integrate_'):
        import gpt_e_integration as integrate
        selected,_=integrate.prepare(variant); ref=integrate.reference(selected,np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz')); q=json.load(open(O/'k01_quantization_validation.json')); assert abs(q['macro_delta'])<.001 and max(map(abs,q['per_class_delta']))<.003; r['quantization_validation']=q; r['integration_note']='Fixed w02 replacement and c8 .8 old mean + .2 DINO; old seven-member OOF unavailable.'
    else:
        ref=np.load(O/'foundation_valid.npz')[form]; r['quantization_validation']=None; r['integration_note']='Fixed equal-probability fusion'
    val=np.load(S/'predictions.npz')['valid']; y=np.load(O/'foundation_valid.npz')['y']; r['batch32_to_batch1_valid_max_abs']=float(abs(val-ref).max()); r['batch32_to_batch1_valid_macro_delta']=float(roc_auc_score(y,val)-roc_auc_score(y,ref))
    if not r['status'].startswith('PASS'):
        guard(); run([C/'predict.py','--data-root',Path.home()/'projects/cxr-data/extracted','--model-dir',M,'--out',D/'submission_reproduced.csv','--expected-csv',S/'submission.csv']); r['raw_reproduction']=json.load(open(D/'submission_reproduced.reproduction.json')); assert r['raw_reproduction']['max_abs']<=1.01e-6; r['status']='PASS_RAW_REPRODUCTION_ONLINE_UNTESTED'; path.write_text(json.dumps(r,indent=2))
    guard(); run([C/'cost.py','--images-dir',O/'benchmark_inputs/images100','--warmup-dir',O/'benchmark_inputs/warmup5','--model-dir',M,'--out',D/'latency_A100.json']); r['latency']=json.load(open(D/'latency_A100.json')); r['latency_cohort']='deterministic 105 local images, not official timing sample'; r['completion_job']=os.environ['SLURM_JOB_ID']; path.write_text(json.dumps(r,indent=2)); (D/'manifest.json').write_text(json.dumps(r,indent=2)); print('DELIVERY_RESUMED_AND_VERIFIED',label,flush=True)
print('BOTH_SELECTED_DELIVERIES_VERIFIED',flush=True)
