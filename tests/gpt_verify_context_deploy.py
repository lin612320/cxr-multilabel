"""Reproduce frozen candidate CSVs from raw images using delivered code."""
import os,sys,json,subprocess,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpt_c_research_common import R,guard
assert os.getenv('SLURM_JOB_ID'); O=R/'results/gpt_20261029_c'
for kind in ['tree','spatial_context']:
    guard(); D=O/('deployment_'+kind); S=O/'candidates'/('c1_k02_oof_tree' if kind=='tree' else 'c1_k02_spatial_context'); script='gpt_predict_refined_raw.py' if kind=='tree' else 'gpt_predict_spatial_context_raw.py'; out=D/'submission_reproduced.csv'; cmd=[sys.executable,str(D/'code'/script),'--data-root',str(Path.home()/'projects/cxr-data/extracted'),'--model-dir',str(D/'model'),'--out',str(out),'--expected-csv',str(S/'submission.csv')]; subprocess.run(cmd,check=True); rep=json.load(open(out.with_suffix('.reproduction.json'))); assert rep['max_abs']==0 and rep['changed_values']==0; assert out.read_bytes()==(S/'submission.csv').read_bytes()
    for p in [D/'manifest.json',S/'manifest.json']:
        m=json.load(open(p)); m['status']='PASS raw A100 reproduction, CSV byte identical'; m['raw_reproduction']=rep; m['recommendation']='HOLD: spatial nested OOF decreases all three folds' if kind=='spatial_context' else 'exploratory online trial only; nested OOF effect small and mixed'; p.write_text(json.dumps(m,indent=2))
    print('DEPLOY_VERIFIED',kind,rep,flush=True)
