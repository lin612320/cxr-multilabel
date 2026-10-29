"""Build size-bounded mixed-storage weights and validate cached + raw-image inference."""
import os,sys,json,hashlib,shutil,subprocess
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.train import build_model
from scripts.collect_member_probs import predict_study
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_b/deployment'; M=O/'model'; C=O/'code'; M.mkdir(parents=True,exist_ok=True); C.mkdir(exist_ok=True)
assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available(); torch.set_num_threads(4)
S=R/'results/gpt_20261029_b/spatial_candidates/c1_k02_plus_c8_spatial'; cfg=json.load(open(S/'per_class_members.json')); cfg['head']='spatial_head.npz'; tab=cfg['per_class_members']
(M/'per_class_members.json').write_text(json.dumps(tab,indent=2)); shutil.copyfile(R/'submit/model/norm_stats.json',M/'norm_stats.json'); shutil.copyfile(S.parent/'spatial_head.npz',M/'spatial_head.npz')
V=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); kp=np.load(R/'results/gpt_20261029_a/c1_candidates/k02/predictions.npz'); rows=[]
for member in sorted(set(sum(tab.values(),[]))):
    src=R/'results/batch_20261024_b/k02_effv2s_320_e25_s42_full/best.pth' if member.startswith('k02_') else R/'submit/model'/(member+'.pth')
    st=torch.load(src,map_location='cpu',weights_only=False); name=st.get('model_name') or st['config']['model']; model=build_model(name,10,pretrained=False,size=320)
    halfkeys={n+'.weight' for n,m in model.named_modules() if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))}
    sd={k:(v.half() if k in halfkeys else v) for k,v in st['model'].items()}; model.load_state_dict(sd,strict=True); dest=M/(member+'.pth'); torch.save(dict(model=sd,model_name=name,size=320),dest); del model,sd,st
    pv,_,ids,count,_=predict_study(dest,Path.home()/'projects/cxr-data/extracted',Path.home()/'projects/cxr-cache','valid',32 if member.startswith(('k02_','i05_')) else 64,3,torch.device('cuda'))
    reference=kp['valid'] if member.startswith('k02_') else V[member+'__probs']; assert np.array_equal(ids,V['study_ids']) and count.sum()==1422
    err=float(abs(pv-reference).max()); assert err<1e-6,(member,err)
    row=dict(member=member,bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),valid_max_abs=err); rows.append(row); print('MIXED_WEIGHT',row,flush=True)
for name in ['utils.py','model.py','predict.py','requirements.txt']: shutil.copyfile(R/'submit/code'/name,C/name)
shutil.copyfile(R/'tests/gpt_predict_spatial_raw.py',C/'spatial_predict.py')
total=sum(p.stat().st_size for p in M.iterdir() if p.is_file()); assert total<=500000000,total
report=dict(status='valid member reproduction passed; raw test verification pending',total_model_bytes=total,decimal_MB=total/1e6,files=rows,actual_T4_latency='unmeasured; no compliance claim')
(O/'manifest.json').write_text(json.dumps(report,indent=2))
cmd=[sys.executable,str(C/'spatial_predict.py'),'--data-root',str(Path.home()/'projects/cxr-data/extracted'),'--model-dir',str(M),'--out',str(O/'submission_reproduced.csv'),'--expected-csv',str(S/'submission.csv')]
print('RAW_COMMAND',cmd,flush=True); subprocess.run(cmd,check=True)
report['status']='PASS: all seven valid member predictions and full raw test CSV reproduced on A100'; report['raw']=json.load(open(O/'submission_reproduced.reproduction.json')); (O/'manifest.json').write_text(json.dumps(report,indent=2)); print('DEPLOYMENT_DONE',report,flush=True)
