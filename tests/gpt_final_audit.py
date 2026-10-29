"""Post-experiment accounting and independent FP16 export size probe.
No source deployment overwritten; no test inference; probe NOT deployment-certified.
"""
import os,sys,json,hashlib,shutil
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.train import build_model
from src.dataset import load_label_map
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_a'; torch.set_num_threads(4)
z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); ids=z['study_ids'].astype(str)
t=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
l=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv'); Y=np.stack([l[k] for k in ids])
base=np.column_stack([np.mean([z[m+'__probs'][:,c].astype(float) for m in t['c'+str(c+1)]],axis=0) for c in range(10)])
ba=roc_auc_score(Y,base,average=None); assert abs(ba.mean()-.8212526)<1e-6
member='i05_efficientnetv2s_full_e6_grouped_hflip_s7'; rows=[]
for mode in ('control','specialist'):
    for ep in (1,2,3):
        f=np.load(O/'expert'/(mode+'_epoch%d_valid.npz'%ep)); assert np.array_equal(f['study_ids'],ids)
        pred=f['probs'].astype(np.float32); q=base.copy()
        for c in (1,7): q[:,c]=np.mean([pred[:,c].astype(float) if m==member else z[m+'__probs'][:,c].astype(float) for m in t['c'+str(c+1)]],axis=0)
        a=roc_auc_score(Y,q,average=None); rows.append(dict(mode=mode,epoch=ep,c2=float(a[1]),c8=float(a[7]),macro=float(a.mean()),delta_macro=float(a.mean()-ba.mean())))
summary=dict(baseline_macro=float(ba.mean()),primary='epoch3; all earlier epochs descriptive',rounding='image-to-study means cast float32, then float64 ensemble, same as existing cache',runs=rows)
(O/'expert/comparable_summary.json').write_text(json.dumps(summary,indent=2)); print('COMPARABLE',summary,flush=True)
D=O/'fp16_probe'; D.mkdir(exist_ok=True); manifest=[]
for m in sorted({m for ms in t.values() for m in ms}):
    src=R/'submit/model'/(m+'.pth'); state=torch.load(src,map_location='cpu',weights_only=False)
    name=state.get('model_name') or state['config']['model']; size=int(state.get('size') or state.get('config',{}).get('size') or 320)
    sd={k:(v.half() if v.is_floating_point() else v) for k,v in state['model'].items()}; dst=D/(m+'.pth')
    torch.save(dict(model=sd,model_name=name,size=size),dst)
    check=torch.load(dst,map_location='cpu',weights_only=False); model=build_model(name,10,pretrained=False,size=size); model.load_state_dict(check['model'],strict=True)
    manifest.append(dict(member=m,source_bytes=src.stat().st_size,bytes=dst.stat().st_size,sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
    print('EXPORTED',m,dst.stat().st_size,flush=True); del state,sd,check,model
for src in (R/'submit/model/norm_stats.json',R/'ops/perclass_w02.json'): shutil.copyfile(src,D/src.name)
total=sum(p.stat().st_size for p in D.iterdir() if p.is_file()); result=dict(total_bytes=total,decimal_MB=total/1e6,binary_MiB=total/2**20,within_500000000_bytes=total<=500000000,within_500MiB=total<=500*2**20,files=manifest,note='strict-load checked only; numerical inference equivalence and actual T4 latency NOT certified')
(O/'fp16_size_summary.json').write_text(json.dumps(result,indent=2)); print('FP16_SIZE',total,total/1e6,total/2**20,flush=True)
