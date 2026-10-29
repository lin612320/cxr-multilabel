import sys,os,json,hashlib
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.collect_member_probs import predict_study
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_b/deployment'; m='g04_densenet201_320_e10_s42_full'; torch.set_num_threads(4)
z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz')[m+'__probs']; a=R/'submit/model'/(m+'.pth'); b=R/'results/batch_20261021_b'/m/'best.pth'; print('SOURCE_SHA',[(str(p),hashlib.sha256(p.read_bytes()).hexdigest()) for p in [a,b]],flush=True)
rows=[]; preds={}
for kind,p,bs in [('source32',a,32),('mixed32',O/'model'/(m+'.pth'),32),('source64',a,64),('mixed64',O/'model'/(m+'.pth'),64)]:
    v,*_=predict_study(p,Path.home()/'projects/cxr-data/extracted',Path.home()/'projects/cxr-cache','valid',bs,3,torch.device('cuda')); preds[kind]=v
    row=dict(kind=kind,max_vs_cache=float(abs(v-z).max()),changed=int((v!=z).sum()),max_vs_source32=float(abs(v-preds['source32']).max())); rows.append(row); print('PRECISION',row,flush=True)
(O/'precision_probe.json').write_text(json.dumps(rows,indent=2)); print('PROBE_DONE',flush=True)
