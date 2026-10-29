"""Prepare nested inner models on one patient fold each and fold-only normalization."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dataset import CXRCache
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_c/oof_inner'; O.mkdir(parents=True,exist_ok=True)
a=np.load(R/'results/gpt_20261029_b/spatial/train_meta.npz'); ids=a['study_ids']; y=a['y']; groups=a['groups']; assert len(ids)==18513 and len(a['si'])==30344
ug=np.unique(groups); py=np.stack([y[groups==g].max(0) for g in ug]); strata=py[:,0]+2*py[:,7]; folds=[]
for f,(it,iv) in enumerate(StratifiedKFold(3,shuffle=True,random_state=20261029).split(ug,strata)):
    tg=set(ug[it]); vg=set(ug[iv]); assert not tg&vg; tr=ids[np.isin(groups,list(tg))]; va=ids[np.isin(groups,list(vg))]
    assert set(tr)|set(va)==set(ids) and not set(tr)&set(va); folds.append(dict(fold=f,train_studies=va.tolist(),val_studies=tr.tolist(),train_patients=len(vg),valid_patients=len(tg)))
assert sorted(s for f in folds for s in f['train_studies'])==sorted(ids.tolist())
sp=R/'tests/gpt_inner3_20261029.json'; sp.write_text(json.dumps(dict(folds=folds)))
ck=R/'results/batch_20261105_a/i05_efficientnetv2s_full_e6_grouped_hflip_s7/best.pth'; base=torch.load(ck,map_location='cpu',weights_only=False)['config']; assert base['pretrained'] and not base.get('init_from') and not base.get('distill_from') and base['epochs']==6
cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); rows=[]
for f in folds:
    ts=set(f['train_studies']); vs=set(f['val_studies']); eligible=[i for i in cache.by_split['train'] if cache.study_of[i] in ts]; held=[i for i in cache.by_split['train'] if cache.study_of[i] in vs]; assert len(eligible)+len(held)==30344
    picks=np.random.default_rng(0).choice(eligible,min(5000,len(eligible)),replace=False); total=ss=0.; count=0
    for i in picks:
        v=cache.image(int(i)).astype(np.float64)/255.; total+=v.sum(); ss+=(v*v).sum(); count+=v.size
    mean=total/count; std=float(np.sqrt(ss/count-mean*mean)); cfg=dict(base); cfg.update(valid_official=False,fold=f['fold'],norm_mean=mean,norm_std=std,workers=3,save_all_epochs=True)
    allowed={'valid_official','fold','norm_mean','norm_std','workers','save_all_epochs'}; diff={k for k in set(base)|set(cfg) if base.get(k)!=cfg.get(k)}; assert diff<=allowed
    p=R/('tests/gpt_inner_fold'+str(f['fold'])+'_20261029.json'); p.write_text(json.dumps(cfg,indent=2)); rows.append(dict(fold=f['fold'],train_images=len(eligible),heldout_images=len(held),train_studies=len(ts),heldout_studies=len(f['val_studies']),normalization_train_only=True,mean=mean,std=std,config_diff=sorted(diff)))
(O/'design.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),design='ImageNet initialization; 3 disjoint patient folds; fixed epoch06, never best.pth; fold-only pixel normalization; OOF models are NOT partial-data submission candidates',folds=rows),indent=2)); print('INNER_PREPARED',rows)
