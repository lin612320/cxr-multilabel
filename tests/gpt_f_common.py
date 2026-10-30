"""Round F: explicit study alignment, patient isolation, and authorized deadline."""
import os,sys,time,json,hashlib,random
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]
O=R/'results/gpt_20261030_f'
E=R/'results/gpt_20261030_e'
sys.path.insert(0,str(R))
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model,study_labels_from
DEADLINE=datetime.fromisoformat('2026-10-30T17:35:00+08:00').timestamp()
RID='i05_efficientnetv2s_full_e6_grouped_hflip_s7'
def guard():
    if time.time()>=DEADLINE: raise RuntimeError('ROUND_F_COMPUTE_DEADLINE')
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def seed(s=20261030):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def score(y,p):
    a=roc_auc_score(y,p,average=None);return dict(macro=float(a.mean()),per_class=a.tolist())
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2),encoding='utf-8')
def setup(stage,f):
    guard(); assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4)
    data=Path.home()/'projects/cxr-data/extracted/cxr_first';cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320')
    meta=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz'); gm=dict(zip(meta['study_ids'],meta['groups']))
    if stage=='oof':
        sp=json.load(open(R/'tests/gpt_oof3_20261029.json'))['folds'][f];tid=sp['train_studies'];vid=sp['val_studies'];vs='train'
        assert not {gm[s] for s in tid}&{gm[s] for s in vid}
        cfg=json.load(open(R/f'tests/gpt_oof_fold{f}_20261029.json')); src=R/f'results/gpt_20261029_c/oof/fold{f}/epoch_06.pth'
    else:
        tid=vid=None;vs='valid';cfg=dict(norm_mean=.492905,norm_std=.293502);src=R/'results/batch_20261105_a'/RID/'best.pth'
    tr=CXRDataset(cache,'train',load_label_map(data/'train.csv'),tid,False,0.,1.)
    va=CXRDataset(cache,vs,load_label_map(data/(vs+'.csv')),vid,False,0.,1.)
    assert len(tr)==(30344 if stage=='full' else [20022,20392,20274][f])
    return tr,va,cfg,src,np.asarray([gm[s] for s in tr.study_list])
def base_valid():
    z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); tab=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
    b=np.column_stack([np.mean([z[m+'__probs'][:,j].astype(float) for m in tab[f'c{j+1}']],axis=0) for j in range(10)])
    y=np.load(E/'foundation_valid.npz')['y'];assert abs(score(y,b)['macro']-.821252588854024)<1e-10
    return z,tab,y,b
