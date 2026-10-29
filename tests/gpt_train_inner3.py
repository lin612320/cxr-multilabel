"""Train fixed-epoch OOF models; generate genuinely held-out study predictions."""
import os,sys,json,subprocess,gc
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model
from gpt_c_research_common import guard,R
assert torch.cuda.is_available() and os.getenv('SLURM_JOB_ID'); torch.set_num_threads(4)
O=R/'results/gpt_20261029_c/oof_inner'; folds=json.load(open(R/'tests/gpt_inner3_20261029.json'))['folds']; meta=np.load(R/'results/gpt_20261029_b/spatial/train_meta.npz'); ids=meta['study_ids']; index={s:i for i,s in enumerate(ids)}; probs=np.full((3,len(ids),10),np.nan,np.float32); covered=np.zeros(len(ids),np.int64); assignment=np.full(len(ids),-1,np.int64)
D=Path.home()/'projects/cxr-data/extracted'; cachepath=Path.home()/'projects/cxr-cache/v1_320'
for f in folds:
    guard(); k=f['fold']; conf=R/('tests/gpt_inner_fold'+str(k)+'_20261029.json'); cfg=json.load(open(conf)); dest=O/('fold'+str(k)); dest.mkdir(exist_ok=True)
    assert cfg['pretrained'] and not cfg['valid_official'] and not cfg.get('init_from') and cfg['epochs']==6
    with open(dest/'driver.log','w') as log:
        subprocess.run([sys.executable,'-u','src/train.py','--config',str(conf),'--out',str(dest),'--run-id','gpt_inner_fold'+str(k),'--data-split',str(R/'tests/gpt_inner3_20261029.json'),'--data-dir',str(D),'--cache-dir',str(cachepath)],cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True)
    guard(); st=torch.load(dest/'epoch_06.pth',map_location='cpu',weights_only=False); assert st['epoch']==6; model=build_model(cfg['model'],10,pretrained=False,size=320).cuda().eval(); model.load_state_dict(st['model']); del st
    cache=CXRCache(cachepath); labels=load_label_map(D/'cxr_first/train.csv'); ds=CXRDataset(cache,'train',labels,f['val_studies'],False,cfg['norm_mean'],cfg['norm_std']); assert set(ds.study_list)==set(f['val_studies'])
    sums=np.zeros((len(ds.study_list),10)); counts=np.zeros(len(ds.study_list),np.int64)
    with torch.no_grad():
        for b in DataLoader(ds,batch_size=32,shuffle=False,num_workers=3,pin_memory=True):
            guard(); x=b['image'].cuda(non_blocking=True).repeat(1,3,1,1)
            with torch.autocast('cuda',dtype=torch.float16): p=model(x).sigmoid().float().cpu().numpy()
            si=b['study_idx'].numpy(); np.add.at(sums,si,p.astype(float)); np.add.at(counts,si,1)
    assert counts.sum()==len(ds) and (counts>0).all(); pred=(sums/counts[:,None]).astype(np.float32); ix=np.array([index[s] for s in ds.study_list]); probs[k,ix]=pred; covered[ix]+=1; assignment[ix]=k
    np.savez_compressed(dest/'heldout_predictions.npz',study_ids=np.asarray(ds.study_list),probs=pred); print('INNER_FOLD_DONE',k,len(ix),len(ds),flush=True); del model,cache,ds; gc.collect(); torch.cuda.empty_cache()
assert (covered==2).all(); assert (np.isfinite(probs[:,:,0]).sum(0)==2).all(); np.savez_compressed(O/'inner_predictions.npz',study_ids=ids,probs=probs,y=meta['y'],groups=meta['groups']); print('INNER_ALL_DONE',len(ids),flush=True)
