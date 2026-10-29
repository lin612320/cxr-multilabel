"""Frozen study residual head. Train-only grouped selection; never reads test.
Backbone has seen all train: train holdout is NOT backbone OOF.
Primary blend with current ensemble is fixed at 0.5 before valid evaluation.
"""
import sys, json, csv, hashlib, time, os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dataset import CXRCache,CXRDataset,compute_stats,load_label_map
from src.train import build_model,_head_module,_FeatTap
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/gpt_20261029_a/study_head'; OUT.mkdir(exist_ok=True,parents=True)
DATA=Path.home()/'projects/cxr-data/extracted/cxr_first'
CKPT=ROOT/'results/batch_20261105_a/i05_efficientnetv2s_full_e6_grouped_hflip_s7/best.pth'
torch.set_num_threads(4)
assert torch.cuda.is_available() and os.getenv('SLURM_JOB_ID'), 'Run in GPU sbatch'
state=torch.load(CKPT,map_location='cpu',weights_only=False)
name=state.get('model_name') or state['config']['model']
model=build_model(name,10,pretrained=False,size=320).cuda().eval()
model.load_state_dict(state['model'])
head,dim=_head_module(model,name); tap=_FeatTap(); hook=head.register_forward_pre_hook(tap)
cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); mean,std=compute_stats(cache,'train')
def extract(split):
    target=OUT/(split+'_features.npz')
    if target.exists(): return dict(np.load(target,allow_pickle=False))
    ds=CXRDataset(cache,split,None,None,train=False,mean=mean,std=std)
    assert len(ds)=={'train':30344,'valid':1422}[split]
    n=len(ds.study_list); assert n=={'train':18513,'valid':859}[split]
    sm=np.zeros((n,dim),np.float64); mx=np.full((n,dim),-np.inf,np.float32)
    ps=np.zeros((n,10),np.float64); cnt=np.zeros(n,np.int64)
    loader=DataLoader(ds,batch_size=32,shuffle=False,num_workers=3,pin_memory=True)
    with torch.no_grad():
        for k,b in enumerate(loader):
            x=b['image'].cuda(non_blocking=True).repeat(1,3,1,1)
            with torch.amp.autocast('cuda',dtype=torch.float16): z=model(x)
            f=tap.feat.float().cpu().numpy(); p=z.sigmoid().float().cpu().numpy(); ix=b['study_idx'].numpy()
            assert f.shape==(len(ix),dim) and np.isfinite(f).all()
            np.add.at(sm,ix,f); np.maximum.at(mx,ix,f); np.add.at(ps,ix,p); np.add.at(cnt,ix,1)
            if k%100==0: print('EXTRACT',split,k,len(loader),flush=True)
    assert (cnt>0).all(); sid=np.asarray(ds.study_list)
    lm=load_label_map(DATA/(split+'.csv')); rows=list(csv.DictReader(open(DATA/(split+'.csv'))))
    gm={r['Study_id']:r['Subject_id'] for r in rows}
    d=dict(study_ids=sid,mean=(sm/cnt[:,None]).astype(np.float32),maximum=mx,prob=(ps/cnt[:,None]).astype(np.float32),count=cnt,y=np.stack([lm[s] for s in sid]),groups=np.asarray([gm[s] for s in sid]))
    np.savez_compressed(target,**d); print('SAVED',split,n,dim,flush=True); return d
tr=extract('train'); va=extract('valid'); hook.remove(); del model
assert not set(tr['groups'])&set(va['groups'])
# Verify exact member identity against trusted valid cache before fitting.
z=np.load(ROOT/'results/batch_20261125_a/_probs_all/valid_all20.npz',allow_pickle=False)
assert np.array_equal(z['study_ids'].astype(str),va['study_ids'])
i05=[k for k in z.files if k.startswith('i05') and k.endswith('__probs')]; assert len(i05)==1
err=float(np.max(np.abs(z[i05[0]]-va['prob']))); assert err<2e-4,err
print('I05_VALID_MAX_ABS',err,flush=True)
table=json.load(open(ROOT/'ops/perclass_w02.json'))['per_class_members']
base=np.column_stack([np.mean([z[m+'__probs'][:,c] for m in table['c'+str(c+1)]],axis=0,dtype=np.float64) for c in range(10)])
assert abs(roc_auc_score(va['y'],base,average='macro')-.8212526)<1e-6
itr,ite=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261029).split(tr['mean'],groups=tr['groups']))
assert not set(tr['groups'][itr])&set(tr['groups'][ite])
def features(d,kind):
    return d['mean'] if kind=='mean' else np.concatenate([d['mean'],d['maximum']-d['mean']],axis=1)
def fit(X,y,offset,lam):
    mu=X.mean(0); sd=np.maximum(X.std(0),.05); xs=((X-mu)/sd).astype(np.float64)
    # Full-batch convex weighted logistic residual, L2 includes intercept.
    w=np.where(y>0,min(10.,(len(y)-y.sum())/max(1.,y.sum())),1.); w=w/w.mean()
    def fun(v):
        zz=offset+xs@v[:-1]+v[-1]
        loss=np.mean(w*(np.logaddexp(0,zz)-y*zz))+.5*lam*(v@v)
        e=w*(expit(zz)-y)/len(y)
        return loss,np.r_[xs.T@e,e.sum()]+lam*v
    res=minimize(fun,np.zeros(xs.shape[1]+1),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-10,'gtol':1e-6})
    assert np.isfinite(res.fun); return mu,sd,res.x,dict(success=bool(res.success),nit=int(res.nit),loss=float(res.fun))
def predict(X,offset,params):
    mu,sd,v,_=params; return expit(offset+((X-mu)/sd)@v[:-1]+v[-1])
report={'design':'train-only group selection; fixed 50% blend; backbone train holdout not independent OOF','job':os.getenv('SLURM_JOB_ID'),'checkpoint_sha256':hashlib.sha256(CKPT.read_bytes()).hexdigest(),'i05_reproduction_max_abs':err,'train_images':30344,'baseline_macro':float(roc_auc_score(va['y'],base,average='macro')),'classes':{}}
new=base.copy()
for c in [0,7]:
    y=tr['y'][:,c]; off=logit(np.clip(tr['prob'][:,c],1e-5,1-1e-5)); ov=logit(np.clip(va['prob'][:,c],1e-5,1-1e-5))
    trials=[]; best=None
    for kind in ['mean','mean_spread']:
        X=features(tr,kind)
        for lam in [1.,.1,.01]:
            par=fit(X[itr],y[itr],off[itr],lam); pred=predict(X[ite],off[ite],par)
            score=float(roc_auc_score(y[ite],pred)); row=dict(kind=kind,l2=lam,train_holdout_auc=score,optimizer=par[3]); trials.append(row)
            print('SELECT',c+1,row,flush=True)
            if best is None or score>best['train_holdout_auc']: best=row
    kind=best['kind']; par=fit(features(tr,kind),y,off,best['l2']); pv=predict(features(va,kind),ov,par)
    new[:,c]=.5*base[:,c]+.5*pv
    np.savez_compressed(OUT/('head_c%d.npz'%(c+1)),mu=par[0],sd=par[1],coef=par[2],kind=kind,l2=best['l2'],valid_prob=pv)
    result=dict(selection=best,refit_optimizer=par[3],trials=trials,baseline_auc=float(roc_auc_score(va['y'][:,c],base[:,c])),i05_auc=float(roc_auc_score(va['y'][:,c],va['prob'][:,c])),head_auc=float(roc_auc_score(va['y'][:,c],pv)),blend_auc=float(roc_auc_score(va['y'][:,c],new[:,c])))
    for group,mask in [('single',va['count']==1),('multi',va['count']>1)]:
        if len(np.unique(va['y'][mask,c]))==2: result[group]=dict(n=int(mask.sum()),baseline=float(roc_auc_score(va['y'][mask,c],base[mask,c])),blend=float(roc_auc_score(va['y'][mask,c],new[mask,c])))
    report['classes'][str(c+1)]=result; print('VALID',c+1,result,flush=True)
report['blend_macro']=float(roc_auc_score(va['y'],new,average='macro'))
(OUT/'study_head_summary.json').write_text(json.dumps(report,indent=2)+'\n')
print('STUDY_HEAD_DONE',report['baseline_macro'],report['blend_macro'],flush=True)
