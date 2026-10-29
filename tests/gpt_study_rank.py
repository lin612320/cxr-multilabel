"""Train-only frozen c8 ranking head; no test access, fixed 50% blend."""
import os
os.environ['OMP_NUM_THREADS']='4'; os.environ['OPENBLAS_NUM_THREADS']='4'
import json,csv
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
R=Path('results/gpt_20261029_a/study_head'); tr=dict(np.load(R/'train_features.npz')); va=dict(np.load(R/'valid_features.npz'))
c=7; y=tr['y'][:,c]; groups=tr['groups']; X=np.concatenate([tr['mean'],tr['maximum']-tr['mean']],1)
V=np.concatenate([va['mean'],va['maximum']-va['mean']],1)
off=logit(np.clip(tr['prob'][:,c],1e-5,1-1e-5)); ov=logit(np.clip(va['prob'][:,c],1e-5,1-1e-5))
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261029).split(X,groups=groups))
assert not set(groups[a])&set(groups[b])
def fit(x,y,g,o,lam,sampling):
    mu=x.mean(0); sd=np.maximum(x.std(0),.05); xs=((x-mu)/sd).astype(np.float64); rng=np.random.default_rng(20261029)
    def draw(label):
        idx=np.flatnonzero(y==label); pr=None
        if sampling=='subject':
            ug,inv,cnt=np.unique(g[idx],return_inverse=True,return_counts=True); pr=1./cnt[inv]; pr=pr/pr.sum()
        return rng.choice(idx,30000,replace=True,p=pr)
    p=draw(1); n=draw(0); dx=xs[p]-xs[n]; dz=o[p]-o[n]
    def fun(w):
        z=dz+dx@w
        return np.logaddexp(0,-z).mean()+.5*lam*(w@w),-dx.T@expit(-z)/len(z)+lam*w
    sol=minimize(fun,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':300,'gtol':1e-6,'ftol':1e-10})
    assert sol.success,sol.message
    return mu,sd,sol.x,{'nit':int(sol.nit),'loss':float(sol.fun)}
def pred(x,o,par): return expit(o+((x-par[0])/par[1])@par[2])
trials=[]; best=None
for sampling in ['study','subject']:
    for lam in [10.,1.,.1]:
        par=fit(X[a],y[a],groups[a],off[a],lam,sampling); score=float(roc_auc_score(y[b],pred(X[b],off[b],par)))
        row=dict(sampling=sampling,l2=lam,train_holdout_auc=score,optimizer=par[3]); trials.append(row); print('RANK_SELECT',row,flush=True)
        if best is None or score>best['train_holdout_auc']: best=row
par=fit(X,y,groups,off,best['l2'],best['sampling']); pv=pred(V,ov,par)
z=np.load('results/batch_20261125_a/_probs_all/valid_all20.npz'); assert np.array_equal(z['study_ids'].astype(str),va['study_ids'])
table=json.load(open('ops/perclass_w02.json'))['per_class_members']['c8']; base=np.mean([z[m+'__probs'][:,c].astype(float) for m in table],axis=0)
result=dict(selection=best,trials=trials,refit=par[3],baseline=float(roc_auc_score(va['y'][:,c],base)),head=float(roc_auc_score(va['y'][:,c],pv)),blend=float(roc_auc_score(va['y'][:,c],.5*(base+pv))),note='train-only head; backbone saw train holdout; fixed .5 blend, no test')
np.savez_compressed(R/'rank_c8.npz',mu=par[0],sd=par[1],coef=par[2],valid_prob=pv)
(R/'rank_summary.json').write_text(json.dumps(result,indent=2)+'\n'); print('RANK_DONE',result,flush=True)
