"""Subject-group cross-fitting of frozen prediction refiners; CPU Slurm job.
The backbone used official-valid for checkpoint selection, so these are
cross-fitted HEAD diagnostics, not fully independent backbone OOF predictions.
"""
import os
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4'
import csv,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
ROOT=Path.cwd(); OUT=ROOT/'results/gpt_20261029_a/graph'; OUT.mkdir(parents=True,exist_ok=True)
D=Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv'
labels={}; subjects={}
for r in csv.DictReader(D.open()):
    s=r['Study_id']; labels.setdefault(s,np.zeros(10)); subjects[s]=r['Subject_id']
    for t in r['Predict_class'].split(';'):
        if t.strip(): labels[s][int(t)-1]=1
NPZ=ROOT/'results/batch_20261125_a/_probs_all/valid_all20.npz'
f=np.load(NPZ,allow_pickle=False); ids=f['study_ids'].astype(str)
assert len(ids)==len(set(ids))==859 and set(ids)==set(labels)
y=np.array([labels[s] for s in ids]); groups=np.array([subjects[s] for s in ids])
table=json.loads((ROOT/'ops/perclass_w02.json').read_text())['per_class_members']
p=np.stack([np.mean([f[m+'__probs'][:,j].astype(float) for m in table[f'c{j+1}']],axis=0) for j in range(10)],axis=1)
z=np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
alpha=.3; mask=1-np.eye(10)
def auc(y,s):
    return np.array([roc_auc_score(y[:,j],s[:,j]) if len(np.unique(y[:,j]))==2 else np.nan for j in range(10)])
base=auc(y,z); assert abs(base.mean()-.8212526)<1e-6

def bce_value_grad(a,P,Z,Y,weights):
    a=a*mask; q=Z+alpha*P@a; positive=Y*weights
    value=np.mean((1-Y)*np.logaddexp(0,q)+positive*np.logaddexp(0,-q))
    residual=expit(q)*(1-Y+positive)-positive
    grad=alpha*P.T@residual/Y.size
    return value,grad*mask

def fit_bce(P,Z,Y,lam,weighted):
    weights=np.clip((len(Y)-Y.sum(0))/np.maximum(Y.sum(0),1),1,10) if weighted else np.ones(10)
    curvature=np.max(1-Y+Y*weights)
    L=alpha**2*np.linalg.norm(P,2)**2*curvature/(4*Y.size)
    step=1/max(L,1e-6); a=np.zeros((10,10)); v=a.copy(); t=1.
    for it in range(2000):
        _,g=bce_value_grad(v,P,Z,Y,weights)
        u=v-step*g; nxt=np.sign(u)*np.maximum(abs(u)-step*lam,0)*mask
        change=np.max(abs(nxt-a)); nt=(1+np.sqrt(1+4*t*t))/2
        v=nxt+(t-1)/nt*(nxt-a); a=nxt; t=nt
        if it>30 and change<1e-8: break
    return a,{'iterations':it+1,'last_change':float(change),'nonzero':int((abs(a)>1e-7).sum())}

def fit_pair(P,Z,Y,lam,seed):
    rng=np.random.default_rng(seed); a=np.zeros((10,10)); states=[]
    for j in (0,7):
        pos=np.flatnonzero(Y[:,j]==1); neg=np.flatnonzero(Y[:,j]==0)
        assert len(pos)>0 and len(neg)>0
        n=min(15000,len(pos)*len(neg)); ip=rng.choice(pos,n); inn=rng.choice(neg,n)
        cols=np.array([k for k in range(10) if k!=j]); X=alpha*(P[ip][:,cols]-P[inn][:,cols]); b=Z[ip,j]-Z[inn,j]
        def fun(w):
            s=b+X@w
            return float(np.logaddexp(0,-s).mean()+.5*lam*(w@w)), -X.T@expit(-s)/len(s)+lam*w
        fit=minimize(fun,np.zeros(9),jac=True,method='L-BFGS-B',options={'maxiter':300,'ftol':1e-12,'gtol':1e-8})
        a[cols,j]=fit.x; states.append({'class':j+1,'success':bool(fit.success),'iterations':int(fit.nit)})
    return a,{'pair_fits':states}

# Independent numerical check of the analytical BCE gradient.
rng=np.random.default_rng(47); A=rng.normal(0,.01,(10,10))*mask
v,g=bce_value_grad(A,p[:23],z[:23],y[:23],np.ones(10)); eps=1e-5
Ap=A.copy(); Am=A.copy(); Ap[2,7]+=eps; Am[2,7]-=eps
num=(bce_value_grad(Ap,p[:23],z[:23],y[:23],np.ones(10))[0]-bce_value_grad(Am,p[:23],z[:23],y[:23],np.ones(10))[0])/(2*eps)
assert abs(num-g[2,7])<1e-7
assert np.array_equal(z+alpha*p@np.zeros((10,10)),z)
configs=[('graph_bce_l1_1e3',.001,False),('graph_weighted_l1_1e3',.001,True),('graph_weighted_l1_1e4',.0001,True),('pair_c1c8_l2_1e2',.01,None),('pair_c1c8_l2_1e3',.001,None)]
seeds=[20261029,20261030,20261031]
summary={'baseline_macro':float(base.mean()),'baseline_per_class':base.tolist(),'positive_studies':y.sum(0).astype(int).tolist(),'positive_subjects':[len(set(groups[y[:,j]==1])) for j in range(10)],'alpha':alpha,'primary':'graph_weighted_l1_1e3','evaluation_note':'Subject-disjoint head cross-fitting; backbone and baseline table previously selected on official valid. Exploratory candidate screening, not independent validation or online-gain prediction. No lambda/epoch selected on outer held-out labels.','runs':[]}
print('BASE',summary['baseline_macro'],'positive_subjects',summary['positive_subjects'],flush=True)
for seed in seeds:
    splitter=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
    folds=list(splitter.split(p,y[:,0].astype(int)*2+y[:,7].astype(int),groups))
    for name,lam,weighted in configs:
        oof=np.zeros_like(z); foldstats=[]; coeff=[]
        for k,(tr,va) in enumerate(folds):
            assert not set(groups[tr])&set(groups[va])
            if weighted is None: a,state=fit_pair(p[tr],z[tr],y[tr],lam,seed+k)
            else: a,state=fit_bce(p[tr],z[tr],y[tr],lam,weighted)
            assert np.isfinite(a).all() and np.all(np.diag(a)==0)
            oof[va]=z[va]+alpha*p[va]@a; coeff.append(a)
            da=auc(y[va],oof[va])-auc(y[va],z[va])
            foldstats.append({'fold':k,'train_subjects':len(set(groups[tr])),'valid_subjects':len(set(groups[va])),'delta_macro':float(np.nanmean(da)),'delta_c1':float(da[0]),'delta_c8':float(da[7]),'optimizer':state})
        score=auc(y,oof); delta=score-base
        record={'name':name,'seed':seed,'macro':float(score.mean()),'delta_macro':float(delta.mean()),'auc_per_class':score.tolist(),'delta_per_class':delta.tolist(),'folds':foldstats}
        summary['runs'].append(record)
        np.savez_compressed(OUT/f'{name}_{seed}.npz',oof_logits=oof,A=np.array(coeff))
        (OUT/'graph_oof_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(name,seed,'macro',round(score.mean(),7),'delta',round(delta.mean(),7),'c1',round(delta[0],7),'c8',round(delta[7],7),'folds',[round(v['delta_macro'],6) for v in foldstats],flush=True)
print('GRAPH_OOF_DONE',flush=True)
