"""Paired patient bootstrap within fixed OOF folds; exploratory intervals."""
import os,json,time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_d'
def prep(y,p):
    out=[]
    for j in range(10):
        ix=np.argsort(p[:,j],kind='stable'); v=p[ix,j]; starts=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1]; out.append((ix,y[ix,j].astype(float),starts))
    return out
def auc(items,weights):
    out=[]
    for ix,y,starts in items:
        w=weights[ix]; pos=np.add.reduceat(w*y,starts); neg=np.add.reduceat(w*(1-y),starts); out.append(np.sum(pos*(np.cumsum(neg)-.5*neg))/(pos.sum()*neg.sum()))
    return np.array(out)
if __name__=='__main__':
    assert os.getenv('SLURM_JOB_ID'); result={}; rng=np.random.default_rng(20261030); t=time.time()
    y=rng.integers(0,2,(100,10)); p=rng.integers(0,10,(100,10)); w=rng.random(100); assert np.max(abs(auc(prep(y,p),w)-roc_auc_score(y,p,sample_weight=w,average=None)))<1e-12
    for family,arms in [('fullnetwork',['bce','auc']),('bn_reset',['bce','auc']),('detail',['low','raw']),('detail_global_only',['low','raw'])]:
        path=O/(family+'_oof_comparison.npz')
        if not path.exists(): continue
        z=np.load(path); folds=[]
        for f in range(3):
            sel=z['fold']==f; groups,inv=np.unique(z['groups'][sel],return_inverse=True); folds.append((len(groups),inv,{a:prep(z['y'][sel],z[a][sel]) for a in ['baseline']+arms}))
        draws=[]; base_draws=[]
        for rep in range(300):
            if time.time()>=__import__('datetime').datetime.fromisoformat('2026-10-30T00:45:00+08:00').timestamp(): raise RuntimeError('COMPUTE_DEADLINE_REACHED')
            ds=[]; bs=[]
            for n,inv,data in folds:
                w=np.bincount(rng.integers(0,n,n),minlength=n)[inv]; scores={a:auc(v,w) for a,v in data.items()}; ds.append(scores[arms[1]]-scores[arms[0]]); bs.append(scores[arms[1]]-scores['baseline'])
            draws.append(np.mean(ds,axis=0)); base_draws.append(np.mean(bs,axis=0))
        a=np.asarray(draws); b=np.asarray(base_draws); assert np.isfinite(a).all() and np.isfinite(b).all(); result[family]=dict(replicates=300,method='patients sampled with replacement within each fixed fold; mean fold AUC delta',selection_caveat='exploratory; not adjusted for direction selection or repeated validation',treatment_vs_control_macro_ci95=np.quantile(a.mean(1),[.025,.975]).tolist(),treatment_vs_baseline_macro_ci95=np.quantile(b.mean(1),[.025,.975]).tolist(),treatment_vs_control_perclass_ci95=np.quantile(a,[.025,.975],axis=0).T.tolist()); print('PATIENT_BOOTSTRAP',family,result[family],flush=True)
    result['seconds']=time.time()-t; (O/'paired_patient_uncertainty.json').write_text(json.dumps(result,indent=2))
