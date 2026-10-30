"""Round E: fixed official-metadata residual, strict nested patient cross-validation.
No test reading during fitting; no ID, label, or test statistics as features.
"""
import os,sys,csv,json,time,hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'; DATA=Path.home()/'projects/cxr-data/extracted/cxr_first'
DEADLINE=datetime.fromisoformat('2026-10-30T11:40:00+08:00').timestamp()
NAMES=['view_AP','view_PA','view_LATERAL','view_LL','view_OTHER','view_missing','orientation_Erect','orientation_Recumbent','orientation_OTHER','orientation_missing','log_count','log_rows_mean','log_cols_mean','log_aspect_mean','log_rows_sd','log_cols_sd','has_AP','has_PA','has_lateral','has_recumbent']
def guard():
    if time.time()>DEADLINE: raise RuntimeError('COMPUTE_DEADLINE_REACHED')
def metadata(path,ids):
    rows=list(csv.DictReader(open(path))); assert all(k in rows[0] for k in ['Study_id','ViewPosition','PatientOrientation','Rows','Columns']); groups={str(s):[] for s in ids}
    for r in rows:
        if r['Study_id'] in groups: groups[r['Study_id']].append(r)
    out=[]
    for sid in ids:
        rr=groups[str(sid)]; assert rr
        v=[]; ori=[]; sz=[]
        for r in rr:
            a=r['ViewPosition'].strip().upper(); a='PA' if a=='PA LLD' else a; v.append(['AP','PA','LATERAL','LL','OTHER',''].index(a if a in ['AP','PA','LATERAL','LL',''] else 'OTHER'))
            b=r['PatientOrientation'].strip(); ori.append(['Erect','Recumbent','OTHER',''].index(b if b in ['Erect','Recumbent',''] else 'OTHER'))
            h=float(r['Rows']); w=float(r['Columns']); assert h>0 and w>0; sz.append([np.log(h),np.log(w),np.log(h/w)])
        a=np.asarray(sz); out.append(np.r_[np.bincount(v,minlength=6)/len(v),np.bincount(ori,minlength=4)/len(ori),np.log1p(len(rr)),a.mean(0),a.std(0)[:2],0 in v,1 in v,2 in v or 3 in v,1 in ori])
    out=np.array(out,float); assert out.shape==(len(ids),len(NAMES)) and np.isfinite(out).all(); return out

def fit(X,P,Y,kind='residual'):
    mu=X.mean(0); sd=np.maximum(X.std(0),.1); x=(X-mu)/sd; weights=[]; status=[]
    for c in range(10):
        guard(); z=logit(np.clip(P[:,c],1e-6,1-1e-6)) if kind=='residual' else np.zeros(len(X)); y=Y[:,c]
        def fun(v):
            h=x@v[:-1]; t=np.tanh(h); residual=.75*t if kind=='residual' else h; score=z+residual+v[-1]; e=expit(score)-y
            loss=np.mean(np.logaddexp(0,score)-y*score)+.005*np.sum(v[:-1]**2)
            grad=np.r_[x.T@(e*(.75*(1-t*t) if kind=='residual' else 1))/len(y)+.01*v[:-1],e.mean()]; return loss,grad
        res=minimize(fun,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',options=dict(maxiter=250,ftol=1e-11,gtol=1e-7)); assert np.isfinite(res.fun); weights.append(res.x.tolist()); status.append(dict(success=bool(res.success),iterations=int(res.nit),loss=float(res.fun)))
    return dict(kind=kind,features=NAMES,mu=mu.tolist(),sd=sd.tolist(),weights=weights,l2=.01,bound=.75,optimizer=status)
def predict(X,P,h):
    x=(X-np.asarray(h['mu']))/np.asarray(h['sd']); w=np.asarray(h['weights']); r=x@w[:,:-1].T
    if h['kind']=='residual': return expit(logit(np.clip(P,1e-6,1-1e-6))+.75*np.tanh(r))
    return expit(r+w[:,-1])
def score(y,p): return dict(macro=float(roc_auc_score(y,p)),per_class=roc_auc_score(y,p,average=None).tolist())
def run():
    assert os.getenv('SLURM_JOB_ID'); guard(); dest=O/'metadata'; dest.mkdir(exist_ok=True,parents=True)
    d=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz'); inn=np.load(R/'results/gpt_20261029_c/oof_inner/inner_predictions.npz'); P=d['probs'].astype(float); Y=d['y']; fold=d['fold']; ids=d['study_ids']; groups=d['groups']; IP=inn['probs']; assert np.array_equal(ids,inn['study_ids']) and np.array_equal(Y,inn['y']); X=metadata(DATA/'train.csv',ids)
    report=dict(job=os.getenv('SLURM_JOB_ID'),design='fixed 20 official metadata features; bounded logit residual .75; L2 .01; nested outer 3 patient folds; original backbone OOF, NOT old 7-member ensemble OOF',train_studies=len(ids),train_images=30344,features=NAMES,baseline=score(Y,P),folds=[],source_data_sha256=hashlib.sha256((DATA/'train.csv').read_bytes()).hexdigest(),no_test_reads=True)
    pred={k:np.zeros_like(P) for k in ['residual','metadata_only']}
    for f in range(3):
        it=np.flatnonzero(fold!=f); iv=np.flatnonzero(fold==f); assert not set(groups[it])&set(groups[iv]); train=np.full_like(P,np.nan)
        for g in range(3):
            if g!=f: train[fold==g]=IP[3-f-g,fold==g]
        assert np.isfinite(train[it]).all()
        row=dict(fold=f,baseline=score(Y[iv],P[iv]))
        for kind in pred:
            h=fit(X[it],train[it],Y[it],kind); pred[kind][iv]=predict(X[iv],P[iv],h); row[kind]=score(Y[iv],pred[kind][iv]); (dest/('fold'+str(f)+'_'+kind+'.json')).write_text(json.dumps(h,indent=2))
        report['folds'].append(row); print('META_FOLD',json.dumps(row),flush=True)
    report['pooled']={k:score(Y,v) for k,v in pred.items()}; report['mean_fold_delta']={k:float(np.mean([r[k]['macro']-r['baseline']['macro'] for r in report['folds']])) for k in pred}
    Z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); V=np.load(R/'results/gpt_20261029_b/spatial/valid_meta.npz'); assert np.array_equal(Z['study_ids'],V['study_ids']); XV=metadata(DATA/'valid.csv',V['study_ids']); RID='i05_efficientnetv2s_full_e6_grouped_hflip_s7'; PV=Z[RID+'__probs']; T=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; base=np.column_stack([np.mean([Z[m+'__probs'][:,c].astype(float) for m in T['c'+str(c+1)]],axis=0) for c in range(10)]); assert abs(roc_auc_score(V['y'],base)-.821252588854024)<1e-9
    h=fit(X,P,Y); (dest/'head.json').write_text(json.dumps(h,indent=2)); valid=predict(XV,PV,h); ensemble=predict(XV,base,h); report['valid']=dict(single_before=score(V['y'],PV),single_after=score(V['y'],valid),ensemble_before=score(V['y'],base),ensemble_after=score(V['y'],ensemble),caveat='reused official valid; ensemble residual transfer has no complete ensemble OOF')
    (dest/'summary.json').write_text(json.dumps(report,indent=2)); np.savez_compressed(dest/'predictions.npz',study_ids=ids,y=Y,groups=groups,fold=fold,baseline=P,**pred,valid_ids=V['study_ids'],valid_single=valid,valid_ensemble=ensemble); print('META_DONE',json.dumps(report),flush=True)
    from gpt_d_uncertainty import prep,auc
    rng=np.random.default_rng(20261030); boot=[]; fdata=[]
    for f in range(3):
        sel=fold==f; gg,inv=np.unique(groups[sel],return_inverse=True); fdata.append((len(gg),inv,prep(Y[sel],P[sel]),prep(Y[sel],pred['residual'][sel])))
    for rep in range(300):
        guard(); ds=[]
        for n,inv,b,r in fdata:
            w=np.bincount(rng.integers(0,n,n),minlength=n)[inv]; ds.append(auc(r,w)-auc(b,w))
        boot.append(np.mean(ds,axis=0))
    b=np.array(boot); report['bootstrap']=dict(replicates=300,unit='patient within fold; mean fold delta',macro_ci95=np.quantile(b.mean(1),[.025,.975]).tolist(),perclass_ci95=np.quantile(b,[.025,.975],axis=0).T.tolist(),exploratory=True); (dest/'summary.json').write_text(json.dumps(report,indent=2)); print('META_BOOTSTRAP',report['bootstrap'],flush=True)
if __name__=='__main__': run()
