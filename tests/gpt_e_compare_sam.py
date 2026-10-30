"""SAM fixed-budget patient OOF versus initial and shorter DINO; exploratory."""
import os,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from gpt_d_uncertainty import prep,auc
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'
def score(y,p): return dict(macro=float(roc_auc_score(y,p)),per_class=roc_auc_score(y,p,average=None).tolist())
def main():
    assert os.getenv('SLURM_JOB_ID'); z=np.load(O/'foundation_oof.npz'); d={k:z[k] for k in z.files}; idx={s:i for i,s in enumerate(z['study_ids'])}; p=np.full_like(z['eff'],np.nan)
    for f in range(3):
        q=np.load(O/'production/sam/oof'/('fold'+str(f))/'predictions.npz'); rows=np.array([idx[s] for s in q['study_ids']]); assert np.array_equal(z['y'][rows],q['y']) and np.all(z['fold'][rows]==f); p[rows]=q['probs']
    assert np.isfinite(p).all(); d.update(sam=p,eff_sam=.5*d['eff']+.5*p); names=['eff','eff_dino','eff_short','eff_sam']; report=dict(folds=[],pooled={k:score(d['y'],d[k]) for k in names},recipe_audit=json.load(open(O/'sam_recipe_audit.json')),caveat='Exploratory selection after DINO overfitting. Same optimizer updates as initial five epochs; extra SAM backward compute, no equal-compute claim. No old seven-member OOF and no online result.'); folds=[]
    for f in range(3):
        sel=d['fold']==f; report['folds'].append(dict(fold=f,**{k:score(d['y'][sel],d[k][sel]) for k in names})); groups,inv=np.unique(d['groups'][sel],return_inverse=True); folds.append((len(groups),inv,{k:prep(d['y'][sel],d[k][sel]) for k in names}))
    pairs=[('eff_sam','eff_dino'),('eff_sam','eff_short'),('eff_sam','eff')]; draws={a+'_minus_'+b:[] for a,b in pairs}; rng=np.random.default_rng(20261030)
    for rep in range(500):
        scores=[]
        for n,inv,prepared in folds:
            w=np.bincount(rng.integers(0,n,n),minlength=n)[inv]; scores.append({k:auc(v,w) for k,v in prepared.items()})
        for a,b in pairs: draws[a+'_minus_'+b].append(np.mean([s[a]-s[b] for s in scores],axis=0))
    report['bootstrap']={}
    for a,b in pairs:
        x=np.asarray(draws[a+'_minus_'+b]); ds=[r[a]['macro']-r[b]['macro'] for r in report['folds']]; report['bootstrap'][a+'_minus_'+b]=dict(fold_deltas=ds,mean_fold_delta=float(np.mean(ds)),macro_ci95=np.quantile(x.mean(1),[.025,.975]).tolist(),per_class_ci95=np.quantile(x,[.025,.975],axis=0).T.tolist())
    z=np.load(O/'foundation_valid.npz'); v={k:z[k] for k in z.files}; q=np.load(O/'production/sam/full/fold0/predictions.npz'); assert np.array_equal(v['study_ids'],q['study_ids']) and np.array_equal(v['y'],q['y']); v.update(sam=q['probs'].astype(float),eff_sam=.5*v['eff']+.5*q['probs']); report['valid']={k:score(v['y'],v[k]) for k in names+['original77']}; np.savez_compressed(O/'foundation_oof.npz',**d); np.savez_compressed(O/'foundation_valid.npz',**v); (O/'sam_comparison.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
