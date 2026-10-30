"""Fixed architecture-diversity comparisons using deployment FP16 predictions."""
import os,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from gpt_d_uncertainty import prep,auc
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'
def score(y,p): return dict(macro=float(roc_auc_score(y,p)),per_class=roc_auc_score(y,p,average=None).tolist())
def forms(e,d,s): return dict(eff=e,dino=d,siglip=s,eff_dino=.5*e+.5*d,eff_siglip=.5*e+.5*s,triple=(e+d+s)/3.)
def main():
    assert os.getenv('SLURM_JOB_ID'); old=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz'); ids=old['study_ids']; y=old['y']; idx={s:i for i,s in enumerate(ids)}; arrays={}
    for name,folder in [('dino','initial'),('siglip','siglip')]:
        p=np.full_like(old['probs'],np.nan)
        for f in range(3):
            z=np.load(O/'production'/folder/'oof'/('fold'+str(f))/'predictions.npz'); rows=np.array([idx[s] for s in z['study_ids']]); assert np.array_equal(y[rows],z['y']) and np.all(old['fold'][rows]==f); p[rows]=z['probs']
        assert np.isfinite(p).all(); arrays[name]=p.astype(float)
    a=forms(old['probs'].astype(float),arrays['dino'],arrays['siglip']); report=dict(precision='DINO/SigLIP FP16 production, study mean float64 then float32; existing Eff fold predictions',folds=[],pooled={k:score(y,p) for k,p in a.items()},caveat='No old seven-member ensemble OOF exists; improvements here are versus the fold-specific Eff baseline. Exploratory direction selection, not online proof.')
    for f in range(3):
        sel=old['fold']==f; report['folds'].append(dict(fold=f,**{k:score(y[sel],p[sel]) for k,p in a.items()}))
    pairs=[('eff_dino','eff'),('eff_siglip','eff_dino'),('triple','eff_dino'),('triple','eff')]; rng=np.random.default_rng(20261030); folds=[]
    for f in range(3):
        sel=old['fold']==f; groups,inv=np.unique(old['groups'][sel],return_inverse=True); folds.append((len(groups),inv,{k:prep(y[sel],p[sel]) for k,p in a.items()}))
    draws={u+'_minus_'+v:[] for u,v in pairs}
    for rep in range(500):
        scores=[]
        for n,inv,data in folds:
            w=np.bincount(rng.integers(0,n,n),minlength=n)[inv]; scores.append({k:auc(v,w) for k,v in data.items()})
        for u,v in pairs: draws[u+'_minus_'+v].append(np.mean([s[u]-s[v] for s in scores],axis=0))
    report['paired_patient_bootstrap']={}
    for u,v in pairs:
        vals=np.asarray(draws[u+'_minus_'+v]); deltas=[f[u]['macro']-f[v]['macro'] for f in report['folds']]; report['paired_patient_bootstrap'][u+'_minus_'+v]=dict(mean_fold_delta=float(np.mean(deltas)),fold_deltas=deltas,macro_ci95=np.quantile(vals.mean(1),[.025,.975]).tolist(),per_class_ci95=np.quantile(vals,[.025,.975],axis=0).T.tolist(),replicates=500)
    np.savez_compressed(O/'foundation_oof.npz',study_ids=ids,y=y,groups=old['groups'],fold=old['fold'],**a)
    V=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); d=np.load(O/'production/initial/full/fold0/predictions.npz'); s=np.load(O/'production/siglip/full/fold0/predictions.npz'); assert np.array_equal(V['study_ids'],d['study_ids']) and np.array_equal(d['study_ids'],s['study_ids']) and np.array_equal(d['y'],s['y']); vy=d['y']; e=V['i05_efficientnetv2s_full_e6_grouped_hflip_s7__probs'].astype(float); full=forms(e,d['probs'].astype(float),s['probs'].astype(float)); table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
    full['original77']=np.column_stack([np.mean([V[m+'__probs'][:,j].astype(float) for m in table['c'+str(j+1)]],axis=0) for j in range(10)])
    for name in ['dino','siglip']: full['swap_w02_'+name]=np.column_stack([np.mean([(full[name] if m.startswith('w02_') else V[m+'__probs'])[:,j].astype(float) for m in table['c'+str(j+1)]],axis=0) for j in range(10)])
    assert abs(roc_auc_score(vy,full['original77'])-.821252588854024)<1e-9; report['valid']={k:score(vy,p) for k,p in full.items()}; np.savez_compressed(O/'foundation_valid.npz',study_ids=d['study_ids'],y=vy,**full); (O/'foundation_comparison.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
