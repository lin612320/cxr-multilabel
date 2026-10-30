"""Exploratory patient bootstrap for fixed DINO/CNN pairing."""
import os,json,time
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score
from gpt_d_uncertainty import prep,auc
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'
if __name__=='__main__':
    assert os.getenv('SLURM_JOB_ID'); z=np.load(O/'dino_oof.npz'); names=['baseline','dino','pair20','pair50']; rng=np.random.default_rng(20261030); folds=[]
    for f in range(3):
        s=z['fold']==f; g,inv=np.unique(z['groups'][s],return_inverse=True); data={a:prep(z['y'][s],z[a][s]) for a in names}; assert max(abs(auc(data['pair50'],np.ones(s.sum()))-roc_auc_score(z['y'][s],z['pair50'][s],average=None)))<1e-12; folds.append((len(g),inv,data))
    draws={a:[] for a in names[1:]}
    for rep in range(500):
        ds={a:[] for a in names[1:]}
        for n,inv,data in folds:
            w=np.bincount(rng.integers(0,n,n),minlength=n)[inv]; scores={a:auc(v,w) for a,v in data.items()}
            for a in names[1:]: ds[a].append(scores[a]-scores['baseline'])
        for a in names[1:]: draws[a].append(np.mean(ds[a],axis=0))
    out=dict(replicates=500,method='paired patient resampling within fixed folds; mean fold delta versus EffV2S',caveat='exploratory, not adjusted for research-direction selection; training BF16 predictions, not online score',comparisons={})
    for a in names[1:]:
        v=np.asarray(draws[a]); assert np.isfinite(v).all(); out['comparisons'][a]=dict(macro_ci95=np.quantile(v.mean(1),[.025,.975]).tolist(),perclass_ci95=np.quantile(v,[.025,.975],axis=0).T.tolist())
    (O/'dino_patient_uncertainty.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
