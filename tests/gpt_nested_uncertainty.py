"""Descriptive patient bootstrap on reused nested OOF: not selection-corrected."""
import os,json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpt_c_research_common import R,guard
assert os.getenv('SLURM_JOB_ID'); O=R/'results/gpt_20261029_c/oof'; d=np.load(O/'oof_predictions.npz'); n=np.load(O/'nested_predictions.npz'); rank=np.load(O/'rank_predictions.npz'); sp=np.load(O/'spatial/predictions.npz'); ids=d['study_ids']; assert all(np.array_equal(ids,z['study_ids']) for z in [n,rank,sp]); y=d['y'][:,7]; base=d['probs'][:,7]; fold=d['fold']; groups,gi=np.unique(d['groups'],return_inverse=True); methods=dict(graph=n['graph'][:,7],tree=n['tree'][:,7],rank=rank['nested'][:,7],spatial=sp['spatial'][:,7] if sp['spatial'].ndim==2 else sp['spatial'],combined=sp['combined'][:,7] if sp['combined'].ndim==2 else sp['combined']); rng=np.random.default_rng(20261029); samples={k:[] for k in methods}; folded={k:[] for k in methods}
for b in range(500):
    guard(); counts=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups)); w=counts[gi]; ba=roc_auc_score(y,base,sample_weight=w); local_base=[roc_auc_score(y[fold==f],base[fold==f],sample_weight=w[fold==f]) for f in range(3)]
    for k,p in methods.items():
        samples[k].append(float(roc_auc_score(y,p,sample_weight=w)-ba)); folded[k].append(float(np.mean([roc_auc_score(y[fold==f],p[fold==f],sample_weight=w[fold==f])-local_base[f] for f in range(3)])))
report=dict(replicates=500,seed=20261029,patients=len(groups),studies=len(y),warning='Exploratory repeated OOF evaluation; intervals do not correct model/direction selection or guarantee online transfer',methods={k:dict(pooled_delta=float(roc_auc_score(y,p)-roc_auc_score(y,base)),pooled_patient_ci95=np.quantile(samples[k],[.025,.975]).tolist(),mean_fold_patient_ci95=np.quantile(folded[k],[.025,.975]).tolist()) for k,p in methods.items()}); (O/'nested_uncertainty.json').write_text(json.dumps(report,indent=2)); print('NESTED_BOOTSTRAP_DONE',report,flush=True)
