from pathlib import Path
import json,numpy as np
from sklearn.metrics import roc_auc_score
r=Path(__file__).resolve().parents[1];o=r/'results/gpt_20261030_g';f=r/'results/gpt_20261030_f'
z=np.load(f/'candidates/17_pool20_c1/same_device_valid.npz');g=np.load(f/'recovered_pool_valid.npz');assert np.array_equal(z['study_ids'],g['study_ids']);_,inv,n=np.unique(g['groups'],return_inverse=True,return_counts=True);w=1/n[inv]
d=roc_auc_score(z['y'],z['candidate'],sample_weight=w,average=None)-roc_auc_score(z['y'],z['baseline'],sample_weight=w,average=None)
assert abs(d.mean()-(-.003033506489173221))<1e-12
t=np.load(r/'results/gpt_20261029_c/oof/oof_predictions.npz');u,counts=np.unique(t['groups'],return_counts=True);order=np.sort(counts)[::-1];top=int(np.ceil(len(u)*.2))
x=dict(weighted_delta=d.tolist(),weighted_macro_delta=float(d.mean()),sklearn_crosscheck_pass=True,train_studies=len(t['groups']),train_patients=len(u),train_top20pct_patients_study_fraction=float(order[:top].sum()/order.sum()),train_studies_per_patient_quantiles=np.quantile(counts,[0,.5,.9,.95,.99,1]).tolist())
(o/'independent_sklearn_audit.json').write_text(json.dumps(x,indent=2));print(json.dumps(x),flush=True)
