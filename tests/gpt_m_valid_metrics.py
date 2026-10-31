"""Standalone paired official-valid report, independent of deployment module names."""
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score
from gpt_h_evaluate import WeightedAUC
def evaluate(y,baseline,candidate,groups):
    counts=Counter(groups);eq=np.array([1/counts[g] for g in groups]);b=roc_auc_score(y,baseline,average=None);c=roc_auc_score(y,candidate,average=None)
    be=roc_auc_score(y,baseline,average=None,sample_weight=eq);ce=roc_auc_score(y,candidate,average=None,sample_weight=eq);a,z=WeightedAUC(y,baseline),WeightedAUC(y,candidate)
    np.testing.assert_allclose(a(eq),be,rtol=0,atol=2e-12);np.testing.assert_allclose(z(eq),ce,rtol=0,atol=2e-12)
    unique,inv=np.unique(groups,return_inverse=True);rng=np.random.default_rng(20261031);draws=[]
    for _ in range(1000):
        w=np.bincount(rng.integers(len(unique),size=len(unique)),minlength=len(unique))[inv];v=z(w)-a(w)
        if np.isfinite(v).all():draws.append(v)
    draws=np.array(draws);assert len(draws)>=950
    return dict(baseline_macro=float(b.mean()),candidate_macro=float(c.mean()),delta=float((c-b).mean()),baseline_per_class=b.tolist(),candidate_per_class=c.tolist(),per_class_delta=(c-b).tolist(),equal_patient_delta=float((ce-be).mean()),bootstrap=dict(requested=1000,valid=len(draws),unit='paired patient clusters',macro_ci95=np.quantile(draws.mean(1),[.025,.975]).tolist(),per_class_ci95=np.quantile(draws,[.025,.975],axis=0).T.tolist()),caveat='Repeated official valid is exploratory; not independent online gain evidence')
