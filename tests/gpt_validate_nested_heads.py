"""Nested cross-fitting: head training features exclude every outer held-out patient.
Three outer backbones train on 2/3 patients; three inner backbones on 1/3.
Fixed heads as preregistered; fixed epoch06; no official valid selection here.
"""
import os,sys,json
from pathlib import Path
import numpy as np
import torch
from sklearn.base import BaseEstimator,ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpt_c_research_common import R,guard
assert os.getenv('SLURM_JOB_ID'); torch.set_num_threads(4); O=R/'results/gpt_20261029_c/oof'; I=R/'results/gpt_20261029_c/oof_inner'
d=np.load(O/'oof_predictions.npz'); inner=np.load(I/'inner_predictions.npz'); ids=d['study_ids']; P=d['probs'].astype(np.float64); Y=d['y'].astype(np.float64); fold=d['fold']; groups=d['groups']; IP=inner['probs']; assert np.array_equal(ids,inner['study_ids']) and np.array_equal(Y,inner['y']); inner_folds=json.load(open(R/'tests/gpt_inner3_20261029.json'))['folds']
for f in range(3):
    assert set(inner_folds[f]['train_studies'])==set(ids[fold==f]); assert np.isfinite(IP[f,fold!=f]).all() and np.isnan(IP[f,fold==f]).all(); assert not set(groups[fold==f])&set(groups[fold!=f])
mask=1-torch.eye(10,dtype=torch.float64)
def refine(p,A):
    e=torch.exp((.3*(p@(A*mask))).clamp(-30,30)); return p*e/(1-p+p*e)
def graphfit(p,y):
    p=torch.from_numpy(p); y=torch.from_numpy(y); A=torch.zeros((10,10),dtype=torch.float64,requires_grad=True); opt=torch.optim.Adam([A],lr=.03); pw=((len(y)-y.sum(0))/y.sum(0)).clamp(max=10)
    for step in range(600):
        guard(); q=refine(p,A).clamp(1e-9,1-1e-9); loss=-(pw*y*q.log()+(1-y)*torch.log1p(-q)).mean()+.001*(A*mask).abs().sum(); assert torch.isfinite(loss); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): A.mul_(mask)
    return A.detach()
EPS=float(np.finfo(np.float32).eps)
class FrozenInit(ClassifierMixin,BaseEstimator):
    def fit(self,X,y,sample_weight=None): self.classes_=np.array([0,1]); return self
    def predict_proba(self,X):
        p=np.clip(np.asarray(X)[:,7].astype(float),EPS,1-EPS); return np.column_stack([1-p,p])
graph=P.copy(); tree=P.copy(); trials=[]
for f in range(3):
    guard(); it=np.where(fold!=f)[0]; iv=np.where(fold==f)[0]; trainP=np.full_like(P,np.nan)
    for g in range(3):
        if g==f: continue
        h=3-f-g; assert h not in [f,g]; trainP[fold==g]=IP[h,fold==g]
        assert not set(inner_folds[h]['train_studies'])&set(ids[iv]); assert not set(inner_folds[h]['train_studies'])&set(ids[fold==g])
    assert np.isfinite(trainP[it]).all(); A=graphfit(trainP[it],Y[it]); graph[iv]=refine(torch.from_numpy(P[iv]),A).numpy()
    m=GradientBoostingClassifier(init=FrozenInit(),n_estimators=64,learning_rate=.03,max_depth=2,min_samples_leaf=128,subsample=1.,random_state=20261029,n_iter_no_change=None); yy=Y[it,7].astype(int); pw=min(10.,float((len(yy)-yy.sum())/yy.sum())); m.fit(trainP[it].astype(np.float32),yy,sample_weight=np.where(yy>0,pw,1.)); tree[iv,7]=m.predict_proba(P[iv].astype(np.float32))[:,1]
    row=dict(fold=f,train_studies=len(it),heldout_studies=len(iv),baseline_macro=float(roc_auc_score(Y[iv],P[iv])),graph_macro=float(roc_auc_score(Y[iv],graph[iv])),baseline_c8=float(roc_auc_score(Y[iv,7],P[iv,7])),graph_c8=float(roc_auc_score(Y[iv,7],graph[iv,7])),tree_c8=float(roc_auc_score(Y[iv,7],tree[iv,7]))); trials.append(row); print('NESTED_FOLD_DONE',row,flush=True)
report=dict(job=os.getenv('SLURM_JOB_ID'),design='nested patient cross-fitting; outer and inner ImageNet initializations; fixed epoch06; fold-only normalization; fixed refiner configs',nested=True,studies=len(P),trials=trials,baseline_macro=float(roc_auc_score(Y,P)),graph_macro=float(roc_auc_score(Y,graph)),baseline_c8=float(roc_auc_score(Y[:,7],P[:,7])),graph_c8=float(roc_auc_score(Y[:,7],graph[:,7])),tree_c8=float(roc_auc_score(Y[:,7],tree[:,7])))
np.savez_compressed(O/'nested_predictions.npz',study_ids=ids,graph=graph,tree=tree); (O/'nested_summary.json').write_text(json.dumps(report,indent=2)); print('NESTED_DONE',report,flush=True)
