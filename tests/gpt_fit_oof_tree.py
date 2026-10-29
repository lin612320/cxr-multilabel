"""One fixed nonlinear label-evidence control, trained on new backbone OOF data.
This is NOT a new search over historical ensemble weights. Head CV is not nested.
"""
import os,sys,json
from pathlib import Path
import numpy as np
from sklearn.base import BaseEstimator,ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpt_c_research_common import R,guard
assert os.getenv('SLURM_JOB_ID'); O=R/'results/gpt_20261029_c/oof'; d=np.load(O/'oof_predictions.npz'); X=d['probs'].astype(np.float32); y=d['y'][:,7].astype(int); groups=d['groups']; fold=d['fold']; EPS=float(np.finfo(np.float32).eps)
class FrozenInit(ClassifierMixin,BaseEstimator):
    def fit(self,X,y,sample_weight=None): self.classes_=np.array([0,1]); return self
    def predict_proba(self,X):
        p=np.clip(np.asarray(X)[:,7].astype(float),EPS,1-EPS); return np.column_stack([1-p,p])
def fit(ii):
    guard(); m=GradientBoostingClassifier(init=FrozenInit(),n_estimators=64,learning_rate=.03,max_depth=2,min_samples_leaf=128,subsample=1.,random_state=20261029,n_iter_no_change=None)
    pw=min(10.,float((len(ii)-y[ii].sum())/y[ii].sum())); m.fit(X[ii],y[ii],sample_weight=np.where(y[ii]>0,pw,1.)); return m
cross=np.zeros(len(y)); trials=[]
for f in range(3):
    it=np.where(fold!=f)[0]; iv=np.where(fold==f)[0]; assert not set(groups[it])&set(groups[iv]); m=fit(it); cross[iv]=m.predict_proba(X[iv])[:,1]; row=dict(fold=f,baseline=float(roc_auc_score(y[iv],X[iv,7])),refined=float(roc_auc_score(y[iv],cross[iv]))); trials.append(row); print('OOF_TREE_FOLD',row,flush=True)
m=fit(np.arange(len(y))); trees=[]
for estimator in m.estimators_[:,0]:
    t=estimator.tree_; trees.append(dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),threshold=t.threshold.tolist(),value=t.value[:,0,0].tolist()))
head=dict(design='c8 logit residual from fixed 64 depth2 trees; 10 label probabilities only',learning_rate=.03,init_epsilon=EPS,trees=trees)
def portable(P):
    P=np.asarray(P,dtype=np.float32); p=np.clip(P[:,7].astype(float),EPS,1-EPS); z=np.log(p/(1-p)); n=len(P)
    for t in trees:
        left=np.asarray(t['left']); right=np.asarray(t['right']); feat=np.asarray(t['feature']); threshold=np.asarray(t['threshold']); value=np.asarray(t['value']); nodes=np.zeros(n,np.int64)
        while (left[nodes]>=0).any():
            rows=np.where(left[nodes]>=0)[0]; cur=nodes[rows]; nodes[rows]=np.where(P[rows,feat[cur]]<=threshold[cur],left[cur],right[cur])
        z+=.03*value[nodes]
    return 1/(1+np.exp(-z))
Z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); V=np.load(R/'results/gpt_20261029_b/spatial/valid_meta.npz'); rid='i05_efficientnetv2s_full_e6_grouped_hflip_s7'; P=Z[rid+'__probs']; pv=portable(P); err=float(abs(pv-m.predict_proba(P)[:,1]).max()); assert err<1e-12,err
assert float(abs(portable(X)-m.predict_proba(X)[:,1]).max())<1e-12
T=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; base=np.column_stack([np.mean([Z[r+'__probs'][:,j].astype(float) for r in T['c'+str(j+1)]],axis=0) for j in range(10)]); assert abs(roc_auc_score(V['y'],base)-.821252588854024)<1e-9
new=base.copy(); new[:,7]+=(pv-P[:,7].astype(float))/len(T['c8']); report=dict(job=os.getenv('SLURM_JOB_ID'),design=head['design'],base_oof=True,nested_cv=False,trials=trials,oof_c8=float(roc_auc_score(y,X[:,7])),meta_crossfit_c8=float(roc_auc_score(y,cross)),valid_single_c8=float(roc_auc_score(V['y'][:,7],pv)),valid_ensemble_c8=float(roc_auc_score(V['y'][:,7],new[:,7])),valid_macro=float(roc_auc_score(V['y'],new)),portable_max_abs=err,feature_importances=m.feature_importances_.tolist(),official_valid_status='exploratory; no online result')
(O/'tree_head.json').write_text(json.dumps(head)); (O/'tree_summary.json').write_text(json.dumps(report,indent=2)); np.savez_compressed(O/'tree_predictions.npz',valid_prob=pv,crossfit_prob=cross,study_ids=V['study_ids']); print('OOF_TREE_DONE',report,flush=True)
