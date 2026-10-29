"""Sparse label graph learned from truly OOF backbone study probabilities.
Head cross-fitting is ordinary second-level OOF, NOT fully nested end-to-end CV.
Fixed alpha=.3, L1 sum=1e-3, 600 Adam steps; no official-valid selection.
"""
import os,sys,json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpt_c_research_common import R,guard
assert os.getenv('SLURM_JOB_ID'); torch.set_num_threads(4); O=R/'results/gpt_20261029_c/oof'; d=np.load(O/'oof_predictions.npz'); p=d['probs'].astype(np.float64); y=d['y'].astype(np.float64); folds=d['fold']; groups=d['groups']; assert len(p)==18513 and np.isfinite(p).all()
mask=1-torch.eye(10,dtype=torch.float64)
def refine(P,A):
    e=torch.exp((.3*(P@(A*mask))).clamp(-30,30)); return P*e/(1-P+P*e)
assert torch.equal(refine(torch.tensor([[0.,1.,1e-8,.9,.5,.4,.3,.2,.1,.01]],dtype=torch.float64),torch.zeros((10,10),dtype=torch.float64)),torch.tensor([[0.,1.,1e-8,.9,.5,.4,.3,.2,.1,.01]],dtype=torch.float64))
def fit(ii,tag):
    guard(); P=torch.from_numpy(p[ii]); Y=torch.from_numpy(y[ii]); A=torch.zeros((10,10),dtype=torch.float64,requires_grad=True); opt=torch.optim.Adam([A],lr=.03); pw=((len(ii)-Y.sum(0))/Y.sum(0)).clamp(max=10); losses=[]
    for step in range(600):
        guard(); Q=refine(P,A).clamp(1e-9,1-1e-9); loss=-(pw*Y*Q.log()+(1-Y)*torch.log1p(-Q)).mean()+.001*(A*mask).abs().sum(); assert torch.isfinite(loss); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): A.mul_(mask)
        if step%100==0: losses.append(float(loss.detach())); print('GRAPH_FIT',tag,step,losses[-1],flush=True)
    assert torch.equal(A.diag(),torch.zeros(10,dtype=torch.float64)); return A.detach(),losses
cross=np.zeros_like(p); trials=[]
for f in range(3):
    it=np.where(folds!=f)[0]; iv=np.where(folds==f)[0]; assert not set(groups[it])&set(groups[iv]); A,loss=fit(it,'meta_fold'+str(f)); cross[iv]=refine(torch.from_numpy(p[iv]),A).numpy(); trials.append(dict(fold=f,baseline=float(roc_auc_score(y[iv],p[iv])),refined=float(roc_auc_score(y[iv],cross[iv])),c8_baseline=float(roc_auc_score(y[iv,7],p[iv,7])),c8_refined=float(roc_auc_score(y[iv,7],cross[iv,7])),loss=loss))
A,loss=fit(np.arange(len(p)),'all_oof'); V=np.load(R/'results/gpt_20261029_b/spatial/valid_meta.npz'); z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); assert np.array_equal(z['study_ids'],V['study_ids']); rid='i05_efficientnetv2s_full_e6_grouped_hflip_s7'; original=z[rid+'__probs'].astype(np.float64); refined=refine(torch.from_numpy(original),A).numpy(); tab=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; base=np.column_stack([np.mean([z[m+'__probs'][:,j].astype(float) for m in tab['c'+str(j+1)]],axis=0) for j in range(10)]); assert abs(roc_auc_score(V['y'],base)-.821252588854024)<1e-9
new=base.copy(); new[:,7]+=(refined[:,7]-original[:,7])/len(tab['c8']); assert np.array_equal(new[:,[j for j in range(10) if j!=7]],base[:,[j for j in range(10) if j!=7]])
report=dict(paper='https://arxiv.org/abs/2511.07801',adaptation='study-level frozen OOF refiner; original paper trains image-level jointly',base_oof=True,nested_cv=False,train_studies=len(p),train_images=30344,alpha=.3,l1_sum=.001,steps=600,trials=trials,oof_macro=float(roc_auc_score(y,p)),meta_crossfit_macro=float(roc_auc_score(y,cross)),oof_c8=float(roc_auc_score(y[:,7],p[:,7])),meta_crossfit_c8=float(roc_auc_score(y[:,7],cross[:,7])),valid_i05_c8=float(roc_auc_score(V['y'][:,7],refined[:,7])),valid_ensemble_c8=float(roc_auc_score(V['y'][:,7],new[:,7])),valid_macro=float(roc_auc_score(V['y'],new)),A=A.numpy().tolist(),official_valid_status='exploratory reused benchmark; no online confirmation')
np.savez_compressed(O/'graph_head.npz',A=A.numpy(),alpha=.3,valid_refined=refined,study_ids=V['study_ids']); np.savez_compressed(O/'graph_crossfit.npz',probs=cross,study_ids=d['study_ids']); (O/'graph_summary.json').write_text(json.dumps(report,indent=2)); print('OOF_GRAPH_DONE',report,flush=True)
