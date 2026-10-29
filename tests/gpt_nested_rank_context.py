"""Fixed bounded pairwise-rank context head; strict nested patient validation.
Exploratory single recipe: 9 other label logits, residual <=0.3, L2=.01,
300 Adam steps, 32768 positive-negative pairs/step, fixed seed. No valid tuning.
"""
import os,sys,json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpt_c_research_common import R,guard
assert os.getenv('SLURM_JOB_ID'); torch.set_num_threads(4)
O=R/'results/gpt_20261029_c/oof'; d=np.load(O/'oof_predictions.npz'); inn=np.load(O.parent/'oof_inner/inner_predictions.npz'); P=d['probs'].astype(float); Y=d['y']; fold=d['fold']; IP=inn['probs']; ids=d['study_ids']; groups=d['groups']; assert np.array_equal(ids,inn['study_ids']); assert np.array_equal(Y,inn['y'])
cols=[j for j in range(10) if j!=7]
def logit(p):
    p=np.clip(p,1e-6,1-1e-6); return np.log(p)-np.log1p(-p)
def fit(p,y):
    X=logit(p[:,cols]); mu=X.mean(0); sd=np.maximum(X.std(0),.1); x=torch.tensor((X-mu)/sd,dtype=torch.float32); z=torch.tensor(logit(p[:,7]),dtype=torch.float32); w=torch.zeros(9,requires_grad=True); opt=torch.optim.Adam([w],lr=.02); pos=np.flatnonzero(y>0); neg=np.flatnonzero(y==0); rng=np.random.default_rng(20261029)
    for step in range(300):
        guard(); a=torch.from_numpy(rng.choice(pos,32768)); b=torch.from_numpy(rng.choice(neg,32768)); score=z+.3*torch.tanh(x@w); loss=torch.nn.functional.softplus(score[b]-score[a]).mean()+.01*w.square().sum(); assert torch.isfinite(loss); opt.zero_grad(); loss.backward(); opt.step()
    return dict(kind='rank',columns=cols,mu=mu.tolist(),sd=sd.tolist(),w=w.detach().numpy().tolist(),alpha=.3,steps=300,l2=.01,pairs=32768,seed=20261029)
def pred(p,h):
    x=(logit(p[:,h['columns']])-np.array(h['mu']))/np.array(h['sd']); e=np.exp(h['alpha']*np.tanh(x@np.array(h['w']))); q=p[:,7]; return q*e/(1-q+q*e)
out=P.copy(); trials=[]
for f in range(3):
    guard(); it=np.flatnonzero(fold!=f); iv=np.flatnonzero(fold==f); train=np.full_like(P,np.nan)
    for g in range(3):
        if g!=f:
            h=3-f-g; assert h not in [f,g]; train[fold==g]=IP[h,fold==g]; assert np.isnan(IP[h,fold==h]).all(); assert not set(groups[fold==h])&set(groups[iv])
    assert np.isfinite(train[it]).all(); head=fit(train[it],Y[it,7]); out[iv,7]=pred(P[iv],head); row=dict(fold=f,baseline=float(roc_auc_score(Y[iv,7],P[iv,7])),rank=float(roc_auc_score(Y[iv,7],out[iv,7]))); trials.append(row); print('RANK_FOLD',row,flush=True)
head=fit(P,Y[:,7]); (O/'rank_head.json').write_text(json.dumps(head,indent=2)); Z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); RID='i05_efficientnetv2s_full_e6_grouped_hflip_s7'; V=Z[RID+'__probs']; yy=np.load(R/'results/gpt_20261029_b/spatial/valid_meta.npz')['y']; q=pred(V,head); T=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; fused=np.column_stack([np.mean([Z[m+'__probs'][:,j].astype(float) for m in T['c'+str(j+1)]],axis=0) for j in range(10)]); fused[:,7]+=(q-V[:,7])/len(T['c8']); report=dict(job=os.environ['SLURM_JOB_ID'],nested=True,preregistered_recipe=head,trials=trials,baseline_c8=float(roc_auc_score(Y[:,7],P[:,7])),rank_c8=float(roc_auc_score(Y[:,7],out[:,7])),valid_single_c8=float(roc_auc_score(yy[:,7],q)),valid_ensemble_c8=float(roc_auc_score(yy[:,7],fused[:,7])),valid_macro=float(roc_auc_score(yy,fused)),online_status='not submitted'); np.savez_compressed(O/'rank_predictions.npz',study_ids=ids,nested=out,valid_prob=q); (O/'rank_summary.json').write_text(json.dumps(report,indent=2)); print('RANK_DONE',report,flush=True)
