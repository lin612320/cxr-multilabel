"""Two train-only patient holdouts; matched BCE and conditional AUC-margin objective.
Analytically eliminated empirical margin surrogate, NOT official PESG reproduction.
No independent backbone OOF: i05 saw training subjects and was selected on valid.
"""
import os,sys,json,copy
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpt_c_research_common import FrozenC8,stratified_batches,guard,R
O=R/'results/gpt_20261029_c/auc_margin'; O.mkdir(exist_ok=True,parents=True)
def auc_margin(p,y,margin):
    pos=p[y==1]; neg=p[y==0]; assert len(pos)>0 and len(neg)>0
    return pos.var(unbiased=False)+neg.var(unbiased=False)+torch.relu(margin+neg.mean()-pos.mean()).square()
assert abs(float(auc_margin(torch.tensor([.8,.6,.1,.3]),torch.tensor([1.,1.,0.,0.]),.3))-.02)<1e-6
assert abs(float(auc_margin(torch.tensor([.4,.6,.5,.7]),torch.tensor([1.,1.,0.,0.]),.3))-.18)<1e-6
print('AUC_OBJECTIVE_ANALYTIC_TESTS_PASS',flush=True)
d=FrozenC8(); configs=[dict(name='bce_control',margin=None),dict(name='auc_m03',margin=.3),dict(name='auc_m05',margin=.5)]
trials=[]
def fit(indices,cfg,tag):
    guard(); torch.manual_seed(20261029); branch=copy.deepcopy(d.reference).eval()
    for p in branch.parameters(): p.requires_grad_(False)
    for p in branch[0].parameters(): p.requires_grad_(True)
    q=torch.zeros(d.dim,device='cuda',requires_grad=True); mu,sd=d.norm(indices)
    opt=torch.optim.Adam([{'params':list(branch[0].parameters()),'lr':2e-5},{'params':[q],'lr':.02}]); y=d.tr['y'][:,7]; pw=min(10.,(len(indices)-y[indices].sum())/y[indices].sum()); log=[]
    for ep in range(6):
        guard(); total=0.; seen=0
        for ids in stratified_batches(indices,y,20261029+ep):
            guard(); ii=torch.as_tensor(ids,device='cuda'); p,anchor=d.forward(d.T,branch,q,ii,mu,sd); yy=d.T['y'][ii]; p=p.clamp(1e-6,1-1e-6)
            task=-(pw*yy*torch.log(p)+(1-yy)*torch.log1p(-p)).mean() if cfg['margin'] is None else auc_margin(p,yy,cfg['margin'])
            loss=task+.1*anchor.mean()+.01*q.square().mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(branch[0].parameters())+[q],5.); opt.step(); total+=float(loss.detach())*len(ids); seen+=len(ids)
        assert seen==len(indices); log.append(total/seen); print('AUC_FIT',tag,cfg['name'],ep+1,log[-1],flush=True)
    return branch,q.detach(),mu,sd,log
for seed in [20261029,20261030]:
    it,ih=d.split(seed); assert not set(d.tr['groups'][it])&set(d.tr['groups'][ih])
    for cfg in configs:
        branch,q,mu,sd,loss=fit(it,cfg,'holdout_'+str(seed)); pp=d.predict(d.T,branch,q,ih,mu,sd); row=dict(seed=seed,config=cfg,holdout_auc=float(roc_auc_score(d.tr['y'][ih,7],pp)),train_studies=len(it),heldout_studies=len(ih),loss=loss); trials.append(row); print('AUC_HOLDOUT',row,flush=True); (O/'selection_trials.json').write_text(json.dumps(trials,indent=2)); del branch,q; torch.cuda.empty_cache()
means={cfg['name']:float(np.mean([r['holdout_auc'] for r in trials if r['config']['name']==cfg['name']])) for cfg in configs}; chosen=max(configs[1:],key=lambda c:means[c['name']]); report=dict(design='conditional class variance + positive margin hinge square; two training patient holdouts; all official valid metrics exploratory',paper='https://arxiv.org/abs/2012.03173',not_PESG=True,job=os.getenv('SLURM_JOB_ID'),train_images=30344,train_studies=18513,holdout_means=means,chosen=chosen,trials=trials,valid=[])
for cfg in [configs[0],chosen]:
    branch,q,mu,sd,loss=fit(np.arange(len(d.tr['y'])),cfg,'full_train'); pv=d.predict(d.V,branch,q,np.arange(len(d.va['y'])),mu,sd); score=d.score(pv); row=dict(config=cfg,loss=loss,**score); report['valid'].append(row)
    torch.save(dict(branch=branch.cpu().state_dict(),query=q.cpu(),mu=mu.cpu(),sd=sd.cpu(),weight=d.w.cpu(),alpha=.5,source_sha256=d.sha,design=cfg),O/(cfg['name']+'_adapter.pth')); np.savez_compressed(O/(cfg['name']+'_valid.npz'),probs=pv,study_ids=d.va['study_ids']); print('AUC_VALID',row,flush=True); del branch,q; torch.cuda.empty_cache()
(O/'summary.json').write_text(json.dumps(report,indent=2)); print('AUC_MARGIN_DONE',report['holdout_means'],report['valid'],flush=True)
