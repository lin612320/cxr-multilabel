"""Content-dependent view attention for c8; frozen image probabilities.
Adaptation inspired by Ilse et al ICML 2018. Two train-patient head holdouts.
NOT independent backbone OOF. No test reads, single-image predictions invariant.
"""
import os,sys,json
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gpt_c_research_common import guard,stratified_batches,R
O=R/'results/gpt_20261029_c/view_gate'; O.mkdir(parents=True,exist_ok=True); P=R/'results/gpt_20261029_b/spatial'
assert torch.cuda.is_available() and os.getenv('SLURM_JOB_ID'); torch.set_num_threads(4); guard()
tr=dict(np.load(P/'train_meta.npz',allow_pickle=False)); va=dict(np.load(P/'valid_meta.npz',allow_pickle=False)); assert len(tr['si'])==30344 and len(tr['y'])==18513; assert not set(tr['groups'])&set(va['groups'])
assert tr['checkpoint_sha'].item()==va['checkpoint_sha'].item()=='75e522aac3a8a7652201744a4f4d78d78441897b1830510302368ffbefdb7720'
def prepare(meta,split):
    n=len(meta['study_ids']); count=np.bincount(meta['si'],minlength=n); ix=np.zeros((n,count.max()),np.int64); mask=np.zeros_like(ix,dtype=np.float32); off=np.zeros(n,np.int64)
    for i,s in enumerate(meta['si']): ix[s,off[s]]=i; mask[s,off[s]]=1; off[s]+=1
    arr=np.load(P/(split+'_patches.npy'),mmap_mode='r'); pooled=np.empty((len(arr),1280),np.float32)
    for k in range(0,len(arr),256): guard(); pooled[k:k+256]=arr[k:k+256].astype(np.float32).mean(1)
    f=torch.from_numpy(pooled).cuda(); means=torch.zeros((n,1280),device='cuda'); means.index_add_(0,torch.from_numpy(meta['si']).cuda(),f); means/=torch.from_numpy(count).cuda()[:,None]
    return dict(f=f,means=means,idx=torch.from_numpy(ix).cuda(),mask=torch.from_numpy(mask).cuda(),p=torch.from_numpy(meta['prob'][:,7]).cuda(),y=torch.from_numpy(meta['y'][:,7]).float().cuda(),count=count)
T=prepare(tr,'train'); V=prepare(va,'valid'); dim=1280

def forward(d,q,mu,sd,ii):
    ix=d['idx'][ii]; mask=d['mask'][ii]; f=(d['f'][ix]-mu)/sd; scores=f@q/(dim**.5); scores=scores.masked_fill(mask==0,-torch.inf); a=torch.softmax(scores,dim=-1)
    return (a*d['p'][ix]).sum(-1),(a*(a.clamp_min(1e-9).log()+mask.sum(-1).log()[:,None])*mask).sum(-1)
def predict(d,pars,indices):
    with torch.no_grad(): return np.concatenate([forward(d,*pars,torch.as_tensor(indices[k:k+128],device='cuda'))[0].cpu().numpy() for k in range(0,len(indices),128)])
def fit(indices,lam,tag):
    torch.manual_seed(20261029); ii=torch.as_tensor(indices,device='cuda'); mu=T['means'][ii].mean(0); sd=T['means'][ii].std(0,unbiased=False).clamp_min(.05); q=torch.zeros(dim,device='cuda',requires_grad=True); opt=torch.optim.Adam([q],lr=.02); y=tr['y'][:,7]; pw=min(10.,(len(indices)-y[indices].sum())/y[indices].sum()); losses=[]
    for ep in range(6):
        total=0.; seen=0
        for ids in stratified_batches(indices,y,20261029+ep,batch_size=128):
            guard(); ii=torch.as_tensor(ids,device='cuda'); p,kl=forward(T,q,mu,sd,ii); p=p.clamp(1e-6,1-1e-6); yy=T['y'][ii]; loss=-(pw*yy*p.log()+(1-yy)*torch.log1p(-p)).mean()+lam*kl.mean()+.01*q.square().mean(); assert torch.isfinite(loss)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([q],5.); opt.step(); total+=float(loss.detach())*len(ids); seen+=len(ids)
        assert seen==len(indices); losses.append(total/seen); print('VIEW_FIT',tag,lam,ep+1,losses[-1],flush=True)
    return [q.detach(),mu,sd],losses
trials=[]
for seed in [20261029,20261030]:
    it,ih=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(tr['y'],groups=tr['groups'])); assert not set(tr['groups'][it])&set(tr['groups'][ih])
    for lam in [.01,.1]:
        pars,loss=fit(it,lam,'holdout_'+str(seed)); pp=predict(T,pars,ih); zero=predict(T,[torch.zeros_like(pars[0]),*pars[1:]],ih); row=dict(seed=seed,kl=lam,auc=float(roc_auc_score(tr['y'][ih,7],pp)),baseline=float(roc_auc_score(tr['y'][ih,7],zero)),loss=loss); trials.append(row); print('VIEW_HOLDOUT',row,flush=True)
lam=max([.01,.1],key=lambda l:np.mean([t['auc'] for t in trials if t['kl']==l])); pars,loss=fit(np.arange(len(tr['y'])),lam,'full_train'); vi=np.arange(len(va['y'])); pv=predict(V,pars,vi); zero=predict(V,[torch.zeros_like(pars[0]),*pars[1:]],vi)
z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); assert np.array_equal(z['study_ids'],va['study_ids']); tab=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; original=z['i05_efficientnetv2s_full_e6_grouped_hflip_s7__probs'][:,7]; assert abs(zero-original).max()<1e-6
assert np.array_equal(pv[V['count']==1],zero[V['count']==1]); base=np.column_stack([np.mean([z[m+'__probs'][:,j].astype(float) for m in tab['c'+str(j+1)]],axis=0) for j in range(10)]); assert abs(roc_auc_score(va['y'],base)-.821252588854024)<1e-9
new=base.copy(); new[:,7]+=(pv.astype(float)-original.astype(float))/len(tab['c8']); report=dict(job=os.getenv('SLURM_JOB_ID'),paper='https://proceedings.mlr.press/v80/ilse18a.html',design='linear content view attention on frozen probabilities; 6 epochs; no independent backbone OOF',trials=trials,selected_kl=lam,train_images=30344,train_studies=18513,train_multi=int((T['count']>1).sum()),valid_multi=int((V['count']>1).sum()),single_view_exact=True,single_c8=float(roc_auc_score(va['y'][:,7],pv)),ensemble_c8=float(roc_auc_score(va['y'][:,7],new[:,7])),macro=float(roc_auc_score(va['y'],new)))
np.savez_compressed(O/'head.npz',query=pars[0].cpu(),mu=pars[1].cpu(),sd=pars[2].cpu(),valid_prob=pv,study_ids=va['study_ids'],source_sha256=tr['checkpoint_sha']); (O/'summary.json').write_text(json.dumps(report,indent=2)); print('VIEW_DONE',report,flush=True)
