"""Shared frozen-backbone c8 branch data. No test reads; no external weights."""
import os,time,copy,json,hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
from src.train import build_model,_head_module
R=Path(__file__).resolve().parents[1]
DEADLINE=datetime.fromisoformat('2026-10-29T22:45:00+08:00').timestamp()
def guard():
    if time.time()>=DEADLINE: raise SystemExit('22:45 computation deadline')
def stratified_batches(indices,y,seed,batch_size=64):
    rng=np.random.default_rng(seed); p=rng.permutation(indices[y[indices]>0]); n=rng.permutation(indices[y[indices]==0]); nb=min(int(np.ceil(len(indices)/batch_size)),len(p),len(n)); assert nb>0
    batches=[rng.permutation(np.r_[a,b]) for a,b in zip(np.array_split(p,nb),np.array_split(n,nb))]
    assert np.array_equal(np.sort(np.concatenate(batches)),np.sort(indices))
    return batches
class FrozenC8:
    def __init__(self):
        guard(); assert torch.cuda.is_available() and os.getenv('SLURM_JOB_ID'); torch.set_num_threads(4)
        self.ck=R/'results/batch_20261105_a/i05_efficientnetv2s_full_e6_grouped_hflip_s7/best.pth'; self.sha=hashlib.sha256(self.ck.read_bytes()).hexdigest()
        st=torch.load(self.ck,map_location='cpu',weights_only=False); cfg=st['config']; assert cfg['valid_official'] and not cfg.get('init_from') and not cfg.get('distill_from')
        model=build_model(cfg['model'],10,pretrained=False,size=320); model.load_state_dict(st['model']); head,self.dim=_head_module(model,cfg['model']); assert self.dim==1280
        self.reference=copy.deepcopy(model.features[-1]).cuda().float().eval(); self.w=head.weight[7].detach().cuda().float()
        for p in self.reference.parameters(): p.requires_grad_(False)
        del model,st
        P=R/'results/gpt_20261029_b/spatial'; B=R/'results/gpt_20261029_b/branch'
        self.tr=dict(np.load(P/'train_meta.npz',allow_pickle=False)); self.va=dict(np.load(P/'valid_meta.npz',allow_pickle=False))
        for d in [self.tr,self.va]: assert d['checkpoint_sha'].item()==self.sha
        assert len(self.tr['si'])==30344 and len(self.tr['y'])==18513 and len(self.va['si'])==1422 and len(self.va['y'])==859
        assert not set(self.tr['groups'])&set(self.va['groups'])
        self.T=self.prepare(self.tr,B,'train'); self.V=self.prepare(self.va,B,'valid'); self.means=np.load(R/'results/gpt_20261029_a/study_head/train_features.npz')['mean']
        assert self.means.shape==(18513,1280)
        self.z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); assert np.array_equal(self.z['study_ids'],self.va['study_ids'])
        self.tab=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; self.base=np.column_stack([np.mean([self.z[m+'__probs'][:,j].astype(float) for m in self.tab['c'+str(j+1)]],axis=0) for j in range(10)])
        assert abs(roc_auc_score(self.va['y'],self.base)-.821252588854024)<1e-9
        self.original=self.z[self.ck.parent.name+'__probs'][:,7]
    def prepare(self,d,B,split):
        assert json.load(open(B/(split+'_cache.json')))['sha']==self.sha
        count=np.bincount(d['si'],minlength=len(d['study_ids'])); idx=np.zeros((len(count),count.max()),np.int64); mask=np.zeros_like(idx,dtype=np.float32); offset=np.zeros(len(count),np.int64)
        for i,s in enumerate(d['si']): idx[s,offset[s]]=i; mask[s,offset[s]]=1; offset[s]+=1
        assert mask.sum()==len(d['si']) and (count>0).all()
        return dict(f=torch.from_numpy(np.load(B/(split+'_inputs.npy'))).cuda(),ref=torch.from_numpy(np.load(B/(split+'_reference.npy'))).cuda(),idx=torch.from_numpy(idx).cuda(),mask=torch.from_numpy(mask).cuda(),p=torch.from_numpy(d['prob'][:,7]).cuda(),y=torch.from_numpy(d['y'][:,7]).float().cuda())
    def split(self,seed): return next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(self.tr['y'],groups=self.tr['groups']))
    def norm(self,ii): return torch.from_numpy(self.means[ii].mean(0)).cuda(),torch.from_numpy(np.maximum(self.means[ii].std(0),.05)).cuda()
    def forward(self,d,branch,q,ii,mu,sd):
        ix=d['idx'][ii]; mask=d['mask'][ii]; raw=d['f'][ix]; shape=raw.shape; f=branch(raw.reshape(-1,*shape[2:]).float())
        f=torch.nn.functional.adaptive_avg_pool2d(f,(4,4)).flatten(2).transpose(1,2).reshape(*ix.shape,16,self.dim)
        a=torch.softmax(((f-mu)/sd)@q/(self.dim**.5),dim=-1); residual=.5*((a*(f@self.w)).sum(-1)-d['ref'][ix]); p=d['p'][ix].clamp(1e-5,1-1e-5)
        revised=torch.sigmoid(torch.logit(p)+residual)
        return (revised*mask).sum(-1)/mask.sum(-1),(residual.square()*mask).sum(-1)/mask.sum(-1)
    def predict(self,d,branch,q,ii,mu,sd):
        out=[]
        with torch.no_grad():
            for k in range(0,len(ii),64): guard(); out.append(self.forward(d,branch,q,torch.as_tensor(ii[k:k+64],device='cuda'),mu,sd)[0].cpu().numpy())
        return np.concatenate(out)
    def score(self,p):
        new=self.base.copy(); new[:,7]+=(p.astype(float)-self.original.astype(float))/len(self.tab['c8'])
        assert np.array_equal(new[:,:7],self.base[:,:7]) and np.array_equal(new[:,8:],self.base[:,8:])
        return dict(single_c8=float(roc_auc_score(self.va['y'][:,7],p)),ensemble_c8=float(roc_auc_score(self.va['y'][:,7],new[:,7])),macro=float(roc_auc_score(self.va['y'],new)),delta_macro=float(roc_auc_score(self.va['y'],new)-roc_auc_score(self.va['y'],self.base)))
