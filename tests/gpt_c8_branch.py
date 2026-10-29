"""Independent final-convolution branch for c8 only; original model never changed.
Train-subject holdout is NOT backbone OOF. Official valid is diagnostic only.
"""
import os,sys,json,copy,gc,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dataset import CXRCache,CXRDataset,compute_stats
from src.train import build_model,_head_module
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_b/branch'; O.mkdir(parents=True,exist_ok=True)
P=R/'results/gpt_20261029_b/spatial'; CK=R/'results/batch_20261105_a/i05_efficientnetv2s_full_e6_grouped_hflip_s7/best.pth'
assert torch.cuda.is_available() and os.getenv('SLURM_JOB_ID'); torch.set_num_threads(4)
sha=hashlib.sha256(CK.read_bytes()).hexdigest(); st=torch.load(CK,map_location='cpu',weights_only=False); cfg=st['config']
assert cfg['valid_official'] and not cfg.get('init_from') and not cfg.get('distill_from')
model=build_model(cfg['model'],10,pretrained=False,size=320).cuda().eval(); model.load_state_dict(st['model']); del st
for p in model.parameters(): p.requires_grad_(False)
reference=copy.deepcopy(model.features[-1]).float().eval(); head,dim=_head_module(model,cfg['model']); w=head.weight[7].detach().float(); assert dim==1280
cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); mean,std=compute_stats(cache,'train'); inputs=[]
def prehook(m,i): inputs.append(i[0].detach())
h=model.features[-1].register_forward_pre_hook(prehook)
def patches(f): return torch.nn.functional.adaptive_avg_pool2d(f,(4,4)).flatten(2).transpose(1,2)
def extract(split):
    d=dict(np.load(P/(split+'_meta.npz'),allow_pickle=False)); assert d['checkpoint_sha'].item()==sha
    path=O/(split+'_inputs.npy'); done=O/(split+'_cache.json')
    if done.exists(): assert json.load(open(done))['sha']==sha; return d
    ds=CXRDataset(cache,split,None,None,train=False,mean=mean,std=std); assert len(ds)=={'train':30344,'valid':1422}[split]
    assert np.array_equal(ds.study_list,d['study_ids']); mm=None; refs=np.empty(len(ds),np.float32); pos=0
    with torch.no_grad():
        for k,b in enumerate(DataLoader(ds,batch_size=32,shuffle=False,num_workers=3,pin_memory=True)):
            inputs.clear(); x=b['image'].cuda(non_blocking=True).repeat(1,3,1,1)
            with torch.amp.autocast('cuda',dtype=torch.float16): z=model(x)
            raw=inputs[0].half(); n=len(raw)
            if mm is None: mm=np.lib.format.open_memmap(path,mode='w+',dtype=np.float16,shape=(len(ds),*raw.shape[1:]))
            mm[pos:pos+n]=raw.cpu().numpy(); refs[pos:pos+n]=(patches(reference(raw.float()))@w).mean(-1).cpu().numpy()
            assert np.array_equal(b['study_idx'].numpy(),d['si'][pos:pos+n]); assert np.array_equal(z.sigmoid().float().cpu().numpy(),d['prob'][pos:pos+n]); pos+=n
            if k%100==0: print('BRANCH_EXTRACT',split,k,flush=True)
    assert pos==len(ds); mm.flush(); del mm; np.save(O/(split+'_reference.npy'),refs); done.write_text(json.dumps(dict(sha=sha,images=pos))); return d
tr=extract('train'); va=extract('valid'); h.remove(); inputs.clear(); del model,cache; gc.collect(); torch.cuda.empty_cache()
assert not set(tr['groups'])&set(va['groups'])
def prepare(d,split):
    count=np.bincount(d['si'],minlength=len(d['study_ids'])); assert (count>0).all(); idx=np.zeros((len(count),count.max()),np.int64); mask=np.zeros_like(idx,dtype=np.float32); offset=np.zeros(len(count),np.int64)
    for i,s in enumerate(d['si']): idx[s,offset[s]]=i; mask[s,offset[s]]=1; offset[s]+=1
    assert mask.sum()==len(d['si'])
    return dict(f=torch.from_numpy(np.load(O/(split+'_inputs.npy'))).cuda(),ref=torch.from_numpy(np.load(O/(split+'_reference.npy'))).cuda(),idx=torch.from_numpy(idx).cuda(),mask=torch.from_numpy(mask).cuda(),p=torch.from_numpy(d['prob'][:,7]).cuda(),y=torch.from_numpy(d['y'][:,7]).float().cuda(),count=count)
T=prepare(tr,'train'); V=prepare(va,'valid'); it,ih=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261029).split(tr['y'],groups=tr['groups']))
old=np.load(R/'results/gpt_20261029_a/study_head/train_features.npz'); assert np.array_equal(old['study_ids'],tr['study_ids']); mu=torch.from_numpy(old['mean'][it].mean(0)).cuda(); sd=torch.from_numpy(np.maximum(old['mean'][it].std(0),.05)).cuda(); del old
ALPHA=.5; EPOCHS=6
def forward(d,branch,q,ii):
    ix=d['idx'][ii]; mask=d['mask'][ii]; raw=d['f'][ix]; shape=raw.shape
    f=patches(branch(raw.reshape(-1,*shape[2:]).float())).reshape(*ix.shape,16,dim)
    a=torch.softmax(((f-mu)/sd)@q/(dim**.5),dim=-1); residual=ALPHA*((a*(f@w)).sum(-1)-d['ref'][ix])
    p=d['p'][ix].clamp(1e-5,1-1e-5); revised=torch.sigmoid(torch.logit(p)+residual)
    return (revised*mask).sum(-1)/mask.sum(-1),(residual.square()*mask).sum(-1)/mask.sum(-1)
def predict(d,branch,q,ii):
    with torch.no_grad(): return np.concatenate([forward(d,branch,q,torch.as_tensor(ii[k:k+64],device='cuda'))[0].cpu().numpy() for k in range(0,len(ii),64)])
vi=np.arange(len(va['y'])); original=np.zeros(len(vi)); np.add.at(original,va['si'],va['prob'][:,7].astype(float)); original=(original/V['count']).astype(np.float32)
identity=float(abs(predict(V,reference,torch.zeros(dim,device='cuda'),vi)-original).max()); assert identity<2e-6,identity

def fit(ii,lam,tag):
    torch.manual_seed(20261029); branch=copy.deepcopy(reference).eval()
    for p in branch.parameters(): p.requires_grad_(False)
    for p in branch[0].parameters(): p.requires_grad_(True)
    q=torch.zeros(dim,device='cuda',requires_grad=True); opt=torch.optim.Adam([{'params':list(branch[0].parameters()),'lr':2e-5},{'params':[q],'lr':.02}]); rng=np.random.default_rng(20261029)
    yy=tr['y'][ii,7]; pw=min(10.,(len(yy)-yy.sum())/yy.sum())
    for ep in range(EPOCHS):
        order=rng.permutation(ii); total=0.
        for k in range(0,len(order),64):
            jj=torch.as_tensor(order[k:k+64],device='cuda'); p,anchor=forward(T,branch,q,jj); y=T['y'][jj]; p=p.clamp(1e-6,1-1e-6)
            loss=-(pw*y*torch.log(p)+(1-y)*torch.log1p(-p)).mean()+lam*anchor.mean()+.01*q.square().mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(branch[0].parameters())+[q],5.); opt.step(); total+=float(loss.detach())*len(jj)
        print('BRANCH_FIT',tag,lam,ep+1,total/len(ii),flush=True)
    return branch,q.detach()
trials=[]; best=None
for lam in [.1,.01]:
    branch,q=fit(it,lam,'group_holdout'); auc=float(roc_auc_score(tr['y'][ih,7],predict(T,branch,q,ih))); trials.append(dict(anchor=lam,auc=auc))
    if best is None or auc>best['auc']: best=trials[-1]
    del branch,q; torch.cuda.empty_cache()
branch,q=fit(np.arange(len(tr['y'])),best['anchor'],'full_train'); pv=predict(V,branch,q,vi)
z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); assert np.array_equal(z['study_ids'],va['study_ids']); assert np.array_equal(z[CK.parent.name+'__probs'][:,7],original)
tab=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; base=np.column_stack([np.mean([z[m+'__probs'][:,j].astype(float) for m in tab['c'+str(j+1)]],axis=0) for j in range(10)])
new=base.copy(); new[:,7]+=(pv.astype(float)-original.astype(float))/len(tab['c8']); y=va['y']; assert abs(roc_auc_score(y,base)-.821252588854024)<1e-9
assert np.array_equal(new[:,:7],base[:,:7]) and np.array_equal(new[:,8:],base[:,8:])
params=sum(p.numel() for p in branch[0].parameters())+dim
torch.save(dict(branch=branch.cpu().state_dict(),query=q.cpu(),mu=mu.cpu(),sd=sd.cpu(),weight=w.cpu(),alpha=ALPHA,source_sha256=sha),O/'adapter.pth')
np.savez_compressed(O/'valid_predictions.npz',probs=pv,study_ids=va['study_ids'])
report=dict(job=os.getenv('SLURM_JOB_ID'),design='c8 independent final convolution plus spatial query; frozen BN; original other nine outputs untouched; train-only selection NOT backbone OOF',train_images=len(tr['si']),train_studies=len(tr['y']),parameters=params,identity_max_abs=identity,trials=trials,selected=best,baseline_macro=float(roc_auc_score(y,base)),baseline_c8=float(roc_auc_score(y[:,7],base[:,7])),head_c8=float(roc_auc_score(y[:,7],pv)),replacement_c8=float(roc_auc_score(y[:,7],new[:,7])),replacement_macro=float(roc_auc_score(y,new)),adapter_bytes=(O/'adapter.pth').stat().st_size,source_sha256=sha)
(O/'summary.json').write_text(json.dumps(report,indent=2)); print('BRANCH_DONE',report,flush=True)
