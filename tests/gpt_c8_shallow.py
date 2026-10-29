"""Frozen higher-resolution stage5 residual: matched mean and attention heads.
Two train-patient head holdouts (NOT independent backbone OOF); no test fitting.
"""
import os,sys,json,hashlib,gc
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dataset import CXRCache,CXRDataset,compute_stats
from src.train import build_model
from gpt_c_research_common import guard,stratified_batches,R
O=R/'results/gpt_20261029_c/shallow'; O.mkdir(parents=True,exist_ok=True)
P=R/'results/gpt_20261029_b/spatial'; CK=R/'results/batch_20261105_a/i05_efficientnetv2s_full_e6_grouped_hflip_s7/best.pth'
assert torch.cuda.is_available() and os.getenv('SLURM_JOB_ID'); torch.set_num_threads(4); guard()
sha=hashlib.sha256(CK.read_bytes()).hexdigest(); st=torch.load(CK,map_location='cpu',weights_only=False); cfg=st['config']
assert cfg['valid_official'] and not cfg.get('init_from') and not cfg.get('distill_from')
assert json.load(open(CK.parent/'metrics.json'))['train_images']==30344
model=build_model(cfg['model'],10,pretrained=False,size=320).cuda().eval(); model.load_state_dict(st['model']); del st
for p in model.parameters(): p.requires_grad_(False)
cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); mean,std=compute_stats(cache,'train'); seen=[]; dim=160

def hook(m,i,o):
    assert tuple(o.shape[1:])==(160,20,20),o.shape
    seen.append(torch.nn.functional.adaptive_avg_pool2d(o.float(),(8,8)).flatten(2).transpose(1,2).half())
h=model.features[5].register_forward_hook(hook)
def extract(split):
    guard(); meta=dict(np.load(P/(split+'_meta.npz'),allow_pickle=False)); assert meta['checkpoint_sha'].item()==sha
    ds=CXRDataset(cache,split,None,None,train=False,mean=mean,std=std)
    assert np.array_equal(np.asarray(ds.study_list),meta['study_ids']) and len(ds)==len(meta['si'])
    mm=np.lib.format.open_memmap(O/(split+'_patches.npy'),mode='w+',dtype=np.float16,shape=(len(ds),64,dim)); pos=0; err=0.
    with torch.no_grad():
        for k,b in enumerate(DataLoader(ds,batch_size=32,shuffle=False,num_workers=3,pin_memory=True)):
            guard(); seen.clear(); x=b['image'].cuda(non_blocking=True).repeat(1,3,1,1)
            with torch.amp.autocast('cuda',dtype=torch.float16): z=model(x)
            n=len(x); assert np.array_equal(meta['si'][pos:pos+n],b['study_idx'].numpy())
            err=max(err,float(np.abs(z.sigmoid().float().cpu().numpy()-meta['prob'][pos:pos+n]).max()))
            mm[pos:pos+n]=seen[0].cpu().numpy(); pos+=n
            if k%100==0: print('SHALLOW_EXTRACT',split,k,flush=True)
    assert pos==len(ds) and err==0.,(pos,err); mm.flush(); del mm
    (O/(split+'_cache.json')).write_text(json.dumps(dict(sha=sha,images=pos,reference_max_abs=err,stage=5,pool=8)))
    return meta
tr=extract('train'); va=extract('valid'); h.remove(); del model,cache; seen.clear(); gc.collect(); torch.cuda.empty_cache()
assert len(tr['si'])==30344 and len(tr['y'])==18513 and len(va['si'])==1422 and len(va['y'])==859
assert not set(tr['groups'])&set(va['groups'])
def prepare(meta,split):
    n=len(meta['study_ids']); count=np.bincount(meta['si'],minlength=n); ix=np.zeros((n,count.max()),np.int64); mask=np.zeros_like(ix,dtype=np.float32); off=np.zeros(n,np.int64)
    for i,s in enumerate(meta['si']): ix[s,off[s]]=i; mask[s,off[s]]=1; off[s]+=1
    f=torch.from_numpy(np.load(O/(split+'_patches.npy'))).cuda(); pooled=f.float().mean(1); means=torch.zeros((n,dim),device='cuda'); means.index_add_(0,torch.from_numpy(meta['si']).cuda(),pooled); means/=torch.from_numpy(count).cuda()[:,None]
    return dict(f=f,means=means,idx=torch.from_numpy(ix).cuda(),mask=torch.from_numpy(mask).cuda(),p=torch.from_numpy(meta['prob'][:,7]).cuda(),y=torch.from_numpy(meta['y'][:,7]).float().cuda())
T=prepare(tr,'train'); V=prepare(va,'valid')
def forward(d,q,v,b,mu,sd,ii):
    ix=d['idx'][ii]; mask=d['mask'][ii]; f=(d['f'][ix].float()-mu)/sd
    att=torch.softmax(f@q/(dim**.5),dim=-1); r=.5*((att[...,None]*f).sum(-2)@v+b); p=d['p'][ix].clamp(1e-5,1-1e-5)
    return (torch.sigmoid(torch.logit(p)+r)*mask).sum(-1)/mask.sum(-1),(r.square()*mask).sum(-1)/mask.sum(-1)
def predict(d,pars,indices):
    out=[]
    with torch.no_grad():
        for k in range(0,len(indices),64): guard(); out.append(forward(d,*pars,torch.as_tensor(indices[k:k+64],device='cuda'))[0].cpu().numpy())
    return np.concatenate(out)
def fit(indices,attention,lam,tag):
    guard(); torch.manual_seed(20261029); ii=torch.as_tensor(indices,device='cuda'); mu=T['means'][ii].mean(0); sd=T['means'][ii].std(0,unbiased=False).clamp_min(.05)
    q=torch.zeros(dim,device='cuda',requires_grad=attention); v=torch.zeros(dim,device='cuda',requires_grad=True); b=torch.zeros((),device='cuda',requires_grad=True)
    pars=[v,b]+([q] if attention else []); opt=torch.optim.Adam(pars,lr=.005); y=tr['y'][:,7]; pw=min(10.,(len(indices)-y[indices].sum())/y[indices].sum()); losses=[]
    for ep in range(6):
        total=0.; count=0
        for ids in stratified_batches(indices,y,20261029+ep):
            guard(); ii=torch.as_tensor(ids,device='cuda'); p,anchor=forward(T,q,v,b,mu,sd,ii); yy=T['y'][ii]; p=p.clamp(1e-6,1-1e-6)
            loss=-(pw*yy*torch.log(p)+(1-yy)*torch.log1p(-p)).mean()+lam*(q.square().mean()+v.square().mean())+.1*anchor.mean()
            assert torch.isfinite(loss); opt.zero_grad(); loss.backward()
            if ep==0 and count==0: assert v.grad.norm()>0
            torch.nn.utils.clip_grad_norm_(pars,5.); opt.step(); total+=float(loss.detach())*len(ids); count+=len(ids)
        assert count==len(indices); losses.append(total/count); print('SHALLOW_FIT',tag,attention,lam,ep+1,losses[-1],flush=True)
    return [p.detach() for p in [q,v,b,mu,sd]],losses
trials=[]; configs=[dict(attention=a,l2=l) for a in [False,True] for l in [.01,.1]]
for seed in [20261029,20261030]:
    it,ih=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(tr['y'],groups=tr['groups'])); assert not set(tr['groups'][it])&set(tr['groups'][ih])
    for cfg in configs:
        pars,loss=fit(it,cfg['attention'],cfg['l2'],'holdout_'+str(seed)); pp=predict(T,pars,ih); row=dict(seed=seed,config=cfg,auc=float(roc_auc_score(tr['y'][ih,7],pp)),loss=loss); trials.append(row); print('SHALLOW_HOLDOUT',row,flush=True); (O/'selection_trials.json').write_text(json.dumps(trials,indent=2))
z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); assert np.array_equal(z['study_ids'],va['study_ids']); tab=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
base=np.column_stack([np.mean([z[m+'__probs'][:,j].astype(float) for m in tab['c'+str(j+1)]],axis=0) for j in range(10)]); assert abs(roc_auc_score(va['y'],base)-.821252588854024)<1e-9
report=dict(job=os.getenv('SLURM_JOB_ID'),design='stage5 160x20x20 -> 8x8; residual alpha=.5; 6 epochs; train-only head holdout, NOT backbone OOF',trials=trials,valid=[],train_images=30344,train_studies=18513)
for attention in [False,True]:
    options=[c for c in configs if c['attention']==attention]; cfg=max(options,key=lambda c:np.mean([t['auc'] for t in trials if t['config']==c])); pars,loss=fit(np.arange(len(tr['y'])),attention,cfg['l2'],'fulltrain'); pv=predict(V,pars,np.arange(len(va['y'])))
    new=base.copy(); new[:,7]+=(pv.astype(float)-z[CK.parent.name+'__probs'][:,7].astype(float))/len(tab['c8']); assert np.array_equal(new[:,[j for j in range(10) if j!=7]],base[:,[j for j in range(10) if j!=7]])
    row=dict(config=cfg,loss=loss,single_c8=float(roc_auc_score(va['y'][:,7],pv)),ensemble_c8=float(roc_auc_score(va['y'][:,7],new[:,7])),macro=float(roc_auc_score(va['y'],new))); report['valid'].append(row)
    name='attention' if attention else 'mean'; np.savez_compressed(O/(name+'_head.npz'),query=pars[0].cpu(),value=pars[1].cpu(),bias=pars[2].cpu(),mu=pars[3].cpu(),sd=pars[4].cpu(),alpha=.5,source_sha256=sha,valid_prob=pv,study_ids=va['study_ids']); print('SHALLOW_VALID',row,flush=True)
(O/'summary.json').write_text(json.dumps(report,indent=2)); print('SHALLOW_DONE',report['valid'],flush=True)
