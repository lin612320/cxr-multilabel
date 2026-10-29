"""c1-only spatial query: frozen k02; zero query exactly preserves original output.
Train-only subject holdout selects two fixed L2 values, then full-train refit.
The backbone saw train, so this holdout is not independent backbone OOF.
No test reads. Official valid only evaluated after selection and refit.
"""
import os,sys,json,csv,hashlib,gc
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dataset import CXRCache,CXRDataset,compute_stats,load_label_map
from src.train import build_model,_head_module
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_c/c1_spatial'; O.mkdir(parents=True,exist_ok=True)
D=Path.home()/'projects/cxr-data/extracted/cxr_first'
CK=R/'results/batch_20261024_b/k02_effv2s_320_e25_s42_full/best.pth'
assert torch.cuda.is_available() and os.getenv('SLURM_JOB_ID'); torch.set_num_threads(4)
torch.manual_seed(20261029); np.random.seed(20261029)
st=torch.load(CK,map_location='cpu',weights_only=False); cfg=st['config']
assert cfg['valid_official'] and not cfg.get('init_from') and not cfg.get('distill_from')
met=json.load(open(CK.parent/'metrics.json')); assert met['train_images']==30344
model=build_model(cfg['model'],10,pretrained=False,size=320).cuda().eval(); model.load_state_dict(st['model'])
for p in model.parameters(): p.requires_grad_(False)
head,dim=_head_module(model,cfg['model']); assert dim==1280
weight=head.weight[0].detach().float().cpu().numpy(); del st
cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); mean,std=compute_stats(cache,'train')
features=[]
def hook(m,i,o): features.append(torch.nn.functional.adaptive_avg_pool2d(o.float(),(4,4)).flatten(2).transpose(1,2).half())
h=model.features.register_forward_hook(hook)
def extract(split):
    meta=O/(split+'_meta.npz'); feat=O/(split+'_patches.npy')
    if meta.exists():
        d=dict(np.load(meta,allow_pickle=False)); assert d['checkpoint_sha'].item()==hashlib.sha256(CK.read_bytes()).hexdigest(); return d
    ds=CXRDataset(cache,split,None,None,train=False,mean=mean,std=std)
    assert len(ds)=={'train':30344,'valid':1422}[split]
    assert len(ds.study_list)=={'train':18513,'valid':859}[split]
    mm=np.lib.format.open_memmap(feat,mode='w+',dtype=np.float16,shape=(len(ds),16,dim))
    prob=np.zeros((len(ds),10),np.float32); si=np.zeros(len(ds),np.int64); pos=0
    loader=DataLoader(ds,batch_size=32,shuffle=False,num_workers=3,pin_memory=True)
    with torch.no_grad():
        for k,b in enumerate(loader):
            features.clear(); x=b['image'].cuda(non_blocking=True).repeat(1,3,1,1)
            with torch.amp.autocast('cuda',dtype=torch.float16): out=model(x)
            n=len(x); mm[pos:pos+n]=features[0].cpu().numpy(); prob[pos:pos+n]=out.sigmoid().float().cpu().numpy(); si[pos:pos+n]=b['study_idx'].numpy(); pos+=n
            if k%100==0: print('PATCH_EXTRACT',split,k,len(loader),flush=True)
    assert pos==len(ds); mm.flush(); del mm
    labels=load_label_map(D/(split+'.csv')); rows=list(csv.DictReader(open(D/(split+'.csv')))); groups={r['Study_id']:r['Subject_id'] for r in rows}
    d=dict(study_ids=np.asarray(ds.study_list),si=si,prob=prob,y=np.stack([labels[s] for s in ds.study_list]),groups=np.asarray([groups[s] for s in ds.study_list]),weight=weight,checkpoint_sha=hashlib.sha256(CK.read_bytes()).hexdigest())
    np.savez_compressed(meta,**d); return d
tr=extract('train'); va=extract('valid'); h.remove(); features.clear(); del model,cache; gc.collect(); torch.cuda.empty_cache()
assert not set(tr['groups'])&set(va['groups'])
def prepare(d,split):
    n=len(d['study_ids']); counts=np.bincount(d['si'],minlength=n); assert (counts>0).all()
    idx=np.zeros((n,counts.max()),np.int64); mask=np.zeros_like(idx,dtype=np.float32); offset=np.zeros(n,np.int64)
    for i,s in enumerate(d['si']): idx[s,offset[s]]=i; mask[s,offset[s]]=1; offset[s]+=1
    assert mask.sum()==len(d['si'])
    return dict(f=torch.from_numpy(np.load(O/(split+'_patches.npy'))).cuda(),idx=torch.from_numpy(idx).cuda(),mask=torch.from_numpy(mask).cuda(),p=torch.from_numpy(d['prob'][:,0]).cuda(),y=torch.from_numpy(d['y'][:,0]).float().cuda(),count=counts)
T=prepare(tr,'train'); V=prepare(va,'valid')

from gpt_c_research_common import guard,stratified_batches
# Study pooled features, normalization refit separately on each training partition.
f=T['f'].float().mean(1); means=torch.zeros((len(tr['y']),dim),device='cuda'); means.index_add_(0,torch.from_numpy(tr['si']).cuda(),f); means/=torch.from_numpy(T['count']).cuda()[:,None]; del f
w=torch.from_numpy(weight).cuda(); ALPHA=.5

def forward(d,q,mu,sd,ii):
    ix=d['idx'][ii]; mask=d['mask'][ii]; f=d['f'][ix].float(); a=torch.softmax(((f-mu)/sd)@q/(dim**.5),dim=-1); score=f@w
    residual=ALPHA*((a*score).sum(-1)-score.mean(-1)); p=d['p'][ix]; e=torch.exp(residual.clamp(-30,30))
    revised=p*e/(1-p+p*e) # odds update preserves native tiny probabilities at zero residual
    return (revised*mask).sum(-1)/mask.sum(-1)
def predict(d,pars,indices):
    out=[]
    with torch.no_grad():
        for k in range(0,len(indices),128): guard(); out.append(forward(d,*pars,torch.as_tensor(indices[k:k+128],device='cuda')).cpu().numpy())
    return np.concatenate(out)
def fit(indices,lam,tag):
    guard(); ii=torch.as_tensor(indices,device='cuda'); mu=means[ii].mean(0); sd=means[ii].std(0,unbiased=False).clamp_min(.05); q=torch.zeros(dim,device='cuda',requires_grad=True); opt=torch.optim.Adam([q],lr=.02); y=tr['y'][:,0]; pw=min(10.,(len(indices)-y[indices].sum())/y[indices].sum()); losses=[]
    for ep in range(6):
        total=0.; seen_count=0
        for ids in stratified_batches(indices,y,20261029+ep,128):
            guard(); ii=torch.as_tensor(ids,device='cuda'); p=forward(T,q,mu,sd,ii).clamp(1e-6,1-1e-6); yy=T['y'][ii]; loss=-(pw*yy*p.log()+(1-yy)*torch.log1p(-p)).mean()+lam*q.square().mean(); assert torch.isfinite(loss)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([q],5.); opt.step(); total+=float(loss.detach())*len(ids); seen_count+=len(ids)
        assert seen_count==len(indices); losses.append(total/seen_count); print('C1_FIT',tag,lam,ep+1,losses[-1],flush=True)
    return [q.detach(),mu,sd],losses
trials=[]
for seed in [20261029,20261030]:
    it,ih=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(tr['y'],groups=tr['groups'])); assert not set(tr['groups'][it])&set(tr['groups'][ih])
    for lam in [.01,.1]:
        pars,loss=fit(it,lam,'holdout_'+str(seed)); pp=predict(T,pars,ih); p0=predict(T,[torch.zeros_like(pars[0]),*pars[1:]],ih); row=dict(seed=seed,l2=lam,auc=float(roc_auc_score(tr['y'][ih,0],pp)),baseline=float(roc_auc_score(tr['y'][ih,0],p0)),loss=loss); trials.append(row); print('C1_HOLDOUT',row,flush=True)
lam=max([.01,.1],key=lambda l:np.mean([t['auc'] for t in trials if t['l2']==l])); pars,loss=fit(np.arange(len(tr['y'])),lam,'full_train'); vi=np.arange(len(va['y'])); pv=predict(V,pars,vi); zero=predict(V,[torch.zeros_like(pars[0]),*pars[1:]],vi)
Z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); K=np.load(R/'results/gpt_20261029_a/c1_candidates/k02/predictions.npz'); assert np.array_equal(Z['study_ids'],va['study_ids'])
print('K02_REFERENCE_KEYS',K.files,flush=True)
# Reference key was verified in prior candidate export: valid/test predictions.
reference=K['valid']; assert reference.shape==(859,10); assert np.max(abs(zero-reference[:,0]))<2e-6
M=json.load(open(R/'results/gpt_20261029_a/c1_candidates/k02_specialist/per_class_members.json')); M=M.get('per_class_members',M)
def member_prob(m): return reference if m==CK.parent.name else Z[m+'__probs']
base=np.column_stack([np.mean([member_prob(m)[:,j].astype(float) for m in M['c'+str(j+1)]],axis=0) for j in range(10)]); assert abs(roc_auc_score(va['y'],base)-.8223924064945025)<1e-9
new=base.copy(); new[:,0]=pv; assert np.array_equal(new[:,1:],base[:,1:]); report=dict(job=os.getenv('SLURM_JOB_ID'),design='k02 frozen spatial c1 attention; train-patient head holdouts, NOT independent backbone OOF',trials=trials,selected_l2=lam,train_images=30344,train_studies=18513,train_positive=int(tr['y'][:,0].sum()),valid_positive=int(va['y'][:,0].sum()),identity_max_abs=float(abs(zero-reference[:,0]).max()),c1_baseline=float(roc_auc_score(va['y'][:,0],reference[:,0])),c1_spatial=float(roc_auc_score(va['y'][:,0],pv)),macro_baseline=float(roc_auc_score(va['y'],base)),macro=float(roc_auc_score(va['y'],new)))
np.savez_compressed(O/'query.npz',query=pars[0].cpu(),mu=pars[1].cpu(),sd=pars[2].cpu(),weight=weight,alpha=.5,valid_prob=pv,study_ids=va['study_ids'],source_sha256=va['checkpoint_sha']); (O/'summary.json').write_text(json.dumps(report,indent=2)); print('C1_SPATIAL_DONE',report,flush=True)
