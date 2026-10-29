"""c8-only spatial query: frozen i05; zero query exactly preserves original output.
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
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_b/spatial'; O.mkdir(parents=True,exist_ok=True)
D=Path.home()/'projects/cxr-data/extracted/cxr_first'
CK=R/'results/batch_20261105_a/i05_efficientnetv2s_full_e6_grouped_hflip_s7/best.pth'
assert torch.cuda.is_available() and os.getenv('SLURM_JOB_ID'); torch.set_num_threads(4)
torch.manual_seed(20261029); np.random.seed(20261029)
st=torch.load(CK,map_location='cpu',weights_only=False); cfg=st['config']
assert cfg['valid_official'] and not cfg.get('init_from') and not cfg.get('distill_from')
met=json.load(open(CK.parent/'metrics.json')); assert met['train_images']==30344
model=build_model(cfg['model'],10,pretrained=False,size=320).cuda().eval(); model.load_state_dict(st['model'])
for p in model.parameters(): p.requires_grad_(False)
head,dim=_head_module(model,cfg['model']); assert dim==1280
weight=head.weight[7].detach().float().cpu().numpy(); del st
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
    return dict(f=torch.from_numpy(np.load(O/(split+'_patches.npy'))).cuda(),idx=torch.from_numpy(idx).cuda(),mask=torch.from_numpy(mask).cuda(),p=torch.from_numpy(d['prob'][:,7]).cuda(),y=torch.from_numpy(d['y'][:,7]).float().cuda(),count=counts)
T=prepare(tr,'train'); V=prepare(va,'valid')
itz,ih=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261029).split(tr['y'],groups=tr['groups']))
assert not set(tr['groups'][itz])&set(tr['groups'][ih])
old=np.load(R/'results/gpt_20261029_a/study_head/train_features.npz'); assert np.array_equal(old['study_ids'],tr['study_ids'])
mu=torch.from_numpy(old['mean'][itz].mean(0)).cuda(); sd=torch.from_numpy(np.maximum(old['mean'][itz].std(0),.05)).cuda(); w=torch.from_numpy(weight).cuda(); del old
ALPHA=.5; EPOCHS=6
# Uniform pooled control is mathematically zero at q=0; other nine outputs are copied.
def forward(d,q,ii):
    ix=d['idx'][ii]; mask=d['mask'][ii]; f=d['f'][ix].float()
    a=torch.softmax(((f-mu)/sd)@q/(dim**.5),dim=-1)
    score=f@w; residual=ALPHA*((a*score).sum(-1)-score.mean(-1))
    p=d['p'][ix].clamp(1e-5,1-1e-5); z=torch.logit(p)+residual
    return (torch.sigmoid(z)*mask).sum(-1)/mask.sum(-1)
def predict(d,q,ii):
    with torch.no_grad(): return np.concatenate([forward(d,q,torch.as_tensor(ii[k:k+128],device='cuda')).cpu().numpy() for k in range(0,len(ii),128)])
zero=torch.zeros(dim,device='cuda'); vi=np.arange(len(va['y']))
vp0=predict(V,zero,vi)
sums=np.zeros((len(vi),10)); np.add.at(sums,va['si'],va['prob'].astype(float)); original=(sums/V['count'][:,None]).astype(np.float32)
identity=float(np.max(abs(vp0-original[:,7]))); assert identity<2e-6,identity
z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); assert np.array_equal(z['study_ids'],va['study_ids'])
member=CK.parent.name; err=float(abs(z[member+'__probs']-original).max()); assert err<2e-4,err
tab=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; base=np.column_stack([np.mean([z[m+'__probs'][:,j].astype(float) for m in tab['c'+str(j+1)]],axis=0) for j in range(10)])
assert abs(roc_auc_score(va['y'],base)-.821252588854024)<1e-9
alltrain=np.arange(len(tr['y']))
def fit(indices,lam,tag):
    torch.manual_seed(20261029); q=torch.zeros(dim,device='cuda',requires_grad=True); opt=torch.optim.Adam([q],lr=.02)
    yy=tr['y'][indices,7]; pw=min(10.,(len(yy)-yy.sum())/yy.sum()); rng=np.random.default_rng(20261029)
    for ep in range(EPOCHS):
        order=rng.permutation(indices); total=0.
        for k in range(0,len(order),128):
            ii=torch.as_tensor(order[k:k+128],device='cuda'); y=T['y'][ii]; p=forward(T,q,ii).clamp(1e-6,1-1e-6)
            loss=-(pw*y*torch.log(p)+(1-y)*torch.log1p(-p)).mean()+lam*q.square().mean()
            opt.zero_grad(); loss.backward()
            if ep==0 and k==0: assert q.grad.norm()>0 and torch.isfinite(q.grad).all()
            opt.step(); total+=float(loss.detach())*len(ii)
        print('SPATIAL_FIT',tag,lam,ep+1,total/len(indices),float(q.detach().norm()),flush=True)
    return q.detach()
trials=[]; best=None
for lam in [.01,.001]:
    q=fit(itz,lam,'train_group_holdout'); p=predict(T,q,ih); auc=float(roc_auc_score(tr['y'][ih,7],p)); trials.append(dict(l2=lam,auc=auc))
    if best is None or auc>best['auc']: best=trials[-1]
q=fit(alltrain,best['l2'],'full_train_refit'); pv=predict(V,q,vi)
new=base.copy(); new[:,7]+=(pv.astype(float)-original[:,7].astype(float))/len(tab['c8'])
blend=base.copy(); blend[:,7]=.5*base[:,7]+.5*pv
assert np.array_equal(new[:,[j for j in range(10) if j!=7]],base[:,[j for j in range(10) if j!=7]])
report=dict(design='c8 spatial query; frozen i05; 4x4 patches; alpha=.5; six fixed epochs; train subject holdout not backbone OOF',job=os.getenv('SLURM_JOB_ID'),parameters=dim,train_images=len(tr['si']),train_studies=len(tr['y']),identity_max_abs=identity,member_reproduction_max_abs=err,trials=trials,selected=best,baseline_macro=float(roc_auc_score(va['y'],base)),baseline_c8=float(roc_auc_score(va['y'][:,7],base[:,7])),head_c8=float(roc_auc_score(va['y'][:,7],pv)),replacement_c8=float(roc_auc_score(va['y'][:,7],new[:,7])),replacement_macro=float(roc_auc_score(va['y'],new)),half_blend_c8=float(roc_auc_score(va['y'][:,7],blend[:,7])),half_blend_macro=float(roc_auc_score(va['y'],blend)),official_valid_status='exploratory; reused for prior backbone and ensemble selection; no online result')
np.savez_compressed(O/'query.npz',query=q.cpu().numpy(),mu=mu.cpu().numpy(),sd=sd.cpu().numpy(),weight=weight,alpha=ALPHA,valid_prob=pv,study_ids=va['study_ids'])
(O/'summary.json').write_text(json.dumps(report,indent=2)); print('SPATIAL_DONE',report,flush=True)
