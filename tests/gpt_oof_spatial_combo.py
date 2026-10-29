"""Outer-patient OOF spatial heads and nested spatial+context combination.
Replicates round B spatial recipe: training-head holdout L2 [.01,.001], 6 epochs,
normalization from that training-head subset, then all outer-training studies.
"""
import os,sys,json,gc
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model,_head_module
from gpt_c_research_common import guard,R
assert torch.cuda.is_available() and os.getenv('SLURM_JOB_ID'); torch.set_num_threads(4)
O=R/'results/gpt_20261029_c/oof'; S=O/'spatial'; S.mkdir(exist_ok=True); D=Path.home()/'projects/cxr-data/extracted/cxr_first'; cachepath=Path.home()/'projects/cxr-cache/v1_320'
a=np.load(O/'oof_predictions.npz'); ids=a['study_ids']; y=a['y']; groups=a['groups']; assignment=a['fold']; base=a['probs'].astype(float); where={s:i for i,s in enumerate(ids)}; folds=json.load(open(R/'tests/gpt_oof3_20261029.json'))['folds']; out=np.full(len(ids),np.nan); reports=[]
for fold in folds:
    guard(); k=fold['fold']; cfg=json.load(open(R/('tests/gpt_oof_fold'+str(k)+'_20261029.json'))); ck=O/('fold'+str(k))/'epoch_06.pth'; st=torch.load(ck,map_location='cpu',weights_only=False); assert st['epoch']==6; model=build_model(cfg['model'],10,pretrained=False,size=320).cuda().eval(); model.load_state_dict(st['model']); head,dim=_head_module(model,cfg['model']); w=head.weight[7].detach().float().clone(); del st
    cache=CXRCache(cachepath); labels=load_label_map(D/'train.csv'); fs=[]; gs=[]
    def hook(m,i,o):
        fs.append(torch.nn.functional.adaptive_avg_pool2d(o.float(),(4,4)).flatten(2).transpose(1,2).half()); gs.append(torch.nn.functional.adaptive_avg_pool2d(o,(1,1)).flatten(1).float())
    h=model.features.register_forward_hook(hook)
    def extract(studies,tag):
        ds=CXRDataset(cache,'train',labels,studies,False,cfg['norm_mean'],cfg['norm_std']); n=len(ds); ns=len(ds.study_list); feats=np.empty((n,16,dim),np.float16); sums=np.zeros((ns,dim)); p=np.empty(n,np.float32); si=np.empty(n,np.int64); pos=0
        with torch.no_grad():
            for b in DataLoader(ds,batch_size=32,shuffle=False,num_workers=3,pin_memory=True):
                guard(); fs.clear(); gs.clear(); x=b['image'].cuda(non_blocking=True).repeat(1,3,1,1)
                with torch.autocast('cuda',dtype=torch.float16): z=model(x)
                nb=len(x); feats[pos:pos+nb]=fs[0].cpu().numpy(); p[pos:pos+nb]=z.sigmoid().float()[:,7].cpu().numpy(); ii=b['study_idx'].numpy(); si[pos:pos+nb]=ii; np.add.at(sums,ii,gs[0].cpu().numpy().astype(float)); pos+=nb
        assert pos==n; counts=np.bincount(si,minlength=ns); ix=np.zeros((ns,counts.max()),np.int64); mask=np.zeros_like(ix,dtype=np.float32); offsets=np.zeros(ns,np.int64)
        for i,s in enumerate(si): ix[s,offsets[s]]=i; mask[s,offsets[s]]=1; offsets[s]+=1
        globalidx=np.array([where[s] for s in ds.study_list]); avg=np.zeros(ns); np.add.at(avg,si,p.astype(float)); original=(avg/counts).astype(np.float32)
        result=dict(f=torch.from_numpy(feats).cuda(),p=torch.from_numpy(p).cuda(),idx=torch.from_numpy(ix).cuda(),mask=torch.from_numpy(mask).cuda(),means=torch.from_numpy((sums/counts[:,None]).astype(np.float32)).cuda(),y=torch.from_numpy(y[globalidx,7]).float().cuda(),groups=groups[globalidx],globalidx=globalidx,original=original,n_images=n)
        print('SPATIAL_OOF_EXTRACT',k,tag,n,ns,flush=True); return result
    T=extract(fold['train_studies'],'train'); V=extract(fold['val_studies'],'heldout'); assert T['n_images']+V['n_images']==30344; assert np.array_equal(V['original'],base[V['globalidx'],7].astype(np.float32)); h.remove(); del model,cache; fs.clear(); gs.clear(); gc.collect(); torch.cuda.empty_cache()
    it,ih=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261029).split(T['globalidx'],groups=T['groups'])); assert not set(T['groups'][it])&set(T['groups'][ih]); ti=torch.as_tensor(it,device='cuda'); mu=T['means'][ti].mean(0); sd=T['means'][ti].std(0,unbiased=False).clamp_min(.05)
    def forward(d,q,ii):
        ix=d['idx'][ii]; mask=d['mask'][ii]; f=d['f'][ix].float(); att=torch.softmax(((f-mu)/sd)@q/(dim**.5),dim=-1); score=f@w; residual=.5*((att*score).sum(-1)-score.mean(-1)); p=d['p'][ix].clamp(1e-5,1-1e-5); return (torch.sigmoid(torch.logit(p)+residual)*mask).sum(-1)/mask.sum(-1)
    def predict(d,q,indices):
        with torch.no_grad(): return np.concatenate([forward(d,q,torch.as_tensor(indices[s:s+128],device='cuda')).cpu().numpy() for s in range(0,len(indices),128)])
    def fit(indices,lam):
        torch.manual_seed(20261029); q=torch.zeros(dim,device='cuda',requires_grad=True); opt=torch.optim.Adam([q],lr=.02); yy=T['y'][torch.as_tensor(indices,device='cuda')]; pw=min(10.,float((len(yy)-yy.sum())/yy.sum())); rng=np.random.default_rng(20261029)
        for ep in range(6):
            order=rng.permutation(indices); seen=0
            for pos in range(0,len(order),128):
                guard(); ii=torch.as_tensor(order[pos:pos+128],device='cuda'); p=forward(T,q,ii).clamp(1e-6,1-1e-6); yy=T['y'][ii]; loss=-(pw*yy*p.log()+(1-yy)*torch.log1p(-p)).mean()+lam*q.square().mean(); opt.zero_grad(); loss.backward(); opt.step(); seen+=len(ii)
            assert seen==len(indices)
        return q.detach()
    trials=[]
    for lam in [.01,.001]:
        q=fit(it,lam); pp=predict(T,q,ih); trials.append(dict(l2=lam,auc=float(roc_auc_score(T['y'][torch.as_tensor(ih,device='cuda')].cpu(),pp))))
    lam=max(trials,key=lambda t:t['auc'])['l2']; q=fit(np.arange(len(T['globalidx'])),lam); pv=predict(V,q,np.arange(len(V['globalidx']))); out[V['globalidx']]=pv; row=dict(fold=k,selected_l2=lam,trials=trials,c8_baseline=float(roc_auc_score(y[V['globalidx'],7],V['original'])),c8_spatial=float(roc_auc_score(y[V['globalidx'],7],pv))); reports.append(row)
    np.savez_compressed(S/('fold'+str(k)+'_head.npz'),query=q.cpu(),mu=mu.cpu(),sd=sd.cpu(),weight=w.cpu(),alpha=.5); print('SPATIAL_OOF_FOLD',row,flush=True); del T,V,q,w; gc.collect(); torch.cuda.empty_cache()
assert np.isfinite(out).all(); nested=np.load(O/'nested_predictions.npz'); assert np.array_equal(ids,nested['study_ids']); tree=nested['tree'][:,7]; p=np.clip(base[:,7],1e-12,1-1e-12); t=np.clip(tree,1e-12,1-1e-12); e=np.exp(np.clip(np.log(t/(1-t))-np.log(p/(1-p)),-30,30)); combo=out*e/(1-out+out*e)
report=dict(job=os.getenv('SLURM_JOB_ID'),nested_patient_isolation=True,combination='add fixed spatial and contextual logit residuals; no tuned mixture',baseline_c8=float(roc_auc_score(y[:,7],base[:,7])),spatial_c8=float(roc_auc_score(y[:,7],out)),combined_c8=float(roc_auc_score(y[:,7],combo)),spatial_folds=reports,combined_folds=[dict(fold=f,baseline=float(roc_auc_score(y[assignment==f,7],base[assignment==f,7])),spatial=float(roc_auc_score(y[assignment==f,7],out[assignment==f])),combined=float(roc_auc_score(y[assignment==f,7],combo[assignment==f]))) for f in range(3)])
np.savez_compressed(S/'predictions.npz',study_ids=ids,spatial=out,combined=combo); (S/'summary.json').write_text(json.dumps(report,indent=2)); print('SPATIAL_COMBO_OOF_DONE',report,flush=True)
