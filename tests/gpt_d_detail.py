"""Paired high-detail vs low-detail controls: same views, backbone, steps and head.
Two fixed crops plus global view, shared trainable EfficientNetV2-S; BN running
statistics frozen in both arms. Low arm crops from 320 cache; raw arm from original JPEG.
"""
import os,sys,json,time,hashlib,gc,math,argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from sklearn.metrics import roc_auc_score
from gpt_d_fullnetwork import R,O,guard,seed,sha,score,RID
from gpt_d_native_crops import crops
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model,GroupedStudyBatchSampler,study_labels_from
class DetailModel(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.base=build_model('efficientnet_v2_s',10,False,320); dim=self.base.classifier[-1].in_features; self.local=torch.nn.Linear(dim*2,10,bias=False); torch.nn.init.zeros_(self.local.weight); self.drop=torch.nn.Dropout(.2)
    def fuse(self,f):
        local=torch.cat([(f[:,1]+f[:,2])*.5,(f[:,1]-f[:,2]).abs()],1); return self.base.classifier(f[:,0])+self.local(self.drop(local))
    def forward(self,x):
        b,v,c,h,w=x.shape; f=self.base.avgpool(self.base.features(x.reshape(b*v,c,h,w).repeat(1,3,1,1))).flatten(1).reshape(b,v,-1); return self.fuse(f)
class DetailData(Dataset):
    def __init__(self,ds,arm,train): self.ds=ds; self.arm=arm; self.train=train; self.mm=None
    def __len__(self): return len(self.ds)
    def __getitem__(self,k):
        i=self.ds.indices[k]; g=self.ds.cache.image(i).copy()
        if self.arm=='raw':
            if self.mm is None: self.mm=np.load(O/'detail_cache/native_crops.npy',mmap_mode='r')
            local=self.mm[i].copy()
        else: local=crops(g)
        x=torch.from_numpy(np.concatenate([g[None],local],axis=0)).float().unsqueeze(1)/255
        if self.train and torch.rand(())<.5: x=x.flip(-1)
        x=(x-self.mean)/self.std
        return dict(image=x,label=torch.from_numpy(self.ds.labels[k].copy()),idx=i,study_idx=self.ds.study_idx[k])
@torch.no_grad()
def infer(model,ds):
    model.eval(); sums=np.zeros((len(ds.ds.study_list),10)); counts=np.zeros(len(sums),int)
    for b in DataLoader(ds,batch_size=16,shuffle=False,num_workers=2,pin_memory=True):
        guard()
        with torch.autocast('cuda',dtype=torch.float16): p=model(b['image'].cuda(non_blocking=True)).sigmoid().float().cpu().numpy()
        si=b['study_idx'].numpy(); np.add.at(sums,si,p.astype(float)); np.add.at(counts,si,1)
    assert counts.sum()==len(ds) and (counts>0).all(); return (sums/counts[:,None]).astype(np.float32)
def make_data(base,arm,train,mean,std):
    d=DetailData(base,arm,train); d.mean=mean; d.std=std; return d
def run(stage,f,epochs):
    guard(); C=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); data=Path.home()/'projects/cxr-data/extracted/cxr_first'; labels=load_label_map(data/'train.csv'); complete=json.load(open(O/'detail_cache/COMPLETE.json')); assert complete['shape']==[33984,2,320,320]; assert complete['index_sha256']==sha(C.dir/'index.json')
    if stage=='oof':
        split=json.load(open(R/'tests/gpt_oof3_20261029.json'))['folds'][f]; cfg=json.load(open(R/('tests/gpt_oof_fold'+str(f)+'_20261029.json'))); ti=split['train_studies']; vi=split['val_studies']; vs='train'; vl=labels; source=R/('results/gpt_20261029_c/oof/fold'+str(f)+'/epoch_06.pth'); m=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz'); groups=dict(zip(m['study_ids'],m['groups'])); assert not {groups[s] for s in ti}&{groups[s] for s in vi}
    else:
        ti=vi=None; vs='valid'; vl=load_label_map(data/'valid.csv'); cfg=dict(norm_mean=.492905,norm_std=.293502); source=R/'results/batch_20261105_a'/RID/'best.pth'; assert sha(source)=='75e522aac3a8a7652201744a4f4d78d78441897b1830510302368ffbefdb7720'
    tr=CXRDataset(C,'train',labels,ti,False,cfg['norm_mean'],cfg['norm_std']); va=CXRDataset(C,vs,vl,vi,False,cfg['norm_mean'],cfg['norm_std']); yy=study_labels_from(tr); vy=study_labels_from(va); assert len(tr)==(30344 if stage=='full' else [20022,20392,20274][f]); p=torch.tensor(yy.mean(0),device='cuda'); pw=((1-p)/p).clamp(max=10); summaries=[]; parent=O/'detail'/stage/('fold'+str(f)); parent.mkdir(parents=True,exist_ok=True); common=dict(stage=stage,fold=f,epochs=epochs,seed=20261030,source=str(source.relative_to(R)),source_sha256=sha(source),batch_images=32,lr=1e-5,head_lr=1e-4,weight_decay=1e-4,hflip=.5,bn_running_stats='frozen',amp_initial_scale=1024.,amp_growth_interval=1000000,norm_mean=cfg['norm_mean'],norm_std=cfg['norm_std'],views='global plus two fixed crops, shared backbone')
    for arm in ['low','raw']:
        dest=parent/arm; dest.mkdir(exist_ok=True); config={**common,'detail_source':arm}; (dest/'config.json').write_text(json.dumps(config,indent=2))
        if (dest/'summary.json').exists(): summaries.append(json.load(open(dest/'summary.json'))); continue
        seed(common['seed']); model=DetailModel().cuda(); ck=torch.load(source,map_location='cpu',weights_only=False); model.base.load_state_dict(ck['model']); del ck; assert all(p.requires_grad for p in model.parameters()); first=next(model.base.parameters()); before=first.detach().clone(); head=model.base.classifier[-1]; head_ids={id(p) for p in head.parameters()}|{id(p) for p in model.local.parameters()}; opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if id(p) not in head_ids],'lr':1e-5},{'params':[p for p in model.parameters() if id(p) in head_ids],'lr':1e-4}],weight_decay=1e-4); scaler=torch.amp.GradScaler('cuda',init_scale=1024.,growth_interval=1000000); train=make_data(tr,arm,True,cfg['norm_mean'],cfg['norm_std']); valid=make_data(va,arm,False,cfg['norm_mean'],cfg['norm_std']); sampler=GroupedStudyBatchSampler(tr.study_idx,32,True,common['seed']); loader=DataLoader(train,batch_sampler=sampler,num_workers=2,pin_memory=True); start=time.time(); steps=0; order=hashlib.sha256(); histories=[]; model.eval(); testf=torch.randn(3,3,model.base.classifier[-1].in_features,device='cuda'); assert torch.equal(model.fuse(testf),model.base.classifier(testf[:,0])); seed(common['seed'])
        for ep in range(epochs):
            guard(); sampler.set_epoch(ep); model.train()
            for layer in model.modules():
                if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm): layer.eval()
            factor=.5*(1+math.cos(math.pi*ep/epochs)); opt.param_groups[0]['lr']=1e-5*factor; opt.param_groups[1]['lr']=1e-4*factor; seen=[]; losses=[]; et=time.time()
            for b in loader:
                guard(); ix=b['idx'].numpy(); seen.extend(ix.tolist()); order.update(ix.tobytes()); x=b['image'].cuda(non_blocking=True); y=b['label'].cuda(); si=b['study_idx'].cuda(); opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16): logits=model(x)
                prob=logits.float().sigmoid(); uniq,inv=torch.unique(si,return_inverse=True); cnt=torch.bincount(inv,minlength=len(uniq)).float(); pp=torch.zeros((len(uniq),10),device='cuda').index_add(0,inv,prob)/cnt[:,None]; ys=torch.zeros_like(pp).index_add(0,inv,y)/cnt[:,None]; pp=pp.clamp(1e-6,1-1e-6); loss=-(pw*ys*pp.log()+(1-ys)*torch.log1p(-pp)).mean(); assert torch.isfinite(loss); scaler.scale(loss).backward(); scaler.unscale_(opt); norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.); assert torch.isfinite(norm),(stage,f,arm,ep,steps,'nonfinite_gradient',float(norm),scaler.get_scale()); scaler.step(opt); scaler.update(); steps+=1; losses.append(float(loss.detach()))
            assert len(seen)==len(tr) and set(seen)==set(tr.indices); row=dict(epoch=ep+1,steps=steps,loss=float(np.mean(losses)),seconds=time.time()-et); histories.append(row); (dest/'history.json').write_text(json.dumps(histories,indent=2)); print('DETAIL_EPOCH',stage,f,arm,row,flush=True)
        pred=infer(model,valid); change=float((first.detach()-before).norm()); assert change>0; report=dict(config=config,job=os.environ['SLURM_JOB_ID'],train_images=len(tr),train_studies=len(tr.study_list),heldout_studies=len(va.study_list),steps=steps,order_sha256=order.hexdigest(),all_trainable_parameters=sum(p.numel() for p in model.parameters()),first_conv_change_norm=change,minutes=(time.time()-start)/60,**score(vy,pred)); np.savez_compressed(dest/'predictions.npz',study_ids=np.asarray(va.study_list),probs=pred,y=vy); torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},config=config,epoch=epochs,train_images=len(tr)),dest/'final.pth'); report['checkpoint_sha256']=sha(dest/'final.pth'); (dest/'summary.json').write_text(json.dumps(report,indent=2)); summaries.append(report); print('DETAIL_DONE',stage,f,arm,report,flush=True); del model,opt,loader,train,valid; gc.collect(); torch.cuda.empty_cache()
    a,b=summaries; assert a['steps']==b['steps'] and a['order_sha256']==b['order_sha256']; assert {k for k in a['config'] if a['config'][k]!=b['config'][k]}=={'detail_source'}; print('DETAIL_MATCHED_PAIR_PASS',stage,f,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--stage',choices=['oof','full'],default='oof'); ap.add_argument('--folds',default='0'); ap.add_argument('--epochs',type=int,default=2); args=ap.parse_args(); torch.set_num_threads(4); assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available()
    for f in ([0] if args.stage=='full' else [int(x) for x in args.folds.split(',')]): run(args.stage,f,args.epochs)
