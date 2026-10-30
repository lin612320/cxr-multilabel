"""Round E DINOv2-B register transfer: fixed epoch budget, patient OOF.
General LVD-142M Apache-2.0 weights only. No medical pretrained weights or test fitting.
"""
import os,sys,json,time,math,random,hashlib,argparse,gc
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'; sys.path.insert(0,str(R)); sys.path.insert(0,str(O/'deps'))
import timm
from timm.models.vision_transformer import checkpoint_filter_fn
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import GroupedStudyBatchSampler,study_labels_from
DEADLINE=datetime.fromisoformat('2026-10-30T11:40:00+08:00').timestamp()
SOURCE=O/'pretrained/dinov2_vitb14_reg4_pretrain.pth'; SOURCE_SHA='73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71'
def guard():
    if time.time()>=DEADLINE: raise RuntimeError('COMPUTE_DEADLINE_REACHED')
def seed(v): random.seed(v); np.random.seed(v); torch.manual_seed(v); torch.cuda.manual_seed_all(v)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class DinoClassifier(torch.nn.Module):
    def __init__(self,pretrained=True):
        super().__init__(); self.encoder=timm.create_model('vit_base_patch14_reg4_dinov2',pretrained=False,num_classes=0,img_size=336); assert self.encoder.num_prefix_tokens==5
        if pretrained:
            assert sha(SOURCE)==SOURCE_SHA; sd=torch.load(SOURCE,map_location='cpu',weights_only=True); self.encoder.load_state_dict(checkpoint_filter_fn(sd,self.encoder),strict=True)
        self.head=torch.nn.Sequential(torch.nn.Dropout(.1),torch.nn.Linear(1536,10)); torch.nn.init.normal_(self.head[-1].weight,std=.01); torch.nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406]).reshape(1,3,1,1)); self.register_buffer('rgb_std',torch.tensor([.229,.224,.225]).reshape(1,3,1,1))
    def forward(self,x):
        x=torch.nn.functional.interpolate(x,size=(336,336),mode='bilinear',align_corners=False).repeat(1,3,1,1); x=(x-self.rgb_mean)/self.rgb_std; f=self.encoder.forward_features(x); f=torch.cat([f[:,0],f[:,5:].mean(1)],dim=1); return self.head(f)
    def trainable(self,epoch):
        for p in self.encoder.parameters(): p.requires_grad_(False)
        if epoch>0:
            for block in list(self.encoder.blocks)[8:]:
                for p in block.parameters(): p.requires_grad_(True)
            for p in self.encoder.norm.parameters(): p.requires_grad_(True)
        for p in self.head.parameters(): p.requires_grad_(True)
def score(y,p): return dict(macro=float(roc_auc_score(y,p)),per_class=roc_auc_score(y,p,average=None).tolist())
@torch.no_grad()
def predict(model,ds):
    model.eval(); sums=np.zeros((len(ds.study_list),10)); counts=np.zeros(len(ds.study_list),int)
    for b in DataLoader(ds,batch_size=32,shuffle=False,num_workers=2,pin_memory=True):
        guard(); x=b['image'].cuda(non_blocking=True)
        with torch.autocast('cuda',dtype=torch.bfloat16): p=model(x).float().sigmoid().cpu().numpy()
        ii=b['study_idx'].numpy(); np.add.at(sums,ii,p.astype(float)); np.add.at(counts,ii,1)
    assert (counts>0).all() and counts.sum()==len(ds); return (sums/counts[:,None]).astype(np.float32)
def run(stage,f,epochs=5):
    guard(); dest=O/'dino'/stage/('fold'+str(f)); dest.mkdir(parents=True,exist_ok=True)
    if (dest/'summary.json').exists(): print('DINO_RESUME_DONE',dest,flush=True); return
    data=Path.home()/'projects/cxr-data/extracted/cxr_first'; cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); lm=load_label_map(data/'train.csv')
    if stage=='oof':
        split=json.load(open(R/'tests/gpt_oof3_20261029.json'))['folds'][f]; tid=split['train_studies']; vid=split['val_studies']; vs='train'; vl=lm
        d=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz'); gm=dict(zip(d['study_ids'],d['groups'])); assert not {gm[s] for s in tid}&{gm[s] for s in vid}
    else: tid=None; vid=None; vs='valid'; vl=load_label_map(data/'valid.csv')
    tr=CXRDataset(cache,'train',lm,tid,False,0.,1.); va=CXRDataset(cache,vs,vl,vid,False,0.,1.); assert len(tr)==(30344 if stage=='full' else [20022,20392,20274][f]); y=study_labels_from(tr); vy=study_labels_from(va); assert len(y)==(18513 if stage=='full' else [12219,12434,12373][f]); assert tr[0]['image'].min()>=0 and tr[0]['image'].max()<=1
    config=dict(stage=stage,fold=f,epochs=epochs,seed=20261030,model='vit_base_patch14_reg4_dinov2',timm=timm.__version__,source_sha256=SOURCE_SHA,source='https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth',pretraining='LVD-142M natural images; Apache-2.0',input='official crop_black gray320 cache -> bilinear336 -> RGB ImageNet normalization',pool='concat CLS and mean patch tokens; exclude 4 registers',adaptation='epoch1 head only; epochs2-5 last4blocks+norm+head',batch_images=32,body_lr=2e-5,head_lr=2e-4,probe_lr=1e-3,weight_decay=.01,loss='image BCE pos_weight min(10,negative/positive study prior)',augmentation='hflip .5; brightness +/- .03; contrast .95..1.05; no random crop',train_images=len(tr),train_studies=len(y),validation='fixed final epoch; no checkpoint selection',precision='BF16 autocast; FP32 sigmoid and loss')
    (dest/'config.json').write_text(json.dumps(config,indent=2)); seed(config['seed']); model=DinoClassifier().cuda(); model.trainable(1); body=[p for p in model.encoder.parameters() if p.requires_grad]; opt=torch.optim.AdamW([{'params':body,'lr':2e-5},{'params':model.head.parameters(),'lr':1e-3}],weight_decay=.01); pw=torch.tensor(np.minimum(10,(1-y.mean(0))/y.mean(0)),device='cuda'); sampler=GroupedStudyBatchSampler(tr.study_idx,32,True,config['seed']); loader=DataLoader(tr,batch_sampler=sampler,num_workers=2,pin_memory=True); histories=[]; steps=0; order=hashlib.sha256(); start=time.time(); initial=model.encoder.blocks[8].attn.qkv.weight.detach().clone(); frozen=model.encoder.patch_embed.proj.weight.detach().clone(); firstgrad=None
    for ep in range(epochs):
        guard(); sampler.set_epoch(ep); model.train(); model.trainable(ep); factor=.5*(1+math.cos(math.pi*max(0,ep-1)/max(1,epochs-1))); opt.param_groups[0]['lr']=2e-5*factor; opt.param_groups[1]['lr']=1e-3 if ep==0 else 2e-4*factor; seen=[]; losses=[]; et=time.time()
        for bi,b in enumerate(loader):
            guard(); ii=b['idx'].numpy(); seen.extend(ii.tolist()); order.update(ii.tobytes()); x=b['image'].cuda(non_blocking=True); yy=b['label'].cuda(non_blocking=True); flip=torch.rand(len(x),device='cuda')<.5; x[flip]=x[flip].flip(-1); x=(x*(.95+.1*torch.rand(len(x),1,1,1,device='cuda'))+(.06*torch.rand(len(x),1,1,1,device='cuda')-.03)).clamp(0,1); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16): logits=model(x)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),yy,pos_weight=pw); assert torch.isfinite(loss); loss.backward(); norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.); assert torch.isfinite(norm); opt.step(); steps+=1; losses.append(float(loss.detach()))
            if ep>0 and firstgrad is None: firstgrad=float(model.encoder.blocks[8].attn.qkv.weight.grad.norm()); assert firstgrad>0
            if bi%200==0: print('DINO_STEP',stage,f,ep+1,bi,len(loader),float(loss.detach()),round(time.time()-et,1),flush=True)
        assert len(seen)==len(tr) and set(seen)==set(tr.indices); row=dict(epoch=ep+1,loss=float(np.mean(losses)),seconds=time.time()-et,steps=steps,train_images=len(seen),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)); histories.append(row); (dest/'history.json').write_text(json.dumps(histories,indent=2)); print('DINO_EPOCH',stage,f,row,flush=True)
        if ep==0: probe=predict(model,va); np.savez_compressed(dest/'probe_predictions.npz',study_ids=np.asarray(va.study_list),y=vy,probs=probe); print('DINO_PROBE',stage,f,score(vy,probe),flush=True)
    pred=predict(model,va); delta=float((model.encoder.blocks[8].attn.qkv.weight-initial).norm()); assert delta>0 and torch.equal(model.encoder.patch_embed.proj.weight,frozen); np.savez_compressed(dest/'predictions.npz',study_ids=np.asarray(va.study_list),y=vy,probs=pred); torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},config=config,train_images=len(tr)),dest/'final.pth'); report=dict(config=config,job=os.getenv('SLURM_JOB_ID'),**score(vy,pred),train_images=len(tr),train_studies=len(y),steps=steps,order_sha256=order.hexdigest(),minutes=(time.time()-start)/60,trained_block_gradient=firstgrad,trained_block_change=delta,frozen_patch_identical=True,checkpoint_sha256=sha(dest/'final.pth')); (dest/'summary.json').write_text(json.dumps(report,indent=2)); print('DINO_DONE',stage,f,json.dumps(report),flush=True); del model,opt,loader; gc.collect(); torch.cuda.empty_cache()
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--stage',choices=['oof','full'],default='oof'); ap.add_argument('--folds',default='0,1,2'); ap.add_argument('--epochs',type=int,default=5); a=ap.parse_args(); torch.set_num_threads(4); assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    for f in ([0] if a.stage=='full' else [int(v) for v in a.folds.split(',')]): run(a.stage,f,a.epochs)
