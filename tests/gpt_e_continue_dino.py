"""Fixed DINO continuation: all blocks versus last four, identical budget/order.
Both start from their own patient-disjoint Round E five-epoch checkpoint.
"""
import os,json,time,math,gc,hashlib,argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from gpt_e_dino import DinoClassifier,CXRCache,CXRDataset,load_label_map,study_labels_from,GroupedStudyBatchSampler,seed,predict,score,guard,sha,R,O

def run(mode,stage,f):
    guard(); dest=O/'continuation'/mode/stage/('fold'+str(f)); dest.mkdir(parents=True,exist_ok=True)
    if (dest/'summary.json').exists(): return
    source=O/'dino'/stage/('fold'+str(f))/'final.pth'; ck=torch.load(source,map_location='cpu',weights_only=False)
    data=Path.home()/'projects/cxr-data/extracted/cxr_first'; cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); lm=load_label_map(data/'train.csv')
    if stage=='oof':
        split=json.load(open(R/'tests/gpt_oof3_20261029.json'))['folds'][f]; tid=split['train_studies']; vid=split['val_studies']; vs='train'; vl=lm; z=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz'); gm=dict(zip(z['study_ids'],z['groups'])); assert not {gm[s] for s in tid}&{gm[s] for s in vid}
    else: tid=None; vid=None; vs='valid'; vl=load_label_map(data/'valid.csv')
    tr=CXRDataset(cache,'train',lm,tid,False,0.,1.); va=CXRDataset(cache,vs,vl,vid,False,0.,1.); y=study_labels_from(tr); vy=study_labels_from(va); assert len(tr)==(30344 if stage=='full' else [20022,20392,20274][f]); assert ck['train_images']==len(tr)
    config=dict(mode=mode,stage=stage,fold=f,seed=20261031,epochs=5,source_sha256=sha(source),body_lr=5e-6,head_lr=5e-5,weight_decay=.01,batch_images=32,augmentation='same hflip/brightness/contrast as initial DINO',loss='same weighted image BCE',checkpoint_selection='fixed final epoch',train_images=len(tr),train_studies=len(y),precision='BF16 autocast FP32 loss/sigmoid')
    (dest/'config.json').write_text(json.dumps(config,indent=2)); seed(config['seed']); net=DinoClassifier(False).cuda(); net.load_state_dict(ck['model'],strict=True); del ck; net.trainable(1)
    if mode=='all':
        for p in net.encoder.parameters(): p.requires_grad_(True)
    opt=torch.optim.AdamW([{'params':[p for p in net.encoder.parameters() if p.requires_grad],'lr':5e-6},{'params':net.head.parameters(),'lr':5e-5}],weight_decay=.01); pw=torch.tensor(np.minimum(10,(1-y.mean(0))/y.mean(0)),device='cuda'); sampler=GroupedStudyBatchSampler(tr.study_idx,32,True,config['seed']); dl=DataLoader(tr,batch_sampler=sampler,num_workers=2,pin_memory=True); history=[]; steps=0; order=hashlib.sha256(); start=time.time(); first=net.encoder.blocks[0].attn.qkv.weight.detach().clone(); last=net.encoder.blocks[8].attn.qkv.weight.detach().clone(); grad0=None
    for ep in range(5):
        guard(); sampler.set_epoch(ep); net.train(); factor=.1+.9*.5*(1+math.cos(math.pi*ep/4)); opt.param_groups[0]['lr']=5e-6*factor; opt.param_groups[1]['lr']=5e-5*factor; seen=[]; losses=[]; et=time.time()
        for bi,b in enumerate(dl):
            guard(); ii=b['idx'].numpy(); seen.extend(ii.tolist()); order.update(ii.tobytes()); x=b['image'].cuda(non_blocking=True); yy=b['label'].cuda(non_blocking=True); flip=torch.rand(len(x),device='cuda')<.5; x[flip]=x[flip].flip(-1); x=(x*(.95+.1*torch.rand(len(x),1,1,1,device='cuda'))+(.06*torch.rand(len(x),1,1,1,device='cuda')-.03)).clamp(0,1); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16): logits=net(x)
            loss=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),yy,pos_weight=pw); assert torch.isfinite(loss); loss.backward(); norm=torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],5.); assert torch.isfinite(norm)
            if grad0 is None and mode=='all': grad0=float(net.encoder.blocks[0].attn.qkv.weight.grad.norm()); assert grad0>0
            opt.step(); steps+=1; losses.append(float(loss.detach()))
        assert len(seen)==len(tr) and set(seen)==set(tr.indices); row=dict(epoch=ep+1,loss=float(np.mean(losses)),seconds=time.time()-et,steps=steps,train_images=len(seen),trainable_parameters=sum(p.numel() for p in net.parameters() if p.requires_grad)); history.append(row); (dest/'history.json').write_text(json.dumps(history,indent=2)); print('CONTINUE_EPOCH',mode,stage,f,json.dumps(row),flush=True)
    p=predict(net,va); change0=float((net.encoder.blocks[0].attn.qkv.weight-first).norm()); change8=float((net.encoder.blocks[8].attn.qkv.weight-last).norm()); assert change8>0; assert (change0>0 if mode=='all' else change0==0)
    np.savez_compressed(dest/'predictions.npz',study_ids=np.asarray(va.study_list),y=vy,probs=p); torch.save(dict(model={k:v.detach().cpu() for k,v in net.state_dict().items()},config=config,train_images=len(tr)),dest/'final.pth'); out=dict(config=config,job=os.getenv('SLURM_JOB_ID'),**score(vy,p),steps=steps,order_sha256=order.hexdigest(),block0_gradient=grad0,block0_change=change0,block8_change=change8,minutes=(time.time()-start)/60,checkpoint_sha256=sha(dest/'final.pth')); (dest/'summary.json').write_text(json.dumps(out,indent=2)); print('CONTINUE_DONE',mode,stage,f,json.dumps(out),flush=True); del net,opt,dl; gc.collect(); torch.cuda.empty_cache()
if __name__=='__main__':
    torch.set_num_threads(4); assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available()
    for stage,f in [('oof',0),('oof',1),('oof',2),('full',0)]:
        for mode in ['last4','all']: run(mode,stage,f)
