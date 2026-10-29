"""Matched c8 specialization experiment. No test access; fixed epoch 3 primary.
Both arms: same i05 initialization, tail blocks, full train, seed and learning rate.
Only experimental variable is class loss: all ten versus c8 alone.
"""
import os,sys,json,csv,hashlib,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dataset import CXRCache,CXRDataset,compute_stats,load_label_map
from src.train import build_model,set_seed
assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available(),'GPU sbatch required'
torch.set_num_threads(4)
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/gpt_20261029_a/expert'; OUT.mkdir(exist_ok=True,parents=True)
DATA=Path.home()/'projects/cxr-data/extracted/cxr_first'
CKPT=ROOT/'results/batch_20261105_a/i05_efficientnetv2s_full_e6_grouped_hflip_s7/best.pth'
s=torch.load(CKPT,map_location='cpu',weights_only=False); name=s.get('model_name') or s['config']['model']
print('INIT_CONFIG',s['config'],flush=True)
cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); mean,std=compute_stats(cache,'train')
tr=CXRDataset(cache,'train',load_label_map(DATA/'train.csv'),None,train=True,mean=mean,std=std,aug={'hflip':.5})
va=CXRDataset(cache,'valid',load_label_map(DATA/'valid.csv'),None,train=False,mean=mean,std=std)
assert len(tr)==30344 and len(tr.study_list)==18513 and len(va)==1422 and len(va.study_list)==859
lm=load_label_map(DATA/'valid.csv'); Y=np.stack([lm[k] for k in va.study_list])
train_lm=load_label_map(DATA/'train.csv'); TY=np.stack([train_lm[k] for k in tr.study_list])
pw=torch.tensor(np.clip((len(TY)-TY.sum(0))/np.maximum(TY.sum(0),1),1,10),device='cuda')
g=[set(r['Subject_id'] for r in csv.DictReader(open(DATA/(split+'.csv')))) for split in ('train','valid')]; assert not g[0]&g[1]
val_loader=DataLoader(va,batch_size=32,shuffle=False,num_workers=3,pin_memory=True)
z=np.load(ROOT/'results/batch_20261125_a/_probs_all/valid_all20.npz'); assert np.array_equal(z['study_ids'].astype(str),va.study_list)
table=json.load(open(ROOT/'ops/perclass_w02.json'))['per_class_members']; member='i05_efficientnetv2s_full_e6_grouped_hflip_s7'
assert [c for c,ms in table.items() if member in ms]==['c2','c8']
other=np.sum([z[m+'__probs'][:,7].astype(float) for m in table['c8'] if m!=member],axis=0)
other2=np.sum([z[m+'__probs'][:,1].astype(float) for m in table['c2'] if m!=member],axis=0)
base2=roc_auc_score(Y[:,1],(other2+z[member+'__probs'][:,1])/len(table['c2']))
base8=roc_auc_score(Y[:,7],(other+z[member+'__probs'][:,7])/len(table['c8']))
@torch.no_grad()
def evaluate(model):
    model.eval(); acc=np.zeros((859,10),np.float64); count=np.zeros(859)
    for b in val_loader:
        x=b['image'].cuda(non_blocking=True).repeat(1,3,1,1)
        with torch.amp.autocast('cuda',dtype=torch.float16): p=model(x).sigmoid().float().cpu().numpy()
        ix=b['study_idx'].numpy(); np.add.at(acc,ix,p); np.add.at(count,ix,1)
    assert (count>0).all(); p=acc/count[:,None]
    a2=float(roc_auc_score(Y[:,1],(other2+p[:,1])/len(table['c2']))); a8=float(roc_auc_score(Y[:,7],(other+p[:,7])/len(table['c8'])))
    return p,dict(single_c8=float(roc_auc_score(Y[:,7],p[:,7])),ensemble_c8=a8,ensemble_c2=a2,delta_macro_replace_i05=(a2-base2+a8-base8)/10)
common=dict(seed=20261029,epochs=3,lr=2e-5,weight_decay=1e-4,freeze_first_blocks=4,batch_size=32,train_images=30344,study_equal=True,batchnorm_frozen=True)
configs={mode:dict(common,focus_c8=(mode=='specialist')) for mode in ('control','specialist')}
assert [k for k in configs['control'] if configs['control'][k]!=configs['specialist'][k]]==['focus_c8']
(OUT/'design.json').write_text(json.dumps(dict(configs=configs,source_sha256=hashlib.sha256(CKPT.read_bytes()).hexdigest(),primary='fixed epoch3',job=os.environ['SLURM_JOB_ID']),indent=2))
results={}
for mode,cfg in configs.items():
    set_seed(common['seed']); model=build_model(name,10,pretrained=False,size=320).cuda(); model.load_state_dict(s['model'])
    for block in model.features[:4]:
        for p in block.parameters(): p.requires_grad_(False)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=common['lr'],weight_decay=common['weight_decay'])
    scaler=torch.amp.GradScaler('cuda'); loader=DataLoader(tr,batch_size=32,shuffle=True,num_workers=3,pin_memory=True)
    initial,base=evaluate(model); assert np.max(abs(initial-z[member+'__probs']))<2e-4
    records=[dict(epoch=0,**base)]; print('BASELINE',mode,base,flush=True)
    for epoch in range(1,4):
        start=time.time(); model.train()
        for block in model.features[:4]: block.eval()
        for mod in model.modules():
            if isinstance(mod,nn.modules.batchnorm._BatchNorm): mod.eval()
        seen=0; total=0.
        for b in loader:
            x=b['image'].cuda(non_blocking=True).repeat(1,3,1,1); y=b['label'].cuda(non_blocking=True); w=b['study_w'].cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda',dtype=torch.float16):
                logits=model(x); losses=F.binary_cross_entropy_with_logits(logits,y,pos_weight=pw,reduction='none')
                per=losses[:,7] if cfg['focus_c8'] else losses.mean(1)
                loss=(per*w).mean()
            assert torch.isfinite(loss); scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(),5.); scaler.step(optimizer); scaler.update()
            seen+=len(y); total+=float(loss.detach())*len(y)
        assert seen==30344
        p,ev=evaluate(model); row=dict(epoch=epoch,train_images=seen,train_loss=total/seen,seconds=time.time()-start,**ev); records.append(row)
        path=OUT/(mode+'_epoch%d.pth'%epoch); torch.save(dict(model=model.state_dict(),model_name=name,size=320,epoch=epoch,config=cfg,run_id='gpt_c8_'+mode,init_from=str(CKPT)),path)
        row['checkpoint_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        np.savez_compressed(OUT/(mode+'_epoch%d_valid.npz'%epoch),study_ids=np.asarray(va.study_list),probs=p)
        print('EPOCH',mode,row,flush=True); (OUT/(mode+'_summary.json')).write_text(json.dumps(records,indent=2))
    results[mode]=records; del model,optimizer; torch.cuda.empty_cache()
(OUT/'expert_summary.json').write_text(json.dumps(results,indent=2)); print('EXPERT_DONE',results,flush=True)
