"""Round G pilot: BCE vs fixed training-patient inverse-sqrt study weighting.
One fold / one epoch is feasibility evidence only; no candidate promotion.
Derived from the matched Round D runner; retained AUCM code is unused.
Original runner documentation:
All parameters trainable; same warm start, order, augmentation, steps and LR.
AUC uses normalized population-v1 min-max objective with training-only priors,
AdamW for network and projected GDA for auxiliary variables, NOT PESG reproduction.
"""
import os,sys,json,time,random,hashlib,argparse,gc,math
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model,GroupedStudyBatchSampler,_head_module,study_labels_from
O=R/'results/gpt_20261030_g/patient_pilot'; DEADLINE=datetime.fromisoformat('2026-10-30T17:54:00+08:00').timestamp()
RID='i05_efficientnetv2s_full_e6_grouped_hflip_s7'
def guard():
    if time.time()>=DEADLINE: raise RuntimeError('COMPUTE_DEADLINE_REACHED')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
class MacroAUCM(torch.nn.Module):
    def __init__(self,prior,margin=1.):
        super().__init__(); self.register_buffer('prior',prior.clone().float()); self.a=torch.nn.Parameter(torch.full_like(prior,.7)); self.b=torch.nn.Parameter(torch.full_like(prior,.3)); self.alpha=torch.nn.Parameter(torch.full_like(prior,.6)); self.margin=margin
    def forward(self,p,y):
        r=self.prior; pos=(p*y).mean(0)/r; neg=(p*(1-y)).mean(0)/(1-r)
        return (((p-self.a).square()*y).mean(0)/r+((p-self.b).square()*(1-y)).mean(0)/(1-r)+2*self.alpha*(self.margin+neg-pos)-self.alpha.square()).mean()
    @torch.no_grad()
    def auxiliary_step(self):
        for par,sign in [(self.a,-1),(self.b,-1),(self.alpha,1)]:
            assert par.grad is not None and torch.isfinite(par.grad).all(); par.add_(par.grad,alpha=sign*.05*len(self.prior)); par.clamp_(0,10 if par is self.alpha else 1); par.grad=None
def selftest():
    m=MacroAUCM(torch.tensor([.5])); m.alpha.data.fill_(.5); m.b.data.fill_(.2); p=torch.tensor([[.8],[.6],[.1],[.3]],requires_grad=True); y=torch.tensor([[1.],[1.],[0.],[0.]])
    v=m(p,y); assert abs(float(v.detach())-.27)<1e-6; v.backward(); assert torch.isfinite(p.grad).all(); m.auxiliary_step(); z=m(torch.full((4,1),.3),torch.zeros(4,1)); assert torch.isfinite(z); print('AUC_OBJECTIVE_SELFTEST_PASS',flush=True)
@torch.no_grad()
def predict(model,ds):
    model.eval(); sums=np.zeros((len(ds.study_list),10)); counts=np.zeros(len(ds.study_list),np.int64)
    for b in DataLoader(ds,batch_size=32,shuffle=False,num_workers=2,pin_memory=True):
        guard(); x=b['image'].cuda(non_blocking=True).repeat(1,3,1,1)
        with torch.autocast('cuda',dtype=torch.float16): p=model(x).sigmoid().float().cpu().numpy()
        si=b['study_idx'].numpy(); np.add.at(sums,si,p.astype(float)); np.add.at(counts,si,1)
    assert (counts>0).all() and counts.sum()==len(ds); return (sums/counts[:,None]).astype(np.float32)
def score(y,p): return dict(macro=float(roc_auc_score(y,p)),per_class=roc_auc_score(y,p,average=None).tolist())
def run_case(stage,f,arms,epochs):
    guard(); data=Path.home()/'projects/cxr-data/extracted'; cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); labels=load_label_map(data/'cxr_first/train.csv')
    if stage=='oof':
        split=json.load(open(R/'tests/gpt_oof3_20261029.json'))['folds'][f]; cfg=json.load(open(R/('tests/gpt_oof_fold'+str(f)+'_20261029.json'))); train_ids=split['train_studies']; valid_ids=split['val_studies']; valid_split='train'; val_labels=labels; source=R/('results/gpt_20261029_c/oof/fold'+str(f)+'/epoch_06.pth')
        meta=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz'); lookup=dict(zip(meta['study_ids'],meta['groups'])); assert not {lookup[s] for s in train_ids}&{lookup[s] for s in valid_ids}
    else:
        train_ids=None; valid_ids=None; valid_split='valid'; val_labels=load_label_map(data/'cxr_first/valid.csv'); cfg=dict(norm_mean=.492905,norm_std=.293502); source=R/'results/batch_20261105_a'/RID/'best.pth'
        assert sha(source)=='75e522aac3a8a7652201744a4f4d78d78441897b1830510302368ffbefdb7720'
    common=dict(stage=stage,fold=f,epochs=epochs,seed=20261030,model='efficientnet_v2_s',batch_images=64,lr=1e-5,head_lr_mult=10.,weight_decay=1e-4,hflip=.5,margin=1.,auxiliary_lr=.05,source=str(source.relative_to(R)),source_sha256=sha(source),norm_mean=cfg['norm_mean'],norm_std=cfg['norm_std'],aggregation='study mean probabilities; one loss contribution per study',precision='AMP FP16 forward; FP32 loss')
    tr=CXRDataset(cache,'train',labels,train_ids,True,cfg['norm_mean'],cfg['norm_std'],aug={'hflip':.5}); va=CXRDataset(cache,valid_split,val_labels,valid_ids,False,cfg['norm_mean'],cfg['norm_std']); yy=study_labels_from(tr); vy=study_labels_from(va); assert len(tr)==(30344 if stage=='full' else [20022,20392,20274][f]); assert len(tr.study_list)==(18513 if stage=='full' else [12219,12434,12373][f]); prior=torch.tensor(yy.mean(0),device='cuda'); assert ((prior>0)&(prior<1)).all(); pw=((1-prior)/prior).clamp(max=10)
    assert stage=='oof', 'Pilot only: no official-valid fitting or full export'
    # Training-fold patient counts only; fixed inverse-square-root weighting.
    patient_ids=np.asarray([lookup[s] for s in tr.study_list]); _,pi,pn=np.unique(patient_ids,return_inverse=True,return_counts=True)
    sw=1/np.sqrt(pn[pi].astype(float)); sw=sw/sw.mean(); study_weight=torch.tensor(sw,dtype=torch.float32,device='cuda')
    assert np.isfinite(sw).all() and abs(sw.mean()-1)<1e-12
    common.update(patient_weight_rule='inverse_sqrt_training_patient_study_count; global study mean normalized',patient_counts_training_only=True)
    reports=[]
    for arm in arms:
        dest=O/'fullnetwork'/stage/('fold'+str(f))/arm; dest.mkdir(parents=True,exist_ok=True); config={**common,'loss':arm}; (dest/'config.json').write_text(json.dumps(config,indent=2))
        if (dest/'summary.json').exists():
            reports.append(json.load(open(dest/'summary.json'))); print('RESUME_COMPLETE',str(dest),flush=True); continue
        guard(); seed(common['seed']); model=build_model(common['model'],10,False,320).cuda(); ck=torch.load(source,map_location='cpu',weights_only=False); model.load_state_dict(ck['model']); del ck; assert all(p.requires_grad for p in model.parameters()); first=next(model.parameters()); before=first.detach().clone(); head,_=_head_module(model,common['model']); hid={id(p) for p in head.parameters()}; opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if id(p) not in hid],'lr':1e-5},{'params':head.parameters(),'lr':1e-4}],weight_decay=1e-4); lossfn=MacroAUCM(prior).cuda(); scaler=torch.amp.GradScaler('cuda'); sampler=GroupedStudyBatchSampler(tr.study_idx,64,True,common['seed']); loader=DataLoader(tr,batch_sampler=sampler,num_workers=2,pin_memory=True); start=time.time(); steps=0; histories=[]; order=hashlib.sha256(); first_grad=None
        base=predict(model,va)
        if arm!=arms[0]:
            paired=np.load(dest.parent/"baseline.npz"); assert np.array_equal(paired["study_ids"],np.asarray(va.study_list)); assert np.array_equal(base,paired["probs"]), "Fresh paired starting predictions differ"
        if arm==arms[0]:
            if stage=='oof':
                ref=np.load(source.parent/'heldout_predictions.npz'); assert np.array_equal(ref['study_ids'],np.asarray(va.study_list)); err=float(abs(base-ref['probs']).max()); assert np.isfinite(base).all(); print('HISTORICAL_CACHE_DIFFERENCE',err,flush=True)
            else:
                ref=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); assert np.array_equal(ref['study_ids'],np.asarray(va.study_list)); err=float(abs(base-ref[RID+'__probs']).max()); assert err==0,err
            (dest.parent/'baseline.json').write_text(json.dumps(dict(**score(vy,base),identity_max_abs=err),indent=2)); np.savez_compressed(dest.parent/'baseline.npz',study_ids=np.asarray(va.study_list),probs=base,y=vy)
        seed(common['seed'])
        for ep in range(epochs):
            guard(); sampler.set_epoch(ep); model.train(); seen=[]; losses=[]; et=time.time()
            factor=.5*(1+math.cos(math.pi*ep/epochs)); opt.param_groups[0]['lr']=1e-5*factor; opt.param_groups[1]['lr']=1e-4*factor
            for b in loader:
                guard(); idx=b['idx'].numpy(); seen.extend(idx.tolist()); order.update(idx.tobytes()); x=b['image'].cuda(non_blocking=True).repeat(1,3,1,1); y=b['label'].cuda(non_blocking=True); si=b['study_idx'].cuda(); opt.zero_grad(set_to_none=True); lossfn.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16): logits=model(x)
                probs=logits.float().sigmoid(); uniq,inv=torch.unique(si,return_inverse=True); count=torch.bincount(inv,minlength=len(uniq)).float(); p=torch.zeros((len(uniq),10),device='cuda').index_add(0,inv,probs)/count[:,None]; ys=torch.zeros_like(p).index_add(0,inv,y)/count[:,None]; assert ((ys==0)|(ys==1)).all()
                if arm in ('bce','patient'):
                    p=p.clamp(1e-6,1-1e-6); per_study=-(pw*ys*p.log()+(1-ys)*torch.log1p(-p)).mean(1)
                    loss=(per_study*(study_weight[uniq] if arm=='patient' else 1)).mean()
                else: loss=lossfn(p,ys)
                assert torch.isfinite(loss),float(loss); scaler.scale(loss).backward(); scale=scaler.get_scale(); scaler.unscale_(opt)
                if first_grad is None: first_grad=float(first.grad.norm()); assert first_grad>0
                grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.); assert torch.isfinite(grad_norm); scaler.step(opt); scaler.update()
                if arm=='auc':
                    for par in [lossfn.a,lossfn.b,lossfn.alpha]: par.grad.div_(scale)
                    lossfn.auxiliary_step()
                steps+=1; losses.append(float(loss.detach()))
            assert len(seen)==len(tr) and set(seen)==set(tr.indices); row=dict(epoch=ep+1,steps=steps,images=len(seen),loss=float(np.mean(losses)),seconds=time.time()-et); histories.append(row); print('FULLNETWORK_EPOCH',stage,f,arm,row,flush=True); (dest/'history.json').write_text(json.dumps(histories,indent=2))
        pred=predict(model,va); delta=float((first.detach()-before).norm()); assert delta>0; report=dict(config=config,job=os.getenv('SLURM_JOB_ID'),train_images=len(tr),train_studies=len(tr.study_list),heldout_studies=len(va.study_list),steps=steps,order_sha256=order.hexdigest(),all_trainable_parameters=sum(p.numel() for p in model.parameters()),first_conv_gradient_norm=first_grad,first_conv_change_norm=delta,minutes=(time.time()-start)/60,**score(vy,pred)); np.savez_compressed(dest/'predictions.npz',study_ids=np.asarray(va.study_list),probs=pred,y=vy); torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},epoch=epochs,config=config,source_sha256=common['source_sha256'],train_images=len(tr)),dest/'final.pth'); report['checkpoint_sha256']=sha(dest/'final.pth'); (dest/'summary.json').write_text(json.dumps(report,indent=2)); reports.append(report); print('FULLNETWORK_DONE',stage,f,arm,report,flush=True); del model,opt,loader,lossfn; gc.collect(); torch.cuda.empty_cache()
    if len(reports)==2:
        a,b=reports; assert a['steps']==b['steps'] and a['order_sha256']==b['order_sha256']; assert {k for k in a['config'] if a['config'][k]!=b['config'][k]}=={'loss'}; print('MATCHED_PAIR_PASS',stage,f,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--stage',choices=['oof','full'],default='oof'); ap.add_argument('--folds',default='0'); ap.add_argument('--arms',default='bce,patient'); ap.add_argument('--epochs',type=int,default=1); ap.add_argument('--self-test',action='store_true'); args=ap.parse_args(); torch.set_num_threads(4); selftest()
    if not args.self_test:
        assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available(); O.mkdir(exist_ok=True,parents=True)
        for f in ([0] if args.stage=='full' else [int(x) for x in args.folds.split(',')]): run_case(args.stage,f,args.arms.split(','),args.epochs)
