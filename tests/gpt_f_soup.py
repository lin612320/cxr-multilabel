"""Predeclared parameter averages. No valid-weight search or test input."""
import gc,json,os
import numpy as np
import torch
from torch.utils.data import DataLoader
from gpt_f_common import *
@torch.no_grad()
def infer(net,ds,cfg):
    net.eval();acc=np.zeros((len(ds.study_list),10));count=np.zeros(len(acc),int)
    for b in DataLoader(ds,batch_size=32,num_workers=2,pin_memory=True):
        guard();x=((b['image'].cuda()-cfg['norm_mean'])/cfg['norm_std']).repeat(1,3,1,1)
        with torch.autocast('cuda',dtype=torch.float16):p=net(x).sigmoid().float().cpu().numpy()
        ix=b['study_idx'].numpy();np.add.at(acc,ix,p);np.add.at(count,ix,1)
    assert count.sum()==len(ds) and (count>0).all();return (acc/count[:,None]).astype(np.float32)
def average(paths,model_name):
    state=None;provenance=[]
    for path in paths:
        ck=torch.load(path,map_location='cpu',weights_only=False);s=ck['model'];provenance.append(dict(path=str(path.relative_to(R)),sha256=sha(path),epoch=ck.get('epoch')))
        if state is None:state={k:v.clone().float() if v.is_floating_point() else v.clone() for k,v in s.items()}
        else:
            assert set(s)==set(state)
            for k,v in s.items():
                if v.is_floating_point():state[k].add_(v.float())
                else:state[k]=v.clone()
        del ck,s
    for k,v in state.items():
        if v.is_floating_point():v.div_(len(paths))
    net=build_model(model_name,10,False,320);net.load_state_dict(state,strict=True);return net.cuda(),provenance
@torch.no_grad()
def recalibrate(net,tr,cfg):
    # BatchNorm calibration uses training images only; dropout remains disabled.
    net.eval();bn=[m for m in net.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
    old=[m.momentum for m in bn]
    for m in bn:m.reset_running_stats();m.momentum=None;m.train()
    ix=np.random.default_rng(20261030).choice(len(tr),min(4096,len(tr)),replace=False)
    for b in DataLoader(torch.utils.data.Subset(tr,ix.tolist()),batch_size=32,num_workers=2):
        guard();x=((b['image'].cuda()-cfg['norm_mean'])/cfg['norm_std']).repeat(1,3,1,1)
        with torch.autocast('cuda',dtype=torch.float16):net(x)
    for m,v in zip(bn,old):m.momentum=v
    net.eval();return dict(training_images=len(ix),index_sha256=hashlib.sha256(ix.tobytes()).hexdigest())
def run(stage,f):
    tr,va,cfg,src,groups=setup(stage,f);dest=O/'soup'/stage/f'fold{f}';dest.mkdir(parents=True,exist_ok=True)
    recipes=[('eff_tail','efficientnet_v2_s',[src.parent/f'epoch_{e:02d}.pth' for e in [4,5,6]],RID)]
    if stage=='full':
        wdir=R/'results/batch_20261108_a';w1=next(wdir.glob('w01_*/best.pth'));w2=next(wdir.glob('w02_*/best.pth'))
        for p in [w1,w2]:assert json.load(open(p.parent/'metrics.json'))['train_images']==30344
        recipes.extend([('base_seeds','convnext_base',[w1,w2],w2.parent.name),('base_tail','convnext_base',[w2.parent/f'epoch_{e:02d}.pth' for e in [8,9,10]],w2.parent.name)])
    report={}
    for name,arch,paths,rid in recipes:
        guard();net,provenance=average(paths,arch);p=infer(net,va,cfg); variants=[(name,p,None)]
        if arch=='efficientnet_v2_s':
            cal=recalibrate(net,tr,cfg);pcal=infer(net,va,cfg);variants.append((name+'_bn',pcal,cal))
        for label,p,cal in variants:
            row=dict(**score(study_labels_from(va),p),sources=provenance,bn_calibration=cal,train_images=len(tr),job=os.environ['SLURM_JOB_ID'])
            np.savez_compressed(dest/(label+'.npz'),study_ids=va.study_list,y=study_labels_from(va),probs=p)
            if stage=='full':
                z,tab,y,base=base_valid();assert np.array_equal(z['study_ids'],va.study_list);new=base.copy()
                for j in range(10):
                    if rid in tab[f'c{j+1}']:new[:,j]+=(p[:,j].astype(float)-z[rid+'__probs'][:,j])/len(tab[f'c{j+1}'])
                row['direct_seven_member_swap']=score(y,new);row['delta_vs_77_table']=score(y,new)['macro']-score(y,base)['macro']
            report[label]=row;print('SOUP',stage,f,label,json.dumps(row),flush=True)
        # Save the recalibrated Eff variant; ConvNeXt has no BatchNorm.
        torch.save(dict(model={k:v.cpu() for k,v in net.state_dict().items()},model_name=arch,train_images=len(tr),sources=provenance,config=cfg),dest/(name+('_bn' if arch=='efficientnet_v2_s' else '')+'.pth'))
        del net;gc.collect();torch.cuda.empty_cache()
    save(dest/'summary.json',report)
if __name__=='__main__':
    for stage,f in [('full',0),('oof',0),('oof',1),('oof',2)]:run(stage,f)
