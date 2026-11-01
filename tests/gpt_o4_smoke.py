"""Actual cache batch32, split-gradient equivalence and CUDA memory/time audit."""
import gc,json,time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from gpt_o4_pcgrad import task_losses,parameter_groups,backward
from gpt_o4_train import R,H
from gpt_n_cached_audit import save
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model

OUT=R/'results/gpt_20261101_o/pcgrad'


def main():
    H.guard();torch.set_num_threads(4)
    cfg=json.load(open(R/'tests/gpt_o4_configs/split_bce_f0.json'))
    cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320')
    labels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/train.csv')
    ds=CXRDataset(cache,'train',labels,None,False,cfg['norm_mean'],cfg['norm_std'])
    batch=next(iter(DataLoader(ds,batch_size=32,num_workers=0,shuffle=False)))
    x=batch['image'].cuda().repeat(1,3,1,1);y=batch['label'].cuda()
    net=build_model('convnext_small',10,False,size=320).cuda().train()
    params,shared=parameter_groups(net);opt=torch.optim.AdamW(net.parameters(),lr=.0001)
    scale=torch.amp.GradScaler('cuda',init_scale=128)
    weight=torch.ones(10,device='cuda');torch.cuda.reset_peak_memory_stats()
    with torch.amp.autocast('cuda',dtype=torch.float16):
        z=net(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y,pos_weight=weight)
    original=torch.autograd.grad(scale.scale(loss),params,retain_graph=True)
    state=torch.cuda.get_rng_state().clone()
    backward(z,y,weight,scale,params,shared,False)
    assert torch.equal(state,torch.cuda.get_rng_state())
    delta=torch.cat([(g-p.grad).flatten() for g,p in zip(original,params)])
    ref=torch.cat([g.flatten() for g in original]);relative=float(delta.norm()/ref.norm())
    assert relative<.01,relative
    scale.unscale_(opt)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    scale.step(opt);scale.update();opt.zero_grad(set_to_none=True)
    del original,delta,ref,z,loss
    timing={}
    for project in (False,True):
        torch.cuda.synchronize();start=time.time()
        for _ in range(4):
            with torch.amp.autocast('cuda',dtype=torch.float16):z=net(x)
            backward(z,y,weight,scale,params,shared,project)
            scale.unscale_(opt);torch.nn.utils.clip_grad_norm_(params,5.)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
            scale.step(opt);scale.update();opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize();timing[str(project)]=(time.time()-start)/4
    calls=[];hook=opt.register_step_post_hook(lambda *args:calls.append(1))
    # A real GradScaler overflow must skip the optimizer, as in original AMP training.
    with torch.amp.autocast('cuda',dtype=torch.float16):z=net(x)
    backward(z,y,weight,scale,params,shared,True)
    params[0].grad.fill_(float('inf'));scale.step(opt);scale.update();assert not calls;hook.remove()
    save(OUT/'batch32_smoke.json',dict(status='PASS',batch=32,size=320,split_gradient_relative_error=relative,
        unchanged_cuda_rng=True,finite_gradients=True,amp_infinity_skips_optimizer=True,
        seconds_per_step=timing,peak_bytes=torch.cuda.max_memory_allocated(),smoke_init_scale=128,
        note='Smoke uses ones posweight and no ImageNet init; training preserves original auto posweight/pretraining.'))
    print('O4_BATCH32_SMOKE_PASS',relative,timing,flush=True)
    del net,opt,scale,params;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
