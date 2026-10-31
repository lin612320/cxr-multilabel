"""Actual architecture smoke plus real AMP overflow skip check, Slurm only."""
import json,os,time
import torch
from gpt_n6_train import R,Lookahead,H
from src.train import build_model

if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    H.guard();torch.set_num_threads(4);torch.manual_seed(42);start=time.time()
    model=build_model('convnext_small',10,True,size=320).cuda().train()
    opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001);la=Lookahead(model,opt)
    x=torch.randn(32,3,320,320,device='cuda');y=torch.zeros(32,10,device='cuda')
    scaler=torch.amp.GradScaler('cuda',init_scale=128.)
    with torch.amp.autocast('cuda',dtype=torch.float16):loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x),y)
    scaler.scale(loss).backward();scaler.unscale_(opt)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    scaler.step(opt);scaler.update();assert la.steps==1
    opt.zero_grad(set_to_none=True)
    # Tiny real CUDA scaler check; infinity must not call optimizer or Lookahead.
    p=torch.nn.Linear(1,1).cuda();q=torch.optim.AdamW(p.parameters());a=Lookahead(p,q);sc=torch.amp.GradScaler('cuda')
    sc.scale(p(torch.ones(1,1,device='cuda')).sum()*float('inf')).backward();sc.step(q);sc.update()
    assert a.steps==0 and a.syncs==0
    result=la.finalize();torch.cuda.synchronize()
    result.update(job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),batch_size=32,size=320,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),finite_gradient=True,overflow_skip_pass=True,seconds=time.time()-start)
    (R/'results/gpt_20261031_n/lookahead/SMOKE.json').write_text(json.dumps(result,indent=2))
    print('N6_SMOKE',result,flush=True)
