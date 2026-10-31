"""Slurm-only batch32 inherited-parameter anchor and finite-gradient smoke."""
import json,os,time
import torch
from gpt_n5_train import R,StartingPoint,H
from src.train import build_model

if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    H.guard();torch.set_num_threads(4);torch.manual_seed(42);start=time.time()
    model=build_model('convnext_small',10,True,size=320).cuda().train()
    cpu=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state().clone();a=StartingPoint(model)
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state())
    x=torch.randn(32,3,320,320,device='cuda');y=torch.zeros(32,10,device='cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001)
    with torch.amp.autocast('cuda',dtype=torch.float16):
        z=model(x);b=torch.nn.functional.binary_cross_entropy_with_logits(z,y);loss=b+a.penalty(.01)
    loss.backward();assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step();optimizer.zero_grad(set_to_none=True)
    penalty=a.penalty(.01);assert torch.isfinite(penalty) and penalty>0;penalty.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for _,p in a.params)
    assert all(p.grad is None for p in model.classifier[-1].parameters());torch.cuda.synchronize()
    report=dict(job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),batch_size=32,size=320,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),rng_unchanged=True,
                finite_gradient=True,head_excluded=True,post_step_penalty=float(penalty.detach()),seconds=time.time()-start)
    (R/'results/gpt_20261031_n/anchor/SMOKE.json').write_text(json.dumps(report,indent=2))
    print('N5_SMOKE',report,flush=True)
