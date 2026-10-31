"""Slurm-only actual batch32 memory and CUDA-RNG check; no data or fitting."""
import os,json,time
from pathlib import Path
import torch
from torchvision.models import convnext_small
from gpt_l2_train import second_forward,paired_loss

if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(4);torch.manual_seed(42)
    start=time.time();model=convnext_small(weights=None,num_classes=10).cuda().train()
    x=torch.randn(32,3,320,320,device='cuda');y=torch.zeros(32,10,device='cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    with torch.amp.autocast('cuda',dtype=torch.float16):
        a=model(x);rng=torch.cuda.get_rng_state().clone()
        b=second_forward(model,x,910042)
        assert torch.equal(rng,torch.cuda.get_rng_state())
        loss=paired_loss(a,b,y,torch.nn.BCEWithLogitsLoss(),1.)
    assert torch.isfinite(loss)
    loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    opt.step();torch.cuda.synchronize()
    report=dict(job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),
        batch_size=32,size=320,passes=2,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        cuda_rng_restored=True,finite_loss_gradient=True,seconds=time.time()-start)
    p=Path(__file__).resolve().parents[1]/'results/gpt_20261031_l/l2/SMOKE.json'
    p.write_text(json.dumps(report,indent=2));print('L2_SMOKE',report,flush=True)
