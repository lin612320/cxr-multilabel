"""Actual batch32 adaptive gradient clipping, unchanged inference, AMP skips and normal timing."""
import json,time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from gpt_p4_train import R,H,prepare
from gpt_p4_agc import AdaptiveClipper
from gpt_o_train import StepAudit
from gpt_n_cached_audit import save
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model

OUT=R/'results/gpt_20261101_p/adaptive_clipping'


def main():
    H.guard();torch.set_num_threads(4)
    cfg=json.load(open(R/'tests/gpt_p4_configs/k04_f0.json'))
    cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320')
    labels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/train.csv')
    ds=CXRDataset(cache,'train',labels,None,False,cfg['norm_mean'],cfg['norm_std'])
    batch=next(iter(DataLoader(ds,batch_size=32,num_workers=0,shuffle=False)))
    x=batch['image'].cuda().repeat(1,3,1,1);y=batch['label'].cuda()
    net=build_model('convnext_small',10,False,size=320).cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):original=net(x)
    opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.0001)
    gc,audit=prepare(net,opt,cfg,OUT)
    with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):candidate=net(x)
    torch.testing.assert_close(original,candidate,rtol=0,atol=0)
    state=H.state_digest(net);net.train();scale=torch.amp.GradScaler('cuda',init_scale=128)
    def step(diagnostic=False):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',dtype=torch.float16):
            z=net(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y)
        scale.scale(loss).backward();scale.unscale_(opt);gc.apply()
        if diagnostic:
            assert all(p.grad is not None for p in net.parameters())
            assert torch.stack([torch.isfinite(p.grad).all() for p in net.parameters()]).all().item()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        scale.step(opt);scale.update()
    for _ in range(3):step(True)
    for _ in range(5):step()
    blocks=[]
    for _ in range(2):
        torch.cuda.synchronize();tick=time.perf_counter()
        for _ in range(10):step()
        torch.cuda.synchronize();blocks.append((time.perf_counter()-tick)/10)
    assert gc.first_finite is not None and H.state_digest(net)!=state
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda',dtype=torch.float16):
        loss=torch.nn.functional.binary_cross_entropy_with_logits(net(x),y)
    scale.scale(loss).backward();gc.weights[0][1].grad.fill_(float('inf'))
    calls=audit.calls;scale.unscale_(opt);gc.apply()
    torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
    scale.step(opt);scale.update();assert audit.calls==calls
    save(OUT/'batch32_smoke.json',dict(status='PASS',batch=32,size=320,inference_maxdiff=0.,
        setup_state_rng_unchanged=True,finite_gradients=True,real_amp_inf_skipped=True,
        model_updated=True,seconds_per_step=max(blocks),timing_blocks=blocks,
        warmup_steps=5,measured_steps=20,peak_bytes=torch.cuda.max_memory_allocated(),gc=gc.report(),
        note='Random-init smoke/unweighted BCE/scale128; formal runs retain original ImageNet/auto posweight/AMP defaults. Normal timing excludes diagnostic synchronization.'))
    print('P4_BATCH32_SMOKE_PASS',blocks,flush=True)


if __name__=='__main__':main()
