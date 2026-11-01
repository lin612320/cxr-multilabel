"""Real batch32/320 identity, feature/label alignment, AMP-gradient and warmed timing smoke."""
import json,time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from gpt_p_train import R,H
from gpt_p_mix import FeatureMixer
from gpt_o_train import StepAudit
from gpt_n_cached_audit import save
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model

OUT=R/'results/gpt_20261101_p/manifold'


def main():
    H.guard();torch.set_num_threads(4)
    cfg=json.load(open(R/'tests/gpt_p_configs/identity_f0.json'))
    cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320')
    labels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/train.csv')
    ds=CXRDataset(cache,'train',labels,None,False,cfg['norm_mean'],cfg['norm_std'])
    batch=next(iter(DataLoader(ds,batch_size=32,num_workers=0,shuffle=False)))
    x=batch['image'].cuda().repeat(1,3,1,1);y=batch['label'].cuda()
    net=build_model('convnext_small',10,False,size=320).cuda().train()
    torch.cuda.reset_peak_memory_stats();cpu=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state().clone()
    with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):native=net(x)
    torch.set_rng_state(cpu);torch.cuda.set_rng_state(cuda);state=H.state_digest(net)
    mix=FeatureMixer(net,False);mix.begin(y)
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state())
    with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):control=net(x)
    torch.testing.assert_close(native,control,rtol=0,atol=0);assert mix.targets() is y
    assert H.state_digest(net)==state
    net.eval()
    with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):a=net(x)
    mix.enabled=True
    with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):b=net(x)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    net.train();opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.0001)
    audit=StepAudit(opt);scale=torch.amp.GradScaler('cuda',init_scale=128)
    def step(diagnostic=False):
        opt.zero_grad(set_to_none=True);mix.begin(y)
        with torch.amp.autocast('cuda',dtype=torch.float16):
            z=net(x);target=mix.targets();loss=torch.nn.functional.binary_cross_entropy_with_logits(z,target)
        scale.scale(loss).backward();scale.unscale_(opt)
        if diagnostic:
            assert all(p.grad is not None for p in net.parameters())
            assert torch.stack([torch.isfinite(p.grad).all() for p in net.parameters()]).all().item()
            assert torch.isfinite(loss).item()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        scale.step(opt);scale.update()
    for _ in range(3):step(True)
    timings={}
    for arm,enabled in [('identity',False),('manifold',True)]:
        mix.enabled=enabled
        for _ in range(5):step()
        blocks=[]
        for _ in range(2):
            torch.cuda.synchronize();start=time.perf_counter()
            for _ in range(10):step()
            torch.cuda.synchronize();blocks.append((time.perf_counter()-start)/10)
        timings[arm]=dict(block_seconds=blocks,seconds_per_step=max(blocks))
    assert mix.mixed>0 and H.state_digest(net)!=state
    # Actual overflow must skip optimizer; this is separate from normal timing.
    opt.zero_grad(set_to_none=True);mix.begin(y)
    with torch.amp.autocast('cuda',dtype=torch.float16):
        z=net(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(z,mix.targets())
    scale.scale(loss).backward();next(net.parameters()).grad.fill_(float('inf'))
    calls=audit.calls;scale.step(opt);scale.update();assert audit.calls==calls
    save(OUT/'batch32_smoke.json',dict(status='PASS',batch=32,size=320,
         control_training_maxdiff=0.,inference_maxdiff=0.,setup_state_rng_unchanged=True,
         finite_gradients=True,real_amp_inf_skipped=True,model_updated=True,
         seconds_per_step={k:v['seconds_per_step'] for k,v in timings.items()},
         timings=timings,timing_warmup_steps=5,measured_steps_per_arm=20,
         peak_bytes=torch.cuda.max_memory_allocated(),mix=mix.report(),
         note='Random-init smoke, unweighted BCE/AMP scale128. Actual runs retain original ImageNet/auto posweight/AMP defaults. Timing excludes diagnostic synchronization.'))
    print('P_BATCH32_SMOKE_PASS',json.dumps(timings),flush=True)


if __name__=='__main__':main()
