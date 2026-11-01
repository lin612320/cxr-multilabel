"""Actual batch32 identity forward/gradient checks and candidate normal-loop timing."""
import json,time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from gpt_p3_train import R,H,prepare
from gpt_p3_rsc import SelfChallenger
from gpt_o_train import StepAudit
from gpt_n_cached_audit import save
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model
OUT=R/'results/gpt_20261101_p/self_challenge'

def main():
    H.guard();torch.set_num_threads(4)
    cfg=json.load(open(R/'tests/gpt_p3_configs/k04_f0.json'))
    cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320');labels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/train.csv')
    ds=CXRDataset(cache,'train',labels,None,False,cfg['norm_mean'],cfg['norm_std'])
    b=next(iter(DataLoader(ds,batch_size=32,num_workers=0,shuffle=False)))
    x=b['image'].cuda().repeat(1,3,1,1);y=b['label'].cuda();pw=torch.linspace(1.,3.,10,device='cuda')
    net=build_model('convnext_small',10,False,size=320).cuda().train();torch.cuda.reset_peak_memory_stats()
    opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.0001)
    rng=torch.cuda.get_rng_state().clone();cpu=torch.get_rng_state().clone()
    with torch.amp.autocast('cuda',dtype=torch.float16):
        original=net(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(original,y,pos_weight=pw)
    loss.backward();grads=[p.grad.detach().clone() for p in net.parameters()];opt.zero_grad(set_to_none=True)
    expected_rng=torch.cuda.get_rng_state().clone();expected_cpu=torch.get_rng_state().clone()
    rsc,audit=prepare(net,opt,cfg,OUT);rsc.enabled=False
    torch.cuda.set_rng_state(rng);torch.set_rng_state(cpu)
    backbone_calls=[0]
    handle=net.features.register_forward_hook(lambda *args:backbone_calls.__setitem__(0,backbone_calls[0]+1))
    rsc.begin(y,pw)
    with torch.amp.autocast('cuda',dtype=torch.float16):
        identity=net(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(identity,y,pos_weight=pw)
    assert all(p.grad is None for p in net.parameters())
    loss.backward();torch.testing.assert_close(original,identity,rtol=0,atol=0)
    assert torch.equal(expected_rng,torch.cuda.get_rng_state()) and torch.equal(expected_cpu,torch.get_rng_state())
    assert backbone_calls==[1];handle.remove()
    for p,g in zip(net.parameters(),grads):torch.testing.assert_close(p.grad,g,rtol=0,atol=0)
    del grads,original,identity,loss
    net.eval()
    with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):before=net(x)
    rsc.enabled=True
    with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16):after=net(x)
    torch.testing.assert_close(before,after,rtol=0,atol=0)
    net.train();scale=torch.amp.GradScaler('cuda',init_scale=128);state=H.state_digest(net)
    def step(diagnostic=False):
        opt.zero_grad(set_to_none=True);rsc.begin(y,pw)
        with torch.amp.autocast('cuda',dtype=torch.float16):
            z=net(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y,pos_weight=pw)
        scale.scale(loss).backward();scale.unscale_(opt)
        if diagnostic:
            assert all(p.grad is not None for p in net.parameters())
            assert torch.stack([torch.isfinite(p.grad).all() for p in net.parameters()]).all().item()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.);scale.step(opt);scale.update()
    for _ in range(3):step(True)
    for _ in range(5):step()
    blocks=[]
    for _ in range(2):
        torch.cuda.synchronize();t=time.perf_counter()
        for _ in range(10):step()
        torch.cuda.synchronize();blocks.append((time.perf_counter()-t)/10)
    assert H.state_digest(net)!=state and rsc.report()['candidate_muted_elements']>0
    opt.zero_grad(set_to_none=True);rsc.begin(y,pw)
    with torch.amp.autocast('cuda',dtype=torch.float16):loss=torch.nn.functional.binary_cross_entropy_with_logits(net(x),y,pos_weight=pw)
    scale.scale(loss).backward();next(net.parameters()).grad.fill_(float('inf'));calls=audit.calls
    scale.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),5.);scale.step(opt);scale.update();assert audit.calls==calls
    save(OUT/'batch32_smoke.json',dict(status='PASS',batch=32,size=320,disabled_forward_maxdiff=0.,disabled_gradient_maxdiff=0.,
        inference_maxdiff=0.,probe_did_not_accumulate_parameter_grad=True,setup_state_rng_unchanged=True,
        disabled_training_rng_exact=True,one_backbone_pass_verified=True,
        finite_gradients=True,real_amp_inf_skipped=True,model_updated=True,seconds_per_step=max(blocks),timing_blocks=blocks,
        peak_bytes=torch.cuda.max_memory_allocated(),rsc=rsc.report(),
        note='Random-init smoke with fixed synthetic posweights/scale128; formal ImageNet/auto-posweight/AMP defaults unchanged.'))
    print('P3_BATCH32_SMOKE_PASS',blocks,flush=True)

if __name__=='__main__':main()
