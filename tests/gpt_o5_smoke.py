"""Real batch32 smoke verifies eval identity, unchanged tensors/RNG on setup, and train gradients."""
import json
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from gpt_o5_train import R, H
from gpt_o5_depth import disable_depth, assert_depth_off
from gpt_n_cached_audit import save
from src.dataset import CXRCache, CXRDataset, load_label_map
from src.train import build_model

OUT = R/'results/gpt_20261101_o/depth_off'


def main():
    H.guard(); torch.set_num_threads(4)
    cfg = json.load(open(R/'tests/gpt_o5_configs/k04_f0.json'))
    cache = CXRCache(Path.home()/'projects/cxr-cache/v1_320')
    labels = load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/train.csv')
    ds = CXRDataset(cache, 'train', labels, None, False, cfg['norm_mean'], cfg['norm_std'])
    batch = next(iter(DataLoader(ds, batch_size=32, num_workers=0, shuffle=False)))
    x = batch['image'].cuda().repeat(1,3,1,1); y = batch['label'].cuda()
    net = build_model('convnext_small',10,False,size=320).cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16): original = net(x)
    state = H.state_digest(net); cpu = torch.get_rng_state().clone(); cuda = torch.cuda.get_rng_state().clone()
    protocol = disable_depth(net)
    assert H.state_digest(net) == state
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state())
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16): candidate = net(x)
    torch.testing.assert_close(original,candidate,rtol=0,atol=0)
    net.train(); assert_depth_off(net)
    cuda = torch.cuda.get_rng_state().clone()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16): z1=net(x); z2=net(x)
    torch.testing.assert_close(z1,z2,rtol=0,atol=0)
    assert torch.equal(cuda,torch.cuda.get_rng_state())
    opt=torch.optim.AdamW(net.parameters(),lr=.0001);scale=torch.amp.GradScaler('cuda',init_scale=128)
    torch.cuda.synchronize();start=time.time()
    for _ in range(3):
        with torch.amp.autocast('cuda',dtype=torch.float16):
            z=net(x);loss=torch.nn.functional.binary_cross_entropy_with_logits(z,y)
        scale.scale(loss).backward();scale.unscale_(opt)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        scale.step(opt);scale.update();opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize();debug_seconds=(time.time()-start)/3
    # The diagnostic above deliberately synchronizes every parameter's finite check.
    # Formal training does not do this; never extrapolate that debug wall time.
    def training_step():
        with torch.amp.autocast('cuda',dtype=torch.float16):
            logits=net(x);objective=torch.nn.functional.binary_cross_entropy_with_logits(logits,y)
        scale.scale(objective).backward();scale.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        scale.step(opt);scale.update();opt.zero_grad(set_to_none=True)
    for _ in range(5): training_step()
    block_seconds=[]
    for _ in range(2):
        torch.cuda.synchronize();tick=time.perf_counter()
        for _ in range(10): training_step()
        torch.cuda.synchronize();block_seconds.append((time.perf_counter()-tick)/10)
    seconds=max(block_seconds)
    assert H.state_digest(net)!=state
    save(OUT/'batch32_smoke.json',dict(status='PASS',batch=32,size=320,eval_max_abs_diff=0.,
         unchanged_state_and_setup_rng=True,train_fixed_input_repeat_exact=True,
         training_forward_cuda_rng_unchanged=True,finite_gradients=True,model_updated=True,
         seconds_per_step=seconds,diagnostic_seconds_per_step=debug_seconds,
         timing_warmup_steps=5,timing_measured_steps=20,timing_block_seconds_per_step=block_seconds,
         timing_excludes_per_parameter_debug_synchronization=True,peak_bytes=torch.cuda.max_memory_allocated(),depth_protocol=protocol,
         note='Smoke uses random initialization and unweighted BCE/AMP scale128; actual training retains original ImageNet/auto posweight/AMP defaults. Runtime estimate uses warmed normal forward/backward/clip/AMP/AdamW loop, conservative max of two ten-step blocks; finite-gradient checks remain separate diagnostics.'))
    print('O5_BATCH32_SMOKE_PASS',seconds,flush=True)


if __name__=='__main__':main()

