"""Slurm-only, pretrained batch32 Q smoke. Diagnostics never enter normal timing."""
import argparse
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from src.dataset import CXRCache, CXRDataset, load_label_map
from src.train import build_model, compute_pos_weight
from gpt_q_mechanisms import StepAudit, criterion_factory, optimizer_factory
from gpt_q_policy import guard


def tensor_digest(items):
    h = hashlib.sha256()
    for name, value in items:
        h.update(name.encode())
        if value is None:
            h.update(b'NONE')
        else:
            t = value.detach().contiguous().cpu()
            h.update(str(t.dtype).encode())
            h.update(str(tuple(t.shape)).encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def model_digest(model):
    return tensor_digest(model.state_dict().items())


def parameter_digest(model):
    return tensor_digest(model.named_parameters())


def optimizer_digest(opt):
    h = hashlib.sha256()
    for group_index, group in enumerate(opt.param_groups):
        meta = {k: v for k, v in group.items() if k != 'params'}
        h.update(json.dumps(meta, sort_keys=True).encode())
        for index, parameter in enumerate(group['params']):
            state = opt.state.get(parameter, {})
            for key in sorted(state):
                value = state[key]
                name = '%s/%s/%s' % (group_index, index, key)
                if torch.is_tensor(value):
                    h.update(tensor_digest([(name, value)]).encode())
                else:
                    h.update((name + repr(value)).encode())
    return h.hexdigest()


def rng_get():
    return (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone())


def rng_set(state):
    torch.set_rng_state(state[0])
    torch.cuda.set_rng_state(state[1])


def rng_equal(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def parameter_groups(model, cfg):
    head, base = [], []
    for name, parameter in model.named_parameters():
        (head if name.startswith(('head', 'classifier', 'fc', 'proj')) else base).append(parameter)
    return [dict(params=base, lr=float(cfg['lr'])),
            dict(params=head, lr=float(cfg['lr']) * float(cfg['head_lr_mult']))]


def config(member, variant):
    path = R / ('tests/gpt_q_configs/%s_%s.json' % (member, variant))
    cfg = json.loads(path.read_text())
    assert cfg['q_member'] == member and cfg['q_variant'] == variant
    assert cfg['pretrained'] and cfg['batch_size'] == 32 and cfg['size'] == 320
    assert cfg['loss'] == 'bce' and cfg['pos_weight'] == 'auto'
    return cfg, hashlib.sha256(path.read_bytes()).hexdigest()


def data(cfg):
    cache_path = Path(os.environ.get('CXR_CACHE_320', str(Path.home()/'projects/cxr-cache/v1_320')))
    data_path = Path(os.environ.get('CXR_DATA', str(Path.home()/'projects/cxr-data/extracted/cxr_first')))
    cache = CXRCache(cache_path)
    if (data_path/'cxr_first'/'train.csv').is_file():
        data_path = data_path/'cxr_first'
    assert (data_path/'train.csv').is_file(), str(data_path)
    labels = load_label_map(data_path/'train.csv')
    # Fixed real images isolate mechanism/AMP cost; augmentation/grouped sampler stay in formal trainer.
    ds = CXRDataset(cache, 'train', labels, None, False, cfg['norm_mean'], cfg['norm_std'])
    assert len(ds) == 30344 and len(ds.study_list) == 18513
    batch = next(iter(DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)))
    x = batch['image'].cuda().repeat(1, 3, 1, 1)
    y = batch['label'].cuda()
    assert x.shape == (32, 3, 320, 320) and y.shape == (32, 10)
    return ds, x, y, compute_pos_weight(ds).cuda()


def normal_step(model, opt, scale, criterion, x, y, diagnostic=False):
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda', dtype=torch.float16):
        logits = model(x)
        loss = criterion(logits, y)
    scale.scale(loss).backward()
    scale.unscale_(opt)
    if diagnostic:
        gradients = [p.grad for p in model.parameters()]
        assert all(g is not None for g in gradients)
        # One host synchronization for all finite flags, outside measured steps.
        assert torch.stack([torch.isfinite(g).all() for g in gradients]).all().item()
        assert torch.isfinite(loss).item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    scale.step(opt)
    scale.update()
    return logits, loss


def exact_control(model, initial, start_rng, cfg, ds, x, y, pos_weight, out):
    observations = []
    for use_factory in (False, True):
        model.load_state_dict(initial, strict=True)
        model.train()
        native = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        if use_factory:
            criterion = criterion_factory(native, ds, cfg, out, x.device)
            assert criterion is native
            opt = optimizer_factory(parameter_groups(model, cfg), cfg['weight_decay'], cfg)
            assert type(opt) is torch.optim.AdamW
        else:
            criterion = native
            opt = torch.optim.AdamW(parameter_groups(model, cfg), weight_decay=cfg['weight_decay'])
        scale = torch.amp.GradScaler('cuda', init_scale=128.)
        audit = StepAudit(opt)
        rng_set(start_rng)
        logits, loss = normal_step(model, opt, scale, criterion, x, y, diagnostic=True)
        assert audit.calls == 1
        observations.append(dict(logits=logits.detach().cpu(), loss=float(loss.detach()),
                                 gradients=tensor_digest((n, p.grad) for n, p in model.named_parameters()),
                                 state=model_digest(model), optimizer=optimizer_digest(opt), rng=rng_get()))
        audit.handle.remove()
        del opt, criterion, scale, logits, loss, audit
        gc.collect()
        torch.cuda.empty_cache()
    a, b = observations
    assert torch.equal(a['logits'], b['logits']) and a['loss'] == b['loss']
    assert a['gradients'] == b['gradients'] and a['state'] == b['state']
    assert a['optimizer'] == b['optimizer'] and rng_equal(a['rng'], b['rng'])
    return dict(output_maxdiff=0., loss_identical=True, all_parameter_gradients_identical=True,
                adamw_update_and_buffers_identical=True, optimizer_state_identical=True, rng_identical=True)


def timed_arm(model, initial, start_rng, cfg, ds, x, y, pos_weight, out):
    model.load_state_dict(initial, strict=True)
    model.eval()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
        reference = model(x).detach().clone()
    before_state = model_digest(model)
    before_rng = rng_get()
    criterion = criterion_factory(torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight), ds, cfg, out, x.device)
    opt = optimizer_factory(parameter_groups(model, cfg), cfg['weight_decay'], cfg)
    audit = StepAudit(opt)
    assert model_digest(model) == before_state and rng_equal(before_rng, rng_get())
    assert all(p.requires_grad for p in model.parameters())
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
        candidate = model(x)
    torch.testing.assert_close(reference, candidate, rtol=0, atol=0)
    del reference, candidate
    model.train()
    rng_set(start_rng)
    scale = torch.amp.GradScaler('cuda', init_scale=128.)
    initial_parameters = parameter_digest(model)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        normal_step(model, opt, scale, criterion, x, y, diagnostic=True)
    assert audit.calls == 3 and parameter_digest(model) != initial_parameters
    for _ in range(5):
        normal_step(model, opt, scale, criterion, x, y)
    blocks, successes = [], []
    for _ in range(2):
        guard()
        calls = audit.calls
        torch.cuda.synchronize()
        tick = time.perf_counter()
        for _ in range(10):
            normal_step(model, opt, scale, criterion, x, y)
        torch.cuda.synchronize()
        blocks.append((time.perf_counter()-tick)/10)
        successes.append(audit.calls-calls)
    assert successes == [10, 10], 'Normal timing must contain actual optimizer updates'
    normal_successes = audit.calls
    peak_bytes = torch.cuda.max_memory_allocated()
    # The injected overflow must skip parameters AND Lion/AdamW moments. BN buffers may advance.
    params_before = parameter_digest(model)
    optimizer_before = optimizer_digest(opt)
    calls_before = audit.calls
    scale_before = scale.get_scale()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda', dtype=torch.float16):
        loss = criterion(model(x), y)
    scale.scale(loss).backward()
    next(p for p in model.parameters() if p.grad is not None).grad.fill_(float('inf'))
    scale.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    scale.step(opt)
    scale.update()
    assert audit.calls == calls_before
    assert parameter_digest(model) == params_before and optimizer_digest(opt) == optimizer_before
    assert scale.get_scale() < scale_before
    opt.zero_grad(set_to_none=True)
    result = dict(status='PASS', model=cfg['model'], optimizer=type(opt).__name__,
                  batch=32, size=320, pretrained=True, training_images=len(ds),
                  setup_state_rng_unchanged=True, inference_maxdiff=0., finite_gradients=True,
                  model_updated=True, real_amp_inf_skipped=True, skipped_optimizer_state_unchanged=True,
                  normal_successful_optimizer_calls=normal_successes, timed_successful_calls=successes,
                  seconds_per_step=max(blocks), timing_blocks=blocks, warmup_steps=5, measured_steps=20,
                  diagnostic_steps=3, peak_bytes=peak_bytes,
                  pos_weight=pos_weight.detach().cpu().tolist(),
                  parameter_groups=[dict(lr=g['lr'], weight_decay=g['weight_decay'], betas=list(g['betas']))
                                    for g in opt.param_groups],
                  note='Actual train images and full-train hard-label prior/auto pos_weight. Fixed nonaugmented batch; formal grouped loader/augmentation unchanged. Smoke GradScaler init128, formal default. Diagnostics and hashing excluded from timing.')
    audit.handle.remove()
    del criterion, opt, scale, audit, loss
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    guard()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available(), 'GPU smoke is Slurm-only'
    assert not args.out.exists(), 'Refuse to overwrite smoke evidence'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    report = dict(status='RUNNING', job=os.environ['SLURM_JOB_ID'], timing={}, exact_control={})
    for member, candidate_variant in [('w02', 'prior_ls'), ('g04', 'lion')]:
        guard()
        control_cfg, _ = config(member, 'control')
        random.seed(control_cfg['seed']); np.random.seed(control_cfg['seed'])
        torch.manual_seed(control_cfg['seed']); torch.cuda.manual_seed_all(control_cfg['seed'])
        ds, x, y, pos_weight = data(control_cfg)
        model = build_model(control_cfg['model'], 10, True, size=320).cuda()
        initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        start_rng = rng_get()
        control_out = args.out.parent / ('smoke_%s_control' % member)
        control_out.mkdir(exist_ok=False)
        report['exact_control'][member] = exact_control(model, initial, start_rng, control_cfg,
                                                       ds, x, y, pos_weight, control_out)
        for variant in ('control', candidate_variant):
            cfg, config_sha = config(member, variant)
            out = control_out if variant == 'control' else args.out.parent / ('smoke_%s_%s' % (member, variant))
            if variant != 'control':
                out.mkdir(exist_ok=False)
            result = timed_arm(model, initial, start_rng, cfg, ds, x, y, pos_weight, out)
            result['config_sha256'] = config_sha
            report['timing']['%s_%s' % (member, variant)] = result
            print('Q_SMOKE_ARM_PASS', member, variant, result['timing_blocks'], flush=True)
        del model, initial, ds, x, y, pos_weight
        gc.collect(); torch.cuda.empty_cache()
    report.update(status='PASS', source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  peak_bytes=max(x['peak_bytes'] for x in report['timing'].values()))
    args.out.write_text(json.dumps(report, indent=2))
    print('Q_BATCH32_SMOKE_PASS', str(args.out), flush=True)


if __name__ == '__main__':
    main()

