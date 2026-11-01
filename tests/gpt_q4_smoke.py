"""Slurm-only real w02 head-dropout smoke; normal timing excludes diagnostics."""
import argparse
import gc
import hashlib
import json
import os
import random
import signal
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from gpt_q_smoke import (R, config, data, model_digest, parameter_digest,
                         optimizer_digest, tensor_digest, parameter_groups,
                         rng_get, rng_set, rng_equal, normal_step)
from gpt_q_mechanisms import StepAudit
from gpt_q4_mechanism import ClassifierInputDropout
from src.train import build_model

DEADLINE = datetime.fromisoformat('2026-11-01T18:15:00+08:00').timestamp()


def guard(*args):
    assert time.time() < DEADLINE, 'Q4_FULL_DEADLINE_1815'


def private_sha(adapter):
    return hashlib.sha256(adapter.generator.get_state().cpu().numpy().tobytes()).hexdigest()


def exact_disabled(model, initial, start_rng, cfg, x, y, weight):
    observations = []
    for adapter_enabled in (False, True):
        guard()
        model.load_state_dict(initial, strict=True)
        model.train()
        opt = torch.optim.AdamW(parameter_groups(model, cfg), weight_decay=cfg['weight_decay'])
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
        scale = torch.amp.GradScaler('cuda', init_scale=128.)
        audit = StepAudit(opt)
        rng_set(start_rng)
        adapter = ClassifierInputDropout(model, p=0., seed=20261101) if adapter_enabled else None
        private_before = private_sha(adapter) if adapter is not None else None
        assert rng_equal(start_rng, rng_get())
        logits, loss = normal_step(model, opt, scale, criterion, x, y, diagnostic=True)
        assert audit.calls == 1
        observations.append(dict(logits=logits.detach().cpu(), loss=float(loss.detach()),
                                 gradients=tensor_digest((n, p.grad) for n, p in model.named_parameters()),
                                 state=model_digest(model), optimizer=optimizer_digest(opt), rng=rng_get()))
        if adapter is not None:
            assert private_sha(adapter) == private_before, 'p0 must not draw private masks'
            adapter.close()
        audit.handle.remove()
        del opt, criterion, scale, logits, loss, audit, adapter
        gc.collect()
        torch.cuda.empty_cache()
    a, b = observations
    assert torch.equal(a['logits'], b['logits']) and a['loss'] == b['loss']
    assert a['gradients'] == b['gradients'] and a['state'] == b['state']
    assert a['optimizer'] == b['optimizer'] and rng_equal(a['rng'], b['rng'])
    return dict(output_maxdiff=0., hard_bce_identical=True, all_parameter_gradients_identical=True,
                adamw_update_identical=True, all_optimizer_moments_identical=True,
                global_rng_identical=True, p0_private_rng_unchanged=True)


def check_mask(model):
    """Probe the real Linear input, using only the public adapter interface."""
    model.train()
    before_keys = tuple(model.state_dict())
    before_model, before_rng = model_digest(model), rng_get()
    adapter = ClassifierInputDropout(model, p=.2, seed=20261101)
    assert tuple(model.state_dict()) == before_keys and model_digest(model) == before_model
    assert rng_equal(before_rng, rng_get())
    captured = []
    handle = model.classifier[2].register_forward_pre_hook(lambda m, args: captured.append(args[0].detach().clone()))
    z = torch.ones(32, 1024, device='cuda')
    private_start = adapter.generator.get_state().clone()
    with torch.no_grad():
        model.classifier[2](z)
    first = captured.pop()
    assert torch.logical_or(first == 0, first == 1.25).all().item()
    retained = float((first != 0).float().mean())
    assert .77 < retained < .83 and not torch.equal(first[0], first[1])
    assert not torch.equal(private_start, adapter.generator.get_state())
    adapter.generator.set_state(private_start)
    with torch.no_grad():
        model.classifier[2](z)
    assert torch.equal(first, captured.pop()), 'Private mask stream must reproduce exactly'
    assert rng_equal(before_rng, rng_get()) and model_digest(model) == before_model
    handle.remove()
    adapter.close()
    return dict(p=.2, retain_probability=.8, observed_retained_fraction=retained,
                inverted_values=[0., 1.25], private_seed=20261101,
                per_example_masks_differ=True, private_rng_reproducible=True,
                setup_and_mask_probe_state_global_rng_unchanged=True, unchanged_state_dict_keys=True)


def timed_candidate(model, initial, start_rng, cfg, x, y, weight):
    guard()
    model.load_state_dict(initial, strict=True)
    model.eval()
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
        reference = model(x).detach().clone()
    before_model, before_rng, keys = model_digest(model), rng_get(), tuple(model.state_dict())
    adapter = ClassifierInputDropout(model, p=.2, seed=20261101)
    private_before = private_sha(adapter)
    assert model_digest(model) == before_model and tuple(model.state_dict()) == keys
    assert rng_equal(before_rng, rng_get())
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
        actual = model(x)
    torch.testing.assert_close(reference, actual, rtol=0, atol=0)
    assert private_sha(adapter) == private_before and rng_equal(before_rng, rng_get())
    del reference, actual

    opt = torch.optim.AdamW(parameter_groups(model, cfg), weight_decay=cfg['weight_decay'])
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    scale = torch.amp.GradScaler('cuda', init_scale=128.)
    audit = StepAudit(opt)
    model.train()
    rng_set(start_rng)
    initial_parameters = parameter_digest(model)
    calls = [0]
    def count_backbone(module, args, output):
        calls[0] += 1
    handle = model.features.register_forward_hook(count_backbone)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        normal_step(model, opt, scale, criterion, x, y, diagnostic=True)
    assert audit.calls == calls[0] == 3 and parameter_digest(model) != initial_parameters
    assert private_sha(adapter) != private_before and all(p.requires_grad for p in model.parameters())
    for _ in range(5):
        normal_step(model, opt, scale, criterion, x, y)
    blocks, successful = [], []
    for _ in range(2):
        guard()
        previous_calls = audit.calls
        torch.cuda.synchronize()
        tick = time.perf_counter()
        for _ in range(10):
            normal_step(model, opt, scale, criterion, x, y)
        torch.cuda.synchronize()
        blocks.append((time.perf_counter()-tick)/10)
        successful.append(audit.calls-previous_calls)
    assert successful == [10, 10] and audit.calls == calls[0] == 28
    peak = torch.cuda.max_memory_allocated()
    parameters_before, optimizer_before = parameter_digest(model), optimizer_digest(opt)
    scale_before, calls_before = scale.get_scale(), audit.calls
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda', dtype=torch.float16):
        loss = criterion(model(x), y)
    scale.scale(loss).backward()
    next(p for p in model.parameters() if p.grad is not None).grad.fill_(float('inf'))
    scale.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    scale.step(opt)
    scale.update()
    assert audit.calls == calls_before and calls[0] == 29
    assert parameter_digest(model) == parameters_before and optimizer_digest(opt) == optimizer_before
    assert scale.get_scale() < scale_before
    mechanism_report = adapter.report()
    assert mechanism_report['training_calls'] == 29, 'Mask calls must include the forced AMP-skip forward'
    result = dict(status='PASS', model=cfg['model'], batch=32, size=320,
                  train_images=30344, setup_state_rng_unchanged=True,
                  unchanged_state_dict_keys=True, eval_maxdiff=0., eval_rng_unchanged=True,
                  all_parameters_trainable=True, finite_gradients=True, model_updated=True,
                  private_mask_stream_advanced=True, one_backbone_forward_per_attempt=True,
                  attempted_batches=29, successful_optimizer_calls=28, forced_amp_skips=1,
                  actual_amp_inf_skipped=True, skipped_parameters_and_optimizer_unchanged=True,
                  timing_blocks=blocks, seconds_per_step=max(blocks), warmup_steps=5,
                  diagnostic_steps=3, timed_successful_calls=successful, measured_steps=20,
                  peak_bytes=peak, mechanism=mechanism_report,
                  private_rng_initial_sha256=private_before, private_rng_final_sha256=private_sha(adapter),
                  pos_weight=weight.detach().cpu().tolist(),
                  parameter_groups=[dict(lr=g['lr'], weight_decay=g['weight_decay'], betas=list(g['betas']))
                                    for g in opt.param_groups],
                  note='Original hard BCE/AdamW/unscale/clip5/AMP order. Fixed real nonaugmented train batch; formal grouped loader and augmentation retained. Smoke scale init128, formal default. Hash/finite diagnostics excluded from timing. Forced AMP skip consumes a forward mask but does not update parameters/moments.')
    handle.remove()
    audit.handle.remove()
    adapter.close()
    opt.zero_grad(set_to_none=True)
    del opt, criterion, scale, audit, adapter, loss
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    guard()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available(), 'Slurm GPU only'
    assert int(os.environ.get('SLURM_CPUS_PER_TASK', '4')) <= 4
    assert not args.out.exists(), 'Refuse to overwrite smoke evidence'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(signal, 'SIGALRM'):
        signal.signal(signal.SIGALRM, guard)
        signal.setitimer(signal.ITIMER_REAL, max(.1, DEADLINE-time.time()))
    torch.set_num_threads(4)
    cfg, config_sha = config('w02', 'control')
    random.seed(cfg['seed']); np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    ds, x, y, weight = data(cfg)
    model = build_model(cfg['model'], 10, True, size=320).cuda()
    assert isinstance(model.classifier[2], torch.nn.Linear)
    assert (model.classifier[2].in_features, model.classifier[2].out_features) == (1024, 10)
    assert not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    start_rng = rng_get()
    exact = exact_disabled(model, initial, start_rng, cfg, x, y, weight)
    model.load_state_dict(initial, strict=True)
    masks = check_mask(model)
    candidate = timed_candidate(model, initial, start_rng, cfg, x, y, weight)
    sources = [Path(__file__), R/'tests/gpt_q4_mechanism.py', R/'tests/gpt_q_smoke.py',
               R/'tests/gpt_q_mechanisms.py', R/'src/train.py', R/'src/dataset.py']
    report = dict(status='PASS', job=os.environ['SLURM_JOB_ID'], recipe='w02_classifier_input_dropout_p0.2_epoch6',
                  exact_disabled=exact, mask_probe=masks, timing={'w02_head_dropout':candidate},
                  seconds_per_step=candidate['seconds_per_step'], peak_bytes=candidate['peak_bytes'],
                  control_config_sha256=config_sha, train_images=len(ds),
                  source_sha256={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  deadline='2026-11-01T18:15:00+08:00')
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print('Q4_BATCH32_SMOKE_PASS', candidate['timing_blocks'], str(args.out), flush=True)


if __name__ == '__main__':
    main()
