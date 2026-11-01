"""Full30344 matched BCE/SD continuation of a previously fixed recipe, from ImageNet."""
import hashlib
import json
import os
import numpy as np
import torch
import gpt_n4_train as N
from gpt_o_policy import DEADLINE

R, H = N.R, N.H
H.DEADLINE = DEADLINE


class StepAudit:
    def __init__(self, opt):
        assert not opt.defaults.get('fused')
        self.calls = self.zero_lr = 0
        self.lr_sum = [0.0]*len(opt.param_groups)
        self.handle = opt.register_step_post_hook(self.after_step)

    def after_step(self, opt, args, kwargs):
        self.calls += 1
        self.zero_lr += int(all(g['lr'] == 0 for g in opt.param_groups))
        for i, g in enumerate(opt.param_groups):self.lr_sum[i] += float(g['lr'])


def prepare(model, opt, cfg, out):
    assert H.state_digest(model) == json.load(open(R/'results/gpt_20261030_h/baseline/fold0/k04/complete.json'))['initial_state_sha256']
    return StepAudit(opt)


def audit_finish(a, attempts, out):
    assert 0 < a.calls <= attempts
    report = dict(attempted_batches=attempts, successful_optimizer_calls=a.calls,
                  amp_skipped_calls=attempts-a.calls, zero_lr_calls=a.zero_lr,
                  nonzero_lr_calls=a.calls-a.zero_lr, successful_lr_sum_by_group=a.lr_sum)
    (out/'o_optimizer_audit.json').write_text(json.dumps(report, indent=2))
    print('O_OPTIMIZER_AUDIT', report, flush=True)


def adapted_source():
    s = N.adapted_source()
    for old, new in [
        ('    gstep = 0', '    o_audit = o_prepare(model,opt,cfg,out_dir)\n    gstep = 0'),
        ('    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())',
         '    o_audit_finish(o_audit,gstep,out_dir)\n    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())')]:
        assert s.count(old) == 1
        s = s.replace(old, new)
    return s


def objective(base, logits, coefficient):
    assert coefficient in (0.0, 0.01)
    return base if coefficient == 0 else base + N.spectral_penalty(logits, coefficient)


def regularize(base, logits, cfg, out, step):
    assert cfg['loss'] == 'bce' and cfg['pos_weight'] == 'auto'
    assert cfg['h_patient_power'] == 0
    coefficient = float(cfg['n4_lambda'])
    value = objective(base, logits, coefficient)
    if step == 0:
        report = dict(coefficient=coefficient, first_bce=float(base.detach()),
                      first_penalty=float((value-base).detach()),
                      original_weight_decay_retained=float(cfg['weight_decay']),
                      no_additional_rng=True, control_returns_original_loss=coefficient == 0)
        assert torch.isfinite(value)
        (out/'o_loss_audit.json').write_text(json.dumps(report, indent=2))
        print('O_ACTUAL_LOSS', report, flush=True)
    return value


def full_setup(tr, va, cfg, out, device):
    H.guard()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    assert cfg['valid_official'] is True and cfg['h_patient_power'] == 0
    assert cfg['epochs'] == 25 and cfg['h_stop_epoch'] == 7
    assert cfg['pretrained'] is True and not cfg.get('init_from')
    assert len(tr) == 30344 and len(tr.study_list) == 18513
    assert len(va) == 1422 and len(va.study_list) == 859
    assert not set(tr.study_list) & set(va.study_list)
    for k in ('mixup_alpha','cutmix_alpha','study_equal','mil','supcon_weight',
              'view_consistency','ema_decay','swa_epochs','distill_alpha',
              'merge_official_valid','resample'):
        assert not cfg.get(k), k
    meta = np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz')
    gm = dict(zip(meta['study_ids'], meta['groups']))
    vmeta = np.load(R/'results/gpt_20261031_m/deploy/raw_valid_resume_predictions.npz')
    vg = dict(zip(vmeta['study_ids'], vmeta['groups']))
    report = dict(train_images=len(tr), train_studies=len(tr.study_list),
                  valid_images=len(va), valid_studies=len(va.study_list),
                  official_valid_patient_overlap=len({gm[s] for s in tr.study_list} & {vg[s] for s in va.study_list}),
                  schedule_epochs=25, fixed_stop_epoch=7,
                  source_sha256=H.SOURCE_SHA, initialization='original ImageNet, original seed42',
                  job=os.environ['SLURM_JOB_ID'])
    (out/'h_protocol.json').write_text(json.dumps(report, indent=2))
    print('O_FULL_DATA_PROTOCOL', report, flush=True)
    return torch.ones(len(tr.study_list), device=device)


if __name__ == '__main__':
    torch.set_num_threads(4)
    ns = dict(__name__='__main__', __file__=str(R/'src/train.py'),
              h_setup=full_setup, h_guard=H.guard, h_weighted_bce=H.weighted_bce,
              h_hashlib=hashlib, h_state_digest=H.state_digest,
              n4_regularize=regularize, n4_finish=N.finish,
              o_prepare=prepare, o_audit_finish=audit_finish)
    exec(compile(adapted_source(), str(R/'src/train.py')+'[O_full_paired_SD]', 'exec'), ns)
