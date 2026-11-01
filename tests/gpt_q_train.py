"""Round Q full/OOF adapter of the exact historical trainer, fixed endpoints."""
import hashlib
import json
import os
from datetime import datetime
import numpy as np
import torch
import gpt_h_train as H
from gpt_q_mechanisms import StepAudit, optimizer_factory, criterion_factory

R = H.R


def validate_config(cfg):
    member, variant = cfg['q_member'], cfg['q_variant']
    assert member in ('w02', 'g04') and variant in ('control', 'prior_ls', 'lion')
    expected = dict(w02=('convnext_base', 7, 6), g04=('densenet201', 42, 4))[member]
    assert (cfg['model'], cfg['seed'], cfg['h_stop_epoch']) == expected
    assert cfg['epochs'] == 10 and cfg['warmup_epochs'] == 1
    assert cfg['pretrained'] is True and not cfg.get('init_from')
    assert cfg['loss'] == 'bce' and cfg['pos_weight'] == 'auto'
    assert cfg['h_patient_power'] == 0 and cfg['batch_size'] == 32 and cfg['size'] == 320
    assert cfg['head_lr_mult'] == 10 and cfg.get('grad_accum', 1) == 1
    assert cfg.get('save_all_epochs', True) is True and cfg.get('amp', True) is True
    assert bool(cfg.get('grouped_batch', False)) == (member == 'w02')
    if member == 'w02':
        assert cfg.get('hflip') == 0.5 and cfg['agg'] == 'mean'
    else:
        assert not cfg.get('hflip') and cfg['agg'] == 'max'
    assert abs(float(cfg['lr']) - (1e-4/3 if variant == 'lion' else 1e-4)) < 1e-12
    assert abs(float(cfg['weight_decay']) - (3e-4 if variant == 'lion' else 1e-4)) < 1e-12
    assert float(cfg.get('q_smoothing', 0)) == (0.05 if variant == 'prior_ls' else 0)
    for key in ('mixup','cutmix','mixup_alpha','cutmix_alpha','study_equal','mil','supcon_weight',
                'view_dim','view_consistency','ema_decay','swa_last_n','swa_epochs','distill_from',
                'distill_alpha','merge_official_valid','resample','max_train_images','max_val_images',
                'p_recipe','p2_recipe','p3_recipe','p4_recipe','o5_recipe','n4_lambda','l2_alpha',
                'n6_recipe','o4_recipe','freeze_backbone'):
        assert not cfg.get(key), (key, cfg.get(key))
    deadline = datetime.fromisoformat(cfg['q_deadline'])
    assert deadline.tzinfo is not None
    H.DEADLINE = deadline.timestamp()


def setup(tr, va, cfg, out, device):
    validate_config(cfg)
    H.guard()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    if not cfg['valid_official']:
        weights = H.setup(tr, va, cfg, out, device)
        report = json.loads((out/'h_protocol.json').read_text())
        report.update(q_member=cfg['q_member'], q_variant=cfg['q_variant'],
                      grouped_batch=bool(cfg.get('grouped_batch')), q_deadline=cfg['q_deadline'])
        (out/'h_protocol.json').write_text(json.dumps(report, indent=2))
        return weights
    assert len(tr) == 30344 and len(tr.study_list) == 18513
    assert len(va) == 1422 and len(va.study_list) == 859
    assert not set(tr.study_list) & set(va.study_list)
    meta = np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz')
    gm = dict(zip(meta['study_ids'], meta['groups']))
    vmeta = np.load(R/'results/gpt_20261031_m/deploy/raw_valid_resume_predictions.npz')
    vg = dict(zip(vmeta['study_ids'], vmeta['groups']))
    overlap = {gm[s] for s in tr.study_list} & {vg[s] for s in va.study_list}
    assert not overlap
    report = dict(train_images=len(tr), train_studies=len(tr.study_list), valid_images=len(va),
                  valid_studies=len(va.study_list), official_valid_patient_overlap=0, patient_overlap=0,
                  schedule_epochs=cfg['epochs'], fixed_stop_epoch=cfg['h_stop_epoch'],
                  source_sha256=H.SOURCE_SHA, initialization='original ImageNet', seed=cfg['seed'],
                  q_member=cfg['q_member'], q_variant=cfg['q_variant'], q_deadline=cfg['q_deadline'],
                  grouped_batch=bool(cfg.get('grouped_batch')), job=os.environ['SLURM_JOB_ID'])
    (out/'h_protocol.json').write_text(json.dumps(report, indent=2))
    print('Q_FULL_DATA_PROTOCOL', report, flush=True)
    return torch.ones(len(tr.study_list), device=device)


def prepare(model, opt, cfg, out):
    before = H.state_digest(model)
    fold = 0 if cfg['valid_official'] else int(cfg['fold'])
    reference_path = R/f'results/gpt_20261030_h/baseline/fold{fold}'/cfg['q_member']/'complete.json'
    reference = json.loads(reference_path.read_text())
    assert before == reference['initial_state_sha256'], 'Original H ImageNet initialization mismatch'
    cpu = torch.get_rng_state().clone()
    cuda = torch.cuda.get_rng_state().clone()
    audit = StepAudit(opt)
    assert H.state_digest(model) == before
    assert torch.equal(cpu, torch.get_rng_state()) and torch.equal(cuda, torch.cuda.get_rng_state())
    assert all(p.requires_grad for p in model.parameters())
    report = dict(initial_state_sha256=before, original_H_initial_state_matched=True,
                  initial_reference_path=str(reference_path.relative_to(R)),
                  initial_reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                  setup_state_rng_unchanged=True,
                  all_original_parameters_trainable=True, optimizer=type(opt).__name__,
                  parameter_groups=[dict(lr=float(g['lr']), weight_decay=float(g['weight_decay']),
                                         tensors=len(g['params']), betas=list(g['betas']))
                                    for g in opt.param_groups],
                  lr_and_wd_transformed_in_config_only=True,
                  batchnorm_modules=sum(isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
                                        for m in model.modules()))
    (out/'q_setup.json').write_text(json.dumps(report, indent=2))
    return audit


def finish(audit, attempts, out):
    assert 0 < audit.calls <= attempts
    report = dict(attempted_batches=attempts, successful_optimizer_calls=audit.calls,
                  amp_skipped_calls=attempts-audit.calls, amp_skips=attempts-audit.calls,
                  zero_lr_calls=audit.zero_lr, nonzero_lr_calls=audit.calls-audit.zero_lr,
                  successful_lr_sum_by_group=audit.lr_sum,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                  audit_method='Optimizer.register_step_post_hook; counts real GradScaler calls')
    (out/'q_optimizer_audit.json').write_text(json.dumps(report, indent=2))
    print('Q_OPTIMIZER_AUDIT', report, flush=True)


def adapted_source():
    s = H.adapted_source()
    replacements = [
        ('        criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_weight)',
         '        criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_weight)\n'
         '        criterion = q_criterion_factory(criterion,tr,cfg,out_dir,device)'),
        ('    opt = torch.optim.AdamW([', '    opt = q_optimizer_factory(['),
        ('    ], weight_decay=wd)', '    ], weight_decay=wd, cfg=cfg)'),
        ('    gstep = 0', '    q_audit = q_prepare(model,opt,cfg,out_dir)\n    gstep = 0'),
        ('    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())',
         '    q_finish(q_audit,gstep,out_dir)\n    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())')]
    for old, new in replacements:
        assert s.count(old) == 1, (old, s.count(old))
        s = s.replace(old, new)
    # All native grouped-loader and epoch reseeding branches remain untouched.
    assert 'grp_sampler.set_epoch(epoch)' in s and 'if grouped_batch:' in s
    return s


if __name__ == '__main__':
    torch.set_num_threads(4)
    ns = dict(__name__='__main__', __file__=str(R/'src/train.py'), h_setup=setup,
              h_guard=H.guard, h_weighted_bce=H.weighted_bce, h_hashlib=hashlib,
              h_state_digest=H.state_digest, q_criterion_factory=criterion_factory,
              q_optimizer_factory=optimizer_factory, q_prepare=prepare, q_finish=finish)
    exec(compile(adapted_source(), str(R/'src/train.py')+'[Q_fixed_full_or_oof]', 'exec'), ns)
