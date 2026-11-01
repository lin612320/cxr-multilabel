"""Independent fixed Q4 OOF adapter; frozen full/Q/H sources remain untouched."""
import hashlib
import json
from types import SimpleNamespace

import torch
import gpt_q_train as Q
from gpt_q4_mechanism import ClassifierInputDropout
from gpt_q4_oof_policy import fold_config, expected_attempts, OOF_RECIPE

H, R = Q.H, Q.R


def validate_config(cfg):
    Q.validate_config(cfg)
    f, p = cfg['fold'], cfg['q4_dropout']
    path = R / f'tests/gpt_h_configs/w02_f{f}_baseline.json'
    reference_path = R / f'results/gpt_20261030_h/baseline/fold{f}/w02/complete.json'
    original = json.loads(path.read_text())
    reference = json.loads(reference_path.read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == reference['config_sha256']
    assert cfg == fold_config(original, f, p), 'OOF config differs beyond preregistered fields'
    schedules_path = R / 'results/gpt_20261031_n/runtime_audit/summary.json'
    schedules = json.loads(schedules_path.read_text())['schedule_audit']
    matches = [x for x in schedules if x['member'] == reference['member'] and x['fold'] == f]
    assert len(matches) == 1
    attempts = expected_attempts(matches[0], reference, f)
    evidence = dict(recipe=OOF_RECIPE, role=cfg['q4_oof_role'], fold=f, p=float(p),
                    expected_attempted_batches=attempts,
                    historical_complete_path=str(reference_path.relative_to(R)),
                    historical_complete_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                    historical_config_sha256=reference['config_sha256'],
                    schedule_audit_sha256=hashlib.sha256(schedules_path.read_bytes()).hexdigest(),
                    historical_schedule_record=matches[0], reference=reference)
    return evidence


def setup(tr, va, cfg, out, device):
    evidence = validate_config(cfg)
    weights = Q.setup(tr, va, cfg, out, device)
    path = out / 'h_protocol.json'
    report = json.loads(path.read_text())
    assert report['patient_overlap'] == 0 and report['train_images'] == evidence['reference']['train_images']
    report.update(q4_oof_recipe=OOF_RECIPE, q4_oof_role=cfg['q4_oof_role'],
                  q4_recipe=cfg['q4_recipe'], q4_dropout=cfg['q4_dropout'],
                  q4_private_seed=20261101, q4_expected_attempts=evidence['expected_attempted_batches'],
                  official_valid_used_for_training=False,
                  reference_control_scope='new identity only fold0; historical H controls folds1,2')
    path.write_text(json.dumps(report, indent=2))
    (out / 'q4_oof_schedule_audit.json').write_text(json.dumps(evidence, indent=2))
    return weights


def prepare(model, opt, cfg, out):
    evidence = validate_config(cfg)
    step = Q.prepare(model, opt, cfg, out)
    before = H.state_digest(model)
    stochastic = [(n, float(m.p)) for n, m in model.named_modules() if type(m).__name__ == 'StochasticDepth']
    assert len(stochastic) == 36
    try:
        adapter = ClassifierInputDropout(model, p=float(cfg['q4_dropout']), seed=20261101, require_cuda=True)
        assert H.state_digest(model) == before
        assert stochastic == [(n, float(m.p)) for n, m in model.named_modules() if type(m).__name__ == 'StochasticDepth']
        report = adapter.report()
        report.update(initial_state_sha256=before, setup_state_values_unchanged=True,
                      original_Q_control_prepare_passed=True, original_stochastic_depth_count=36,
                      original_stochastic_depth=stochastic, q4_oof_recipe=OOF_RECIPE,
                      q4_oof_role=cfg['q4_oof_role'], expected_attempts=evidence['expected_attempted_batches'])
        (out / 'q4_setup.json').write_text(json.dumps(report, indent=2))
        return SimpleNamespace(step=step, dropout=adapter, expected=evidence['expected_attempted_batches'],
                               reference=evidence['reference'], role=cfg['q4_oof_role'], p=float(cfg['q4_dropout']))
    except BaseException:
        if 'adapter' in locals():
            adapter.close()
        step.handle.remove()
        raise


def finish(audit, attempts, out):
    audit.dropout.close()
    report = audit.dropout.report()
    report.update(attempted_batches=attempts, expected_attempted_batches=audit.expected,
                  q4_oof_recipe=OOF_RECIPE, q4_oof_role=audit.role,
                  training_calls_match_attempts=report['training_calls'] == attempts,
                  control_reproduction_scope='runner must verify complete identity fold0 before any candidate; folds1,2 use historical H')
    (out / 'q4_mask_audit.json').write_text(json.dumps(report, indent=2))
    try:
        Q.finish(audit.step, attempts, out)
        assert attempts == audit.expected == report['training_calls']
        assert report['hook_closed'] and report['all_original_parameters_trainable']
        assert report['setup_global_cpu_rng_unchanged'] and report['setup_global_cuda_rng_unchanged']
        assert (out / 'h_initial_sha.txt').read_text() == audit.reference['initial_state_sha256']
        if audit.p == 0:
            assert audit.role == 'identity_f0' and report['mask_draw_calls'] == 0
            assert report['first_finite_mask_sha256'] is None
            assert report['initial_private_rng_sha256'] == report['final_private_rng_sha256']
        else:
            assert audit.p == .2 and audit.role == 'candidate'
            assert report['mask_draw_calls'] == attempts and report['first_finite_mask_sha256'] is not None
    finally:
        audit.step.handle.remove()
    print('Q4_OOF_MASK_AUDIT', report, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    namespace = dict(__name__='__main__', __file__=str(R / 'src/train.py'), h_setup=setup,
                     h_guard=H.guard, h_weighted_bce=H.weighted_bce, h_hashlib=hashlib,
                     h_state_digest=H.state_digest, q_criterion_factory=Q.criterion_factory,
                     q_optimizer_factory=Q.optimizer_factory, q_prepare=prepare, q_finish=finish)
    exec(compile(Q.adapted_source(), str(R / 'src/train.py') + '[Q4_OOF_fixed_four_run]', 'exec'), namespace)
