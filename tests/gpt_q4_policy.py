"""Pure policy for the single registered w02 classifier-input dropout run."""
from copy import deepcopy
from datetime import datetime
import math

RECIPE = 'w02_classifier_input_dropout_p0.2_epoch6'
PRIVATE_SEED = 20261101
TRAIN_DEADLINE = '2026-11-01T18:15:00+08:00'
COMPUTE_DEADLINE = '2026-11-01T19:35:00+08:00'
CONTROL_CONFIG = {
    'data_dir': '${CXR_DATA}', 'cache_dir': '${CXR_CACHE_320}',
    'model': 'convnext_base', 'pretrained': True, 'size': 320,
    'epochs': 10, 'batch_size': 32, 'lr': 0.0001, 'head_lr_mult': 10.0,
    'weight_decay': 0.0001, 'loss': 'bce', 'pos_weight': 'auto',
    'warmup_epochs': 1, 'amp': True, 'seed': 7, 'fold': 0,
    'valid_official': True, 'agg': 'mean', 'workers': 3,
    'grouped_batch': True, 'hflip': 0.5, 'h_stop_epoch': 6,
    'h_patient_power': 0.0, 'q_member': 'w02', 'q_variant': 'control',
    'q_smoothing': 0.0, 'q_deadline': COMPUTE_DEADLINE,
    'norm_mean': 0.492905, 'norm_std': 0.293502,
}


def full_config(original_w02_control_config):
    assert original_w02_control_config == CONTROL_CONFIG, 'Frozen full w02 control config changed'
    cfg = deepcopy(original_w02_control_config)
    cfg.update(q4_recipe=RECIPE, q4_dropout=0.2, q4_private_seed=PRIVATE_SEED,
               q_deadline=TRAIN_DEADLINE)
    validate_config(cfg, original_w02_control_config)
    return cfg


def validate_config(cfg, original_control=None):
    base = CONTROL_CONFIG if original_control is None else original_control
    assert base == CONTROL_CONFIG, 'Not the registered complete full w02 control'
    assert set(cfg) == set(base) | {'q4_recipe', 'q4_dropout', 'q4_private_seed'}
    assert cfg['q4_recipe'] == RECIPE
    assert cfg['q4_dropout'] == 0.2 and not isinstance(cfg['q4_dropout'], bool)
    assert cfg['q4_private_seed'] == PRIVATE_SEED and not isinstance(cfg['q4_private_seed'], bool)
    assert cfg['q_deadline'] == TRAIN_DEADLINE
    restored = {k: v for k, v in cfg.items() if not k.startswith('q4_')}
    restored['q_deadline'] = COMPUTE_DEADLINE
    assert restored == base, 'Only registered head dropout and cutoff may differ'
    return True


def _report(report):
    delta = float(report['delta'])
    eq = float(report['equal_patient_delta'])
    interval = report['bootstrap']['macro_ci95']
    assert len(interval) == 2
    lo, hi = map(float, interval)
    assert all(math.isfinite(x) for x in (delta, eq, lo, hi)) and lo <= hi
    return delta, eq, lo, hi


def evidence_grade(original_report, matched_control_report):
    """No claim of online improvement; paired full-fusion reports only."""
    reports = [_report(original_report), _report(matched_control_report)]
    if all(delta > 0 and eq >= 0 for delta, eq, _, _ in reports):
        if reports[0][0] >= 0.001 and all(lo > 0 for _, _, lo, _ in reports):
            return 'STRONG_EXPLORATORY'
        return 'POSITIVE_EXPLORATORY'
    return 'WEAK_OR_NEGATIVE_EXPLORATORY'


def oof_admissible(original_report, matched_control_report):
    return all(delta > 0 and eq >= 0
               for delta, eq, _, _ in [_report(original_report), _report(matched_control_report)])


def timing_admission(now_epoch, slow_s, attempts=5777,
                     deadline=TRAIN_DEADLINE, reserve_minutes=45):
    """Measured slower group +35% time margin and 3 min validation/I/O.

    Training must finish by18:15. Independently retain>=45min before19:35;
    the reserved delivery window is not deducted twice from18:15.
    """
    assert attempts == 5777 and not isinstance(attempts, bool)
    assert math.isfinite(float(now_epoch)) and float(now_epoch) > 0
    assert math.isfinite(float(slow_s)) and float(slow_s) > 0
    assert reserve_minutes == 45 and deadline == TRAIN_DEADLINE
    finish = float(now_epoch) + (attempts * float(slow_s) * 1.35 + 180)
    cutoff = datetime.fromisoformat(deadline).timestamp()
    guard = datetime.fromisoformat(COMPUTE_DEADLINE).timestamp()
    return dict(admitted=finish < cutoff and finish + reserve_minutes * 60 < guard,
                estimated_finish_epoch=finish, train_cutoff_epoch=cutoff,
                compute_guard_epoch=guard, estimated_minutes=(finish-float(now_epoch))/60,
                deployment_reserve_minutes=reserve_minutes,
                seconds_per_step=float(slow_s), attempted_batches=attempts,
                no_relaxation_or_scan=True)
