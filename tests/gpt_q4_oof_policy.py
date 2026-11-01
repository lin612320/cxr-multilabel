"""Pure preregistered policy for one identity fold and three fixed Q4 folds."""
import math
from datetime import datetime

RECIPE = 'w02_classifier_input_dropout_p0.2_epoch6'
OOF_RECIPE = 'w02_head_dropout_p0.2_identity_f0_then_threefold'
DEADLINE_ISO = '2026-11-01T18:30:00+08:00'
OOF_CUTOFF = datetime.fromisoformat(DEADLINE_ISO).timestamp()
COMPUTE_GUARD = datetime.fromisoformat('2026-11-01T19:35:00+08:00').timestamp()
DEPLOYMENT_RESERVE_MINUTES = 45
RUNS = ((0, 0.0), (0, 0.2), (1, 0.2), (2, 0.2))


def require_positive_full(summary):
    assert summary['status'] == 'COMPLETE' and summary['recipe'] == RECIPE
    assert summary['original_and_control_reproduced_exact'] is True
    assert summary['initialization_and_order_matched'] is True
    for key in ('candidate_vs_original', 'candidate_vs_control'):
        report = summary['reports'][key]
        assert math.isfinite(report['delta']) and report['delta'] > 0
        assert math.isfinite(report['equal_patient_delta']) and report['equal_patient_delta'] >= 0
    assert summary['eligible_for_oof_review'] is True
    return True


def validate_review(review, full_summary_sha, full_summary):
    assert len(full_summary_sha) == 64 and all(c in '0123456789abcdef' for c in full_summary_sha)
    require_positive_full(full_summary)
    assert review['approve_four_run_confirmation'] is True
    assert review['recipe'] == OOF_RECIPE
    assert review['full_summary_sha256'] == full_summary_sha
    assert review['full_source_config_checkpoint_audit_passed'] is True
    assert review['historical_control_limitation_acknowledged'] is True
    return True


def fold_config(original, fold, p):
    assert isinstance(fold, int) and not isinstance(fold, bool) and fold in (0, 1, 2)
    assert isinstance(p, (int, float)) and not isinstance(p, bool)
    assert math.isfinite(p) and (fold, float(p)) in RUNS
    assert original['fold'] == fold and original['valid_official'] is False
    assert original['model'] == 'convnext_base' and original['seed'] == 7
    assert original['pretrained'] is True and not original.get('init_from')
    assert original['epochs'] == 10 and original['h_stop_epoch'] == 6
    assert original['h_patient_power'] == 0 and original['batch_size'] == 32 and original['size'] == 320
    assert original['loss'] == 'bce' and original['pos_weight'] == 'auto'
    assert original['grouped_batch'] is True and original['hflip'] == .5 and original['agg'] == 'mean'
    assert original['lr'] == 1e-4 and original['head_lr_mult'] == 10 and original['weight_decay'] == 1e-4
    assert original['warmup_epochs'] == 1 and original['amp'] is True and original['save_all_epochs'] is True
    assert not any(k.startswith(('q_', 'q4_')) for k in original)
    out = dict(original)
    out.update(q_member='w02', q_variant='control', q_smoothing=0., q_deadline=DEADLINE_ISO,
               q4_recipe=RECIPE, q4_dropout=float(p), q4_private_seed=20261101,
               q4_oof_role='identity_f0' if p == 0 else 'candidate')
    return out


def timing_admission(now, full_minutes, history_minutes, seconds_per_step, fold_steps):
    assert len(history_minutes) == len(fold_steps) == 3
    assert all(math.isfinite(float(x)) and x > 0 for x in [now, full_minutes, seconds_per_step, *history_minutes])
    assert all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in fold_steps)
    # Historical durations include real heldout inference/IO. Four runs always
    # include fold0 twice; no fold may be substituted to obtain a shorter budget.
    history_four = sum(history_minutes) + history_minutes[0]
    steps_four = sum(fold_steps) + fold_steps[0]
    estimates = dict(previous_H_four_run_minutes=history_four * 1.15,
                     full_duration_scaled=full_minutes * 2.2 * history_four / sum(history_minutes),
                     measured_actual_steps=steps_four * seconds_per_step * 1.35 / 60 + 12)
    estimate = max(estimates.values()) + 5
    cutoff = min(OOF_CUTOFF, COMPUTE_GUARD - DEPLOYMENT_RESERVE_MINUTES * 60)
    return dict(allowed=now + estimate * 60 < cutoff, estimated_minutes=estimate,
                component_estimates=estimates, checked_epoch=now,
                completion_cutoff_epoch=cutoff, deployment_reserve_minutes=DEPLOYMENT_RESERVE_MINUTES,
                compute_guard_epoch=COMPUTE_GUARD, fixed_runs=[list(x) for x in RUNS])


def expected_attempts(schedule, reference, fold):
    assert schedule['member'] == reference['member'] == 'w02_convnextbase_full_e10_grouped_hflip_s7'
    assert schedule['fold'] == reference['fold'] == fold
    assert schedule['images'] == reference['train_images']
    assert schedule['stop_epoch'] == reference['production_epoch'] == 6
    assert reference['schedule_epochs'] == 10
    values = schedule['actual_batches_per_epoch']
    assert len(values) == 6 and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in values)
    return sum(values)
