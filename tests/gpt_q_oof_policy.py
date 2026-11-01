"""Independent Round Q confirmation policy; does not alter frozen full-screen code."""
import math
from datetime import datetime

ALLOWED = {('w02', 'prior_ls'), ('g04', 'lion')}
STOPS = {'w02': 6, 'g04': 4}
OOF_CUTOFF = datetime.fromisoformat('2026-11-01T18:30:00+08:00').timestamp()
COMPUTE_GUARD = datetime.fromisoformat('2026-11-01T19:35:00+08:00').timestamp()
DEPLOYMENT_RESERVE_MINUTES = 45


def require_positive_full(summary, member, variant):
    assert (member, variant) in ALLOWED, 'Unregistered member/mechanism pair'
    assert summary['status'] == 'COMPLETE'
    key = member + '_' + variant
    reports = [summary['reports'][key + suffix] for suffix in ('_vs_original', '_vs_control')]
    for report in reports:
        assert math.isfinite(report['delta']) and report['delta'] > 0, 'Full-data fusion must improve both comparators'
        assert math.isfinite(report['equal_patient_delta']) and report['equal_patient_delta'] >= 0, 'Both patient-weighted deltas must be nonnegative'
    assert summary['original_N2_reproduction_exact'] is True
    assert summary['initialization_and_order_matched'] is True
    return key


def validate_review(review, member, variant, summary_sha):
    assert len(summary_sha) == 64 and all(c in '0123456789abcdef' for c in summary_sha)
    assert review['approve_threefold_confirmation'] is True
    assert review['member'] == member and review['variant'] == variant
    assert review['full_summary_sha256'] == summary_sha
    assert review['full_source_config_checkpoint_audit_passed'] is True


def fold_config(original, member, variant, fold):
    assert (member, variant) in ALLOWED
    assert original['fold'] == fold and original['valid_official'] is False
    assert original['h_stop_epoch'] == STOPS[member] and original['h_patient_power'] == 0
    assert original['epochs'] == 10 and original['pretrained'] is True and not original.get('init_from')
    assert original['loss'] == 'bce' and original['pos_weight'] == 'auto'
    assert original['model'] == {'w02': 'convnext_base', 'g04': 'densenet201'}[member]
    assert original['seed'] == {'w02': 7, 'g04': 42}[member]
    assert bool(original.get('grouped_batch')) == (member == 'w02')
    result = dict(original)
    result.update(q_member=member, q_variant=variant, q_smoothing=.05 if variant == 'prior_ls' else 0.,
                  q_deadline='2026-11-01T18:30:00+08:00')
    if variant == 'lion':
        result['lr'] = float(original['lr']) / 3
        result['weight_decay'] = float(original['weight_decay']) * 3
    return result


def timing_admission(now, full_minutes, fold_steps, seconds_per_step, history_minutes):
    assert len(fold_steps) == len(history_minutes) == 3
    assert full_minutes > 0 and seconds_per_step > 0
    # Full duration includes validation/IO; measured normal steps additionally cover actual grouped counts.
    estimates = dict(full_duration_factor_2_2=full_minutes * 2.2,
                     measured_actual_fold_steps=sum(fold_steps) * seconds_per_step * 1.35 / 60 + 9,
                     previous_H_threefold_duration=sum(history_minutes) * 1.15)
    estimate = max(estimates.values()) + 5  # complete fusion/bootstrap and final checkpoint hashes
    allowed_until = min(OOF_CUTOFF, COMPUTE_GUARD - DEPLOYMENT_RESERVE_MINUTES * 60)
    return dict(allowed=now + estimate * 60 < allowed_until, estimated_minutes=estimate,
                component_estimates=estimates, checked_epoch=now, completion_cutoff_epoch=allowed_until,
                compute_guard_epoch=COMPUTE_GUARD, deployment_reserve_minutes=DEPLOYMENT_RESERVE_MINUTES)


def oof_gate(report):
    values = [report['delta'], report['equal_patient_delta'], *report['fold_deltas'],
              *report['bootstrap']['mean_fold_macro_ci95']]
    return (all(math.isfinite(x) for x in values) and len(report['fold_deltas']) == 3 and
            report['delta'] >= .001 and min(report['fold_deltas']) > 0 and
            report['equal_patient_delta'] >= 0 and report['bootstrap']['mean_fold_macro_ci95'][0] > 0)
