"""Round O prospective production-validation policy, not submission approval."""
from datetime import datetime

DEADLINE = datetime.fromisoformat('2026-11-01T11:35:00+08:00').timestamp()
N4_SUMMARY_SHA = '6736e6b6f698a1c6426462965fcc1c3a8b679e9ef9958e3f9770780285bf98ab'


def full_config(original, coefficient):
    assert coefficient in (0.0, 0.01)
    assert original['model'] == 'convnext_small' and original['pretrained'] is True
    assert original['valid_official'] is True and original['fold'] == 0
    assert original['epochs'] == 25 and original['seed'] == 42
    assert original['loss'] == 'bce' and original['pos_weight'] == 'auto'
    assert not original.get('init_from')
    return dict(original, h_stop_epoch=7, h_patient_power=0.0,
                save_all_epochs=True, n4_lambda=coefficient)


def check_prior(summary, digest):
    assert digest == N4_SUMMARY_SHA
    assert summary['full_baseline_exact'] is True
    r = summary['reports']['k04']
    assert 0 < r['delta'] < .001  # Explicit small-signal follow-up, not retroactive N4 pass.
    assert min(r['fold_deltas']) > 0
    assert r['bootstrap']['mean_fold_macro_ci95'][0] > 0
    assert r['equal_patient_delta'] >= 0
    assert 'k04' not in summary['review_ready']


def worth_deployment_review(versus_original, versus_control):
    # Necessary transfer evidence. This never authorizes a CSV or online claim.
    return all(r['delta'] > 0 and r['equal_patient_delta'] >= 0
               for r in (versus_original, versus_control))
