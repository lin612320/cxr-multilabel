"""Fail-closed transfer of the one preregistered P1 hidden-mix recipe."""
from datetime import datetime

DEADLINE = datetime.fromisoformat('2026-11-01T15:35:00+08:00').timestamp()
RECIPE = 'k04_features5_manifold_alpha2_p0.5_epoch7'
RUNS = [a + '_f' + str(f) for a in ['identity', 'manifold'] for f in range(3)]


def full_config(original, enabled):
    assert isinstance(enabled, bool)
    assert original['model'] == 'convnext_small' and original['pretrained']
    assert original['valid_official'] is True and original['epochs'] == 25
    assert original['seed'] == 42 and not original.get('init_from')
    assert original['loss'] == 'bce' and original['pos_weight'] == 'auto'
    return dict(original, h_stop_epoch=7, h_patient_power=0., save_all_epochs=True,
                p_recipe=RECIPE, p_mix=enabled)


def oof_gate(summary):
    a = summary['reports']['manifold_vs_H']; b = summary['reports']['manifold_vs_identity']
    return bool(summary['full_baseline_exact'] and summary['review_ready']
                and a['delta'] >= .001 and len(a['fold_deltas']) == 3
                and min(a['fold_deltas']) > 0 and a['equal_patient_delta'] >= 0
                and a['bootstrap']['mean_fold_macro_ci95'][0] > 0
                and b['delta'] > 0 and b['equal_patient_delta'] >= 0
                and b['bootstrap']['mean_fold_macro_ci95'][0] > 0)


def check_review(summary, digest, review):
    assert oof_gate(summary)
    assert review['summary_sha256'] == digest
    assert review['recipe'] == RECIPE and review['approve_fixed_recipe_full30344'] is True
    assert review['audited_complete_runs'] == RUNS
    assert review['source_init_order_patient_hash_audit_passed'] is True


def production_gate(original, control):
    return bool(original['delta'] >= .001 and original['equal_patient_delta'] >= 0
                and original['bootstrap']['macro_ci95'][0] > 0
                and control['delta'] > 0 and control['equal_patient_delta'] >= 0
                and control['bootstrap']['macro_ci95'][0] > 0)
