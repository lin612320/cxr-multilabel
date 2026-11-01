"""SHA-bound approval for fixed P3 full30344 transfer, never automatic submission."""
from gpt_p3_policy import DEADLINE

RECIPE = 'k04_multilabel_channel_self_challenge_third_epoch7'
O1_SUMMARY_SHA = '57cf01475493a6270b1a9851eee4de4e7c6f34569b703560e2372aebd71a3e26'


def full_config(original):
    assert original['model'] == 'convnext_small' and original['pretrained'] is True
    assert original['valid_official'] is True and original['fold'] == 0
    assert original['epochs'] == 25 and original['seed'] == 42
    assert original['loss'] == 'bce' and original['pos_weight'] == 'auto'
    assert not original.get('init_from')
    return dict(original, h_stop_epoch=7, h_patient_power=0.0,
                save_all_epochs=True, p3_recipe=RECIPE)


def oof_gate(summary):
    r = summary['report']
    return bool(summary['full_baseline_exact'] is True and summary['p1_identity_member_exact'] is True and summary['review_ready'] is True
                and r['delta'] >= .001 and len(r['fold_deltas']) == 3
                and min(r['fold_deltas']) > 0 and r['equal_patient_delta'] >= 0
                and r['bootstrap']['mean_fold_macro_ci95'][0] > 0)


def check_review(summary, digest, review):
    assert oof_gate(summary)
    assert review['summary_sha256'] == digest
    assert review['recipe'] == RECIPE and review['approve_fixed_recipe_full30344'] is True
    assert review['audited_complete_folds'] == [0, 1, 2]
    assert review['source_init_order_patient_hash_audit_passed'] is True
    assert review['o1_control_summary_sha256'] == O1_SUMMARY_SHA


def production_gate(original, control, reproduction_exact):
    return bool(reproduction_exact is True
                and original['delta'] >= .001 and original['equal_patient_delta'] >= 0
                and original['bootstrap']['macro_ci95'][0] > 0
                and control['delta'] > 0 and control['equal_patient_delta'] >= 0
                and control['bootstrap']['macro_ci95'][0] > 0)
