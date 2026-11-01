"""Pure checks for the fixed N6 production experiment; no submission approval."""


def check_evidence(review, summary, summary_sha, finished_sha):
    assert review['approve_fixed_recipe_full30344'] is True
    assert review['recipe'] == 'k04_lookahead_k5_alpha0.5_epoch7'
    assert review['summary_sha256'] == summary_sha == finished_sha
    assert review['audited_complete_folds'] == [0, 1, 2]
    assert review['source_init_order_patient_hash_audit_passed'] is True
    assert summary['full_baseline_exact'] is True
    assert summary['completed_members'] == ['k04']
    assert summary['review_ready'] == ['k04']
    r = summary['reports']['k04']
    assert r['delta'] >= .001
    assert len(r['fold_deltas']) == 3 and min(r['fold_deltas']) > 0
    assert r['bootstrap']['mean_fold_macro_ci95'][0] > 0
    assert r['equal_patient_delta'] >= 0


def full_config(original):
    assert original['model'] == 'convnext_small'
    assert original['pretrained'] is True and not original.get('init_from')
    assert original['valid_official'] is True and original['fold'] == 0
    assert original['epochs'] == 25 and original['seed'] == 42
    assert original['loss'] == 'bce' and original['pos_weight'] == 'auto'
    return dict(original, h_stop_epoch=7, h_patient_power=0.,
                save_all_epochs=True, n6_k=5, n6_alpha=.5)
