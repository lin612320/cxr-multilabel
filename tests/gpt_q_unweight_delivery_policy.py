"""Pure source/provenance gates for the fixed training-prior runtime."""
import ast
import math

RECIPE = 'original7_studymean_train_prior_inverse_fixed_table'
UNWEIGHT_SOURCE_SHA = {
    'tests/gpt_q_unweight_run.py': '50d8c72e6877194047a8894f918288ba70b4bfdcfb866d4526ecae103ed84a40',
    'tests/gpt_q_unweight_policy.py': '49f978ac16c9cfe75968d32118c56e4f9bb19c20ecb74d745b90c9d029570468',
    'tests/test_gpt_q_unweight.py': 'afb52ba035c64dc569b5e612b2855e27cf96759df0f2fec801860d97813cc2cb',
    'results/gpt_20261101_q/ROUND_Q_UNWEIGHT_PROTOCOL_CN.txt': '430f81de9771865c627b8bb8b254628f6476deef1e851afe3c28c633764eab20',
}
REVIEW_FILES = {'summary.json', 'FINISHED.json', 'source_manifest.json', 'input_manifest.json',
                'defined_training_weights.json', 'official_valid.npz', 'full_fusion_oof.npz', 'legacy_source_audit.json'}


def check_evidence(summary, defined, review):
    assert review['schema'] == 'round_q_train_prior_delivery_review_v1'
    assert review['approve_fixed_original7_train_prior_raw_validation'] is True
    assert review['source_input_training_weight_and_patient_audit_passed'] is True
    assert review['acknowledge_defined_prior_not_exact_historical_loss_inverse'] is True
    assert review['acknowledge_repeated_validation_no_online_guarantee'] is True
    assert set(review['experiment_files_sha256']) == REVIEW_FILES
    assert summary['status'] == 'COMPLETE' and summary['recipe'] == RECIPE
    assert summary['full_original_N2_Q_reproduction_exact'] is True
    assert summary['H_original_fusion_reproduction_exact'] is True and summary['original_table_unchanged'] is True
    assert summary['legacy_actual_weight_equivalence_claimed'] is False
    assert summary['exact_study_posterior_recovery_claimed'] is False
    for key in ('no_training', 'no_forward', 'no_test_access', 'no_csv', 'requires_separate_deployment_validation'):
        assert summary[key] is True
    assert summary['recommend_submission'] is False
    for key in ('full_report', 'oof_report'):
        rep = summary[key]
        assert math.isfinite(rep['delta']) and rep['delta'] > 0, (key, 'nonpositive complete fusion')
        assert math.isfinite(rep['equal_patient_delta']) and rep['equal_patient_delta'] >= 0, (key, 'negative equal-patient delta')
    assert defined['recipe'] == RECIPE and defined['no_validation_or_test_label_estimation'] is True
    assert defined['legacy_actual_weight_equivalence_claimed'] is False
    assert defined['current_train_labels_equal_all_H_heldout_labels_exact'] is True
    assert defined['Q_control_hard_labels_crosscheck_exact'] is True
    prod = defined['production']
    assert prod['images'] == 30344 and prod['studies'] == 18513
    assert prod['matches_current_native_compute_pos_weight_exact'] is True
    assert len(prod['weights']) == 10 and all(math.isfinite(x) and 0 < x <= 20 for x in prod['weights'])
    assert set(defined['H_training_folds']) == {'0', '1', '2'}
    for f, count in enumerate((20022, 20392, 20274)):
        rec = defined['H_training_folds'][str(f)]
        assert rec['images'] == count and rec['matches_current_native_compute_pos_weight_exact'] is True
    assert len(summary['H_member_audits']) == 21
    assert len({(x['member'], x['fold']) for x in summary['H_member_audits']}) == 21
    assert {(x['member'], x['fold']) for x in summary['H_member_audits']} == {
        (name, fold) for name in summary['full_member_auc_audits'] for fold in range(3)}
    assert all(x['checkpoint_rehashed_now'] and x['patient_overlap'] == 0 and x['member_auc_audit']['exact_rank_and_auc']
               for x in summary['H_member_audits'])
    assert len(summary['full_member_auc_audits']) == 7
    assert all(x['exact_rank_and_auc'] for x in summary['full_member_auc_audits'].values())


def check_release(review, initial_review_sha, raw_validation_sha, config_sha):
    assert review['approve_one_exploratory_train_prior_csv'] is True
    assert review['initial_review_sha256'] == initial_review_sha
    assert review['raw_validation_sha256'] == raw_validation_sha
    assert review['config_sha256'] == config_sha
    assert review['cache_reference_and_raw_member_reproduction_passed'] is True
    assert review['packed_and_fixed_six_decimal_effects_reviewed'] is True
    assert review['acknowledge_T4_unverified'] is True
    assert review['acknowledge_defined_prior_not_exact_posterior_recovery'] is True
    assert review['acknowledge_repeated_validation_no_online_gain_guarantee'] is True


def patch_predict(original):
    """Only fuse changes; raw loading, image inference and study means stay fixed."""
    tree = ast.parse(original)
    nodes = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'fuse']
    assert len(nodes) == 1
    node = nodes[0]
    assert not node.decorator_list
    replacement = '''from q_train_prior import fuse_study_members, RECIPE as TRAIN_PRIOR_RECIPE

def fuse(predictions,cfg):
    assert cfg['score_transform_recipe'] == TRAIN_PRIOR_RECIPE
    names=[item['id'] for item in cfg['members']]
    assert len(predictions)==len(names)==7 and len(set(names))==7
    assert cfg['fusion']=='probability' and cfg['batch_size']==1
    members=dict(zip(names,predictions))
    weights={name:cfg['defined_train_prior_weights'] for name in names}
    # Predictions here are already float64-accumulated study means, cast to
    # float32 then float64 by unchanged predict(); no image-wise correction.
    return fuse_study_members(members,cfg['per_class_members'],weights).astype(np.float32)
'''
    lines = original.splitlines(keepends=True)
    result = ''.join(lines[:node.lineno - 1]) + replacement + ''.join(lines[node.end_lineno:])
    changed = ast.parse(result)
    def rest(t):
        return [ast.dump(x, include_attributes=False) for x in t.body
                if not (isinstance(x, ast.FunctionDef) and x.name == 'fuse')
                and not (isinstance(x, ast.ImportFrom) and x.module == 'q_train_prior')]
    assert rest(tree) == rest(changed), 'Only study fusion and pure NumPy helper import may change'
    return result
