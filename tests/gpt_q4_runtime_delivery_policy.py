"""Pure gates for one Q4 package's identical-prediction runtime derivative."""
from gpt_q_runtime_delivery_policy import PROBE_FILES

RECIPE = 'w02_classifier_input_dropout_p0.2_epoch6'
HELPER_SHA = 'a96017b7074f4f2492d351ad3223388ad5f0badd9a9900d1829dbafd3e2a611a'
HELPER_POLICY_SHA = '3f5a9ff14e4986430798d7b51469ebc772f4fffe8b38bf9e5ec426c30b9f673c'
Q4_DELIVERY_SHA = '54cd5e3ec645d445acbaffd5a5ec6ec7ef768908edbeb5b32ff64fab23ab63b8'
Q4_POLICY_SHA = '11e4b9e142e2f6c4643e09a2281595a95020b7da2c51acb9f8ff0b5d9e264879'


def check_review(review, chosen, release, manifest, config):
    assert review['schema'] == 'round_q4_single_same_predictions_runtime_review_v1'
    for key in ('approve_single_q4_runtime_derivative', 'probe_source_numerical_latency_hash_audit_passed',
                'parent_single_package_raw_and_csv_audited', 'acknowledge_T4_not_proven',
                'acknowledge_same_predictions_not_additional_accuracy_candidate'):
        assert review[key] is True
    assert review['selected_mode'] == chosen
    assert set(review['probe_files_sha256']) == PROBE_FILES
    assert 'parents' not in review and 'deliveries' not in release
    assert release['status'] == 'COMPLETE'
    assert release['online_submission_performed'] is False and release['recommend'] is False
    assert release['candidate'] == review['parent']['candidate'] == config['candidate_id'] == manifest['candidate']
    assert manifest['candidate_id'] == config['candidate_id']
    assert manifest['recipe'] == RECIPE and config['training_recipe'] == RECIPE
    assert manifest['status'] == 'VERIFIED_EXPLORATORY_Q4_CANDIDATE_ONLINE_UNTESTED'
    assert manifest['recommend'] is False and manifest['online_score'] is None
    assert manifest['graph_enabled'] is False and manifest['inference_hook'] is False
    assert config['inference_hook'] is False
    assert config['batch_size'] == 1 and config['fusion'] == 'probability'
    assert config['norm'] == {'mean': .492905, 'std': .293502}
    assert len(config['members']) == len({x['id'] for x in config['members']}) == 7
    assert manifest['csv']['sha256'] == release['csv_sha256'] == review['parent']['csv_sha256']
    assert manifest['csv']['rows'] == 14140 and manifest['csv']['studies'] == 1414
    assert manifest['raw_reproduction']['byte_identical'] is True
    assert manifest['raw_reproduction']['sha256'] == release['csv_sha256']
    raw = manifest['raw_validation']
    assert raw['recipe'] == RECIPE and raw['actual_new_q4_raw_inference_completed'] is True
    assert raw['original_and_packed_raw_members_exact'] is True
    assert raw['model_count'] == 7 and raw['inference_hook'] is False
    assert raw['config_sha256'] == review['parent']['config_sha256']
    assert manifest['loaded_model_code_license_bytes'] <= 500000000
    assert release['unpacked_bytes'] <= 500000000
