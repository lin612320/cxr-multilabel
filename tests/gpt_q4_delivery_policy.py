"""Pure gates for one Q4 head-dropout weight replacement, never a score transform."""
import math

RECIPE = 'w02_classifier_input_dropout_p0.2_epoch6'
CONTROL_SUMMARY_SHA = '20925edfcb0ea524b3789f17c3b35456c0a4d8da92214d9411a66f99aa50ca9b'
Q4_MECHANISM_SHA = '2c812f319b226490e59e2ab504150bc9387020b6bee4b105e0aa908db417d031'
Q4_TRAIN_SHA = '4a173f44597e160e49e7a8466d3ae0b2a8e970f87140d7efd76112bf6707e4d3'
ARTIFACTS = {'summary.json', 'FINISHED.json', 'source_manifest.json', 'control_reference.json',
             'full_fusion_valid.npz', 'train/complete.json', 'smoke.json'}


def check_review(summary, control_summary, config, native_config, review):
    assert review['schema'] == 'round_q4_single_delivery_review_v1'
    assert review['approve_fixed_q4_raw_validation'] is True
    assert review['source_control_initial_order_patient_mask_audit_passed'] is True
    assert review['acknowledge_full_validation_only_and_no_online_guarantee'] is True
    assert set(review['artifacts_sha256']) == ARTIFACTS
    assert summary['status'] == control_summary['status'] == 'COMPLETE'
    assert summary['recipe'] == RECIPE and summary['control_summary_sha256'] == CONTROL_SUMMARY_SHA
    assert summary['original_and_control_reproduced_exact'] and summary['initialization_and_order_matched']
    assert summary['no_test_access'] and summary['no_csv']
    for name in ('candidate_vs_original', 'candidate_vs_control'):
        report = summary['reports'][name]
        assert math.isfinite(report['delta']) and report['delta'] > 0, (name, 'nonpositive full fusion')
        assert math.isfinite(report['equal_patient_delta']), (name, 'nonfinite patient sensitivity')
    positive = all(summary['reports'][name]['equal_patient_delta'] >= 0
                   for name in ('candidate_vs_original', 'candidate_vs_control'))
    assert summary['eligible_for_oof_review'] == positive
    if not positive:
        # Explicitly reviewed before data release, never an automatic bypass.
        # Both macro deltas remain strictly positive, even on this weak path.
        weak = review.get('weak_exploration_review')
        assert isinstance(weak, dict)
        assert weak['approve_macro_positive_weak_raw_exploration'] is True
        assert weak['full_reports_disclosed_verbatim'] == summary['reports']
        assert weak['acknowledge_negative_equal_patient_or_crossing_CI'] is True
        assert weak['no_oof_authorized'] is True
        assert weak['do_not_label_as_positive_or_strong'] is True
        for report in summary['reports'].values():
            assert all(math.isfinite(report[k]) for k in ('baseline_macro', 'candidate_macro', 'delta', 'equal_patient_delta'))
            ci = report['bootstrap']['macro_ci95']
            assert len(ci) == 2 and all(math.isfinite(x) for x in ci) and ci[0] <= ci[1]
    expected = dict(native_config, q_deadline='2026-11-01T18:15:00+08:00',
                    q4_recipe=RECIPE, q4_dropout=.2, q4_private_seed=20261101)
    assert config == expected
    assert config['q_member'] == 'w02' and config['q_variant'] == 'control'
    assert config['model'] == 'convnext_base' and config['h_stop_epoch'] == 6 and config['epochs'] == 10
    record, control = summary['training'], control_summary['training']['w02_control']
    assert record['recipe'] == RECIPE and record['member'] == control['member']
    assert record['initial_sha256'] == control['initial_sha256'] and record['order_sha256'] == control['order_sha256']
    assert record['loss_audit'] == control['loss_audit']
    protocol = record['protocol']
    assert protocol['train_images'] == 30344 and protocol['official_valid_patient_overlap'] == 0
    assert protocol['q4_recipe'] == RECIPE and protocol['q4_dropout'] == .2 and protocol['q4_private_seed'] == 20261101
    assert protocol['fixed_stop_epoch'] == 6 and protocol['schedule_epochs'] == 10
    opt, mask = record['optimizer_audit'], record['mask_audit']
    assert opt['attempted_batches'] == opt['successful_optimizer_calls'] + opt['amp_skipped_calls'] == 5777
    assert opt['successful_optimizer_calls'] > 0 and opt['amp_skipped_calls'] >= 0
    assert mask['training_calls'] == mask['mask_draw_calls'] == 5777
    assert mask['hook_closed'] and mask['setup_global_cpu_rng_unchanged'] and mask['setup_global_cuda_rng_unchanged']
    assert mask['all_original_parameters_trainable'] and mask['no_new_parameters_or_state_dict_buffers']


def check_release(review, initial_sha, raw_sha, config_sha):
    assert review['approve_one_exploratory_q4_csv'] is True
    assert review['initial_review_sha256'] == initial_sha
    assert review['raw_validation_sha256'] == raw_sha
    assert review['config_sha256'] == config_sha
    for field in ('source_and_actual_new_raw_predictions_audited', 'cache_ids_hashes_and_original_reference_exact',
                  'packed_and_fixed_six_decimal_effects_reviewed', 'acknowledge_T4_unverified',
                  'acknowledge_repeated_validation_no_online_guarantee'):
        assert review[field] is True
