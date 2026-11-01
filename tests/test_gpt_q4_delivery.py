"""Pure Q4 full-source and second-review gates, without model or data access."""
import copy
import unittest
from gpt_q4_delivery_policy import ARTIFACTS, CONTROL_SUMMARY_SHA, RECIPE, check_release, check_review


def evidence():
    native = dict(q_member='w02', q_variant='control', model='convnext_base', h_stop_epoch=6, epochs=10,
                  q_smoothing=0, q_deadline='2026-11-01T19:35:00+08:00')
    config = dict(native, q_deadline='2026-11-01T18:15:00+08:00', q4_recipe=RECIPE, q4_dropout=.2, q4_private_seed=20261101)
    control = dict(member='w02_convnextbase_full_e10_grouped_hflip_s7', initial_sha256='a', order_sha256='b', loss_audit={'native': True})
    record = dict(recipe=RECIPE, member=control['member'], initial_sha256='a', order_sha256='b', loss_audit={'native': True},
                  protocol=dict(train_images=30344, official_valid_patient_overlap=0, q4_recipe=RECIPE, q4_dropout=.2,
                                q4_private_seed=20261101, fixed_stop_epoch=6, schedule_epochs=10),
                  optimizer_audit=dict(attempted_batches=5777, successful_optimizer_calls=5773, amp_skipped_calls=4),
                  mask_audit=dict(training_calls=5777, mask_draw_calls=5777, hook_closed=True,
                                  setup_global_cpu_rng_unchanged=True, setup_global_cuda_rng_unchanged=True,
                                  all_original_parameters_trainable=True, no_new_parameters_or_state_dict_buffers=True))
    summary = dict(status='COMPLETE', recipe=RECIPE, control_summary_sha256=CONTROL_SUMMARY_SHA,
                   original_and_control_reproduced_exact=True, initialization_and_order_matched=True,
                   no_test_access=True, no_csv=True, eligible_for_oof_review=True, training=record,
                   reports={k: dict(delta=.00001, equal_patient_delta=0.) for k in ('candidate_vs_original', 'candidate_vs_control')})
    full = dict(status='COMPLETE', training={'w02_control': control})
    review = dict(schema='round_q4_single_delivery_review_v1', approve_fixed_q4_raw_validation=True,
                  source_control_initial_order_patient_mask_audit_passed=True,
                  acknowledge_full_validation_only_and_no_online_guarantee=True,
                  artifacts_sha256=dict.fromkeys(ARTIFACTS, 'c' * 64))
    return summary, full, config, native, review


class Q4DeliveryTests(unittest.TestCase):
    def test_small_positive_full_both_comparisons_is_admissible(self):
        check_review(*evidence())

    def test_each_full_delta_and_equal_patient_must_pass(self):
        for name in ('candidate_vs_original', 'candidate_vs_control'):
            for key, value in (('delta', 0.), ('delta', -.01), ('delta', float('nan')), ('equal_patient_delta', -1e-12)):
                values = evidence(); values[0]['reports'][name][key] = value
                with self.subTest(name=name, key=key), self.assertRaises(AssertionError): check_review(*values)

    def test_no_other_recipe_or_config_change(self):
        for change in ({'q4_dropout': .3}, {'q4_private_seed': 7}, {'q_variant': 'prior_ls'}, {'q_smoothing': .05},
                       {'q_deadline': '2026-11-01T19:35:00+08:00'}, {'extra_feature': True}):
            values = evidence(); values[2].update(change)
            with self.subTest(change=change), self.assertRaises(AssertionError): check_review(*values)

    def test_source_initial_order_labels_and_amp_identity(self):
        for field in ('initial', 'order', 'loss', 'optimizer', 'mask', 'patient', 'hook'):
            values = evidence(); rec = values[0]['training']
            if field == 'initial': rec['initial_sha256'] = 'other'
            elif field == 'order': rec['order_sha256'] = 'other'
            elif field == 'loss': rec['loss_audit'] = {'ls': True}
            elif field == 'optimizer': rec['optimizer_audit']['successful_optimizer_calls'] = 5777
            elif field == 'mask': rec['mask_audit']['mask_draw_calls'] = 5776
            elif field == 'patient': rec['protocol']['official_valid_patient_overlap'] = 1
            else: rec['mask_audit']['hook_closed'] = False
            with self.subTest(field=field), self.assertRaises(AssertionError): check_review(*values)

    def test_real_review_requires_complete_artifact_set(self):
        values = evidence(); values[4]['approve_fixed_q4_raw_validation'] = False
        with self.assertRaises(AssertionError): check_review(*values)
        values = evidence(); values[4]['artifacts_sha256'].pop('train/complete.json')
        with self.assertRaises(AssertionError): check_review(*values)

    def test_release_binds_actual_new_raw_and_six_decimal_review(self):
        r = dict(approve_one_exploratory_q4_csv=True, initial_review_sha256='a', raw_validation_sha256='b', config_sha256='c',
                 source_and_actual_new_raw_predictions_audited=True, cache_ids_hashes_and_original_reference_exact=True,
                 packed_and_fixed_six_decimal_effects_reviewed=True, acknowledge_T4_unverified=True,
                 acknowledge_repeated_validation_no_online_guarantee=True)
        check_release(r, 'a', 'b', 'c')
        with self.assertRaises(AssertionError): check_release(r, 'a', 'other', 'c')
        for key in ('source_and_actual_new_raw_predictions_audited', 'cache_ids_hashes_and_original_reference_exact',
                    'packed_and_fixed_six_decimal_effects_reviewed'):
            broken = copy.deepcopy(r); broken[key] = False
            with self.subTest(key=key), self.assertRaises(AssertionError): check_release(broken, 'a', 'b', 'c')

    def test_explicit_weak_path_still_requires_both_macro_gains_and_full_disclosure(self):
        values = evidence()
        summary, _, _, _, review = values
        for report in summary['reports'].values():
            report.update(baseline_macro=.82, candidate_macro=.82001, equal_patient_delta=-.0001,
                          bootstrap={'macro_ci95': [-.0005, .0006]})
        summary['eligible_for_oof_review'] = False
        review['weak_exploration_review'] = dict(approve_macro_positive_weak_raw_exploration=True,
            full_reports_disclosed_verbatim=copy.deepcopy(summary['reports']),
            acknowledge_negative_equal_patient_or_crossing_CI=True, no_oof_authorized=True,
            do_not_label_as_positive_or_strong=True)
        check_review(*values)
        for issue in ('macro', 'disclosure', 'oof'):
            changed = copy.deepcopy(values)
            if issue == 'macro': changed[0]['reports']['candidate_vs_control']['delta'] = 0.
            elif issue == 'disclosure': changed[4]['weak_exploration_review']['full_reports_disclosed_verbatim'] = {}
            else: changed[4]['weak_exploration_review']['no_oof_authorized'] = False
            with self.subTest(issue=issue), self.assertRaises(AssertionError): check_review(*changed)


if __name__ == '__main__':
    unittest.main()
