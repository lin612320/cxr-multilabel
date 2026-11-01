"""Pure gates and portable score arithmetic; no images, models or GPU."""
import ast
import copy
import sys
import unittest
from unittest.mock import patch

import numpy as np

import gpt_q_unweight_policy as transform
from gpt_q_unweight_delivery_policy import RECIPE, REVIEW_FILES, check_evidence, check_release, patch_predict
from gpt_q_unweight_delivery import round_six, rounding_ties


def evidence():
    s = dict(status='COMPLETE', recipe=RECIPE, full_original_N2_Q_reproduction_exact=True,
             H_original_fusion_reproduction_exact=True, original_table_unchanged=True,
             legacy_actual_weight_equivalence_claimed=False, exact_study_posterior_recovery_claimed=False,
             no_training=True, no_forward=True, no_test_access=True, no_csv=True,
             requires_separate_deployment_validation=True, recommend_submission=False,
             full_report={'delta': .00001, 'equal_patient_delta': 0},
             oof_report={'delta': .00001, 'equal_patient_delta': 0},
             full_member_auc_audits={n: {'exact_rank_and_auc': True} for n in transform.MEMBERS.values()},
             H_member_audits=[dict(member=n, fold=f, checkpoint_rehashed_now=True, patient_overlap=0,
                                   member_auc_audit={'exact_rank_and_auc': True})
                              for n in transform.MEMBERS.values() for f in range(3)])
    d = dict(recipe=RECIPE, no_validation_or_test_label_estimation=True,
             legacy_actual_weight_equivalence_claimed=False, current_train_labels_equal_all_H_heldout_labels_exact=True,
             Q_control_hard_labels_crosscheck_exact=True,
             production=dict(images=30344, studies=18513, matches_current_native_compute_pos_weight_exact=True,
                             weights=[2.] * 10),
             H_training_folds={str(f): dict(images=n, matches_current_native_compute_pos_weight_exact=True)
                               for f, n in enumerate((20022, 20392, 20274))})
    r = dict(schema='round_q_train_prior_delivery_review_v1', approve_fixed_original7_train_prior_raw_validation=True,
             source_input_training_weight_and_patient_audit_passed=True,
             acknowledge_defined_prior_not_exact_historical_loss_inverse=True,
             acknowledge_repeated_validation_no_online_guarantee=True,
             experiment_files_sha256=dict.fromkeys(REVIEW_FILES, 'a' * 64))
    return s, d, r


class UnweightDeliveryTests(unittest.TestCase):
    def test_explicit_fixed_gate_has_no_added_point001_requirement(self):
        check_evidence(*evidence())

    def test_both_full_and_oof_need_positive_delta_nonnegative_eq(self):
        for arm in ('full_report', 'oof_report'):
            for key, value in (('delta', 0), ('delta', -.01), ('equal_patient_delta', -1e-12), ('delta', float('nan'))):
                s, d, r = evidence(); s[arm][key] = value
                with self.subTest(arm=arm, key=key, value=value), self.assertRaises(AssertionError):
                    check_evidence(s, d, r)

    def test_reject_unreviewed_prior_wrong_population_or_incomplete_H(self):
        for issue in ('approval', 'population', 'source_claim', 'fold', 'test', 'missing_sha'):
            s, d, r = evidence()
            if issue == 'approval': r['approve_fixed_original7_train_prior_raw_validation'] = False
            elif issue == 'population': d['production']['images'] = 30343
            elif issue == 'source_claim': s['legacy_actual_weight_equivalence_claimed'] = True
            elif issue == 'fold': s['H_member_audits'][0]['fold'] = 4
            elif issue == 'test': s['no_test_access'] = False
            else: r['experiment_files_sha256'].pop('input_manifest.json')
            with self.subTest(issue=issue), self.assertRaises(AssertionError):
                check_evidence(s, d, r)

    def test_release_requires_second_review_bound_to_raw_and_6dp(self):
        r = dict(approve_one_exploratory_train_prior_csv=True, initial_review_sha256='a',
                 raw_validation_sha256='b', config_sha256='c', cache_reference_and_raw_member_reproduction_passed=True,
                 packed_and_fixed_six_decimal_effects_reviewed=True, acknowledge_T4_unverified=True,
                 acknowledge_defined_prior_not_exact_posterior_recovery=True,
                 acknowledge_repeated_validation_no_online_gain_guarantee=True)
        check_release(r, 'a', 'b', 'c')
        with self.assertRaises(AssertionError): check_release(r, 'a', 'wrong', 'c')
        r['packed_and_fixed_six_decimal_effects_reviewed'] = False
        with self.assertRaises(AssertionError): check_release(r, 'a', 'b', 'c')

    def test_portable_only_fuse_changed_and_matches_final_float32(self):
        original = ('import numpy as np\ndef preprocess(p): return p\n'
                    'def fuse(predictions,cfg):\n    return np.mean(predictions,axis=0)\n'
                    'def predict(p): return p\n')
        changed = patch_predict(original)
        names = sorted(transform.MEMBERS.values())
        cfg = dict(score_transform_recipe=RECIPE, members=[{'id': n} for n in names],
                   fusion='probability', batch_size=1, per_class_members=transform.ORIGINAL_TABLE,
                   defined_train_prior_weights=[2.] * 10)
        members = {n: np.linspace(.01 + .01 * i, .81 + .01 * i, 40).reshape(4, 10).astype(np.float32).astype(float)
                   for i, n in enumerate(names)}
        with patch.dict(sys.modules, {'q_train_prior': transform}):
            ns = {}; exec(compile(changed, '<portable_prior>', 'exec'), ns)
        result = ns['fuse']([members[n] for n in names], cfg)
        expected = transform.fuse_study_members(members, transform.ORIGINAL_TABLE,
                                                {n: cfg['defined_train_prior_weights'] for n in names}).astype(np.float32)
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.array_equal(result.view(np.uint8), expected.view(np.uint8)))
        self.assertEqual(ns['preprocess'](5), 5)
        self.assertEqual(ns['predict'](6), 6)
        ast.parse(changed)

    def test_after_study_mean_is_not_imagewise_transform(self):
        images = np.asarray([[.1] * 10, [.9] * 10])
        after = transform.unweight(images.mean(axis=0, keepdims=True), [3.] * 10)
        before = transform.unweight(images, [3.] * 10).mean(axis=0, keepdims=True)
        self.assertFalse(np.array_equal(after, before))
        np.testing.assert_array_equal(after, np.full((1, 10), .25))

    def test_fixed_six_decimal_reports_new_ties_without_epsilon(self):
        original = np.tile(np.asarray([0., .0000001, .00000049, .00000051, 1.])[:, None], (1, 10))
        rounded = round_six(np, original)
        self.assertEqual(rounded.dtype, np.float64)
        np.testing.assert_array_equal(rounded[:, 0], [0., 0., 0., .000001, 1.])
        audit = rounding_ties(np, original, rounded)
        self.assertEqual(audit['lost_distinct_values_per_class'], [2] * 10)
        endpoints = transform.unweight(np.asarray([[0.] * 10, [1.] * 10]), [20.] * 10)
        np.testing.assert_array_equal(endpoints, [[0.] * 10, [1.] * 10])


if __name__ == '__main__':
    unittest.main()
