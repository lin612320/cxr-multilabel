"""Boundary tests for the actual fixed sequence, eligibility, and timing guard."""
import copy
import unittest
from gpt_q4_oof_policy import (RECIPE, OOF_RECIPE, OOF_CUTOFF, RUNS, fold_config,
                              require_positive_full, validate_review, timing_admission, expected_attempts)


def native(f=0):
    return dict(fold=f, valid_official=False, model='convnext_base', seed=7, pretrained=True,
                epochs=10, h_stop_epoch=6, h_patient_power=0., batch_size=32, size=320,
                loss='bce', pos_weight='auto', grouped_batch=True, hflip=.5, agg='mean',
                lr=.0001, head_lr_mult=10., weight_decay=.0001, warmup_epochs=1, amp=True,
                save_all_epochs=True, norm_mean=.4926, norm_std=.2936)


def full():
    return dict(status='COMPLETE', recipe=RECIPE, original_and_control_reproduced_exact=True,
                initialization_and_order_matched=True, eligible_for_oof_review=True,
                reports={k: dict(delta=.0001, equal_patient_delta=0.)
                         for k in ('candidate_vs_original', 'candidate_vs_control')})


class PolicyTests(unittest.TestCase):
    def test_fixed_four_runs_and_native_preserved(self):
        self.assertEqual(RUNS, ((0, 0.), (0, .2), (1, .2), (2, .2)))
        for f, p in RUNS:
            base = native(f); out = fold_config(base, f, p)
            self.assertEqual({k: out[k] for k in base}, base)
            self.assertEqual(out['q4_oof_role'], 'identity_f0' if p == 0 else 'candidate')

    def test_identity_cannot_move_to_other_fold(self):
        for f in (1, 2):
            with self.assertRaises(AssertionError): fold_config(native(f), f, 0.)

    def test_no_strength_search(self):
        for p in (.1, .5, float('nan'), True):
            with self.assertRaises(AssertionError): fold_config(native(), 0, p)

    def test_native_training_contract(self):
        for key, value in [('valid_official', True), ('h_stop_epoch', 7), ('seed', 42),
                           ('hflip', 0.), ('epochs', 6), ('lr', .0002)]:
            b = native(); b[key] = value
            with self.assertRaises(AssertionError): fold_config(b, 0, .2)

    def test_both_full_comparators_must_pass(self):
        self.assertTrue(require_positive_full(full()))
        for key in ('candidate_vs_original', 'candidate_vs_control'):
            for field, value in [('delta', 0.), ('delta', -.1), ('equal_patient_delta', -.000001), ('delta', float('nan'))]:
                s = full(); s['reports'][key][field] = value
                with self.assertRaises(AssertionError): require_positive_full(s)

    def test_reproduction_and_review_sha_bound(self):
        review = dict(approve_four_run_confirmation=True, recipe=OOF_RECIPE, full_summary_sha256='a'*64,
                      full_source_config_checkpoint_audit_passed=True, historical_control_limitation_acknowledged=True)
        self.assertTrue(validate_review(review, 'a'*64, full()))
        with self.assertRaises(AssertionError): validate_review(review, 'b'*64, full())
        s = full(); s['original_and_control_reproduced_exact'] = False
        with self.assertRaises(AssertionError): validate_review(review, 'a'*64, s)
        review['historical_control_limitation_acknowledged'] = False
        with self.assertRaises(AssertionError): validate_review(review, 'a'*64, full())

    def test_measured_four_run_timing_and_cutoff(self):
        history = [8.331235937, 8.363755643, 8.370249057]
        result = timing_admission(OOF_CUTOFF-80*60, 10.64, history, .05, [3800, 3900, 3850])
        self.assertTrue(result['allowed'])
        self.assertGreaterEqual(result['estimated_minutes'], (sum(history)+history[0])*1.15+5)
        self.assertFalse(timing_admission(OOF_CUTOFF-result['estimated_minutes']*60,
                                         10.64, history, .05, [3800, 3900, 3850])['allowed'])
        self.assertFalse(timing_admission(OOF_CUTOFF-50*60, 10.64, history, .3,
                                         [3800, 3900, 3850])['allowed'])

    def test_actual_grouped_attempts_not_full_constant(self):
        ref = dict(member='w02_convnextbase_full_e10_grouped_hflip_s7', fold=0,
                   train_images=20022, production_epoch=6, schedule_epochs=10)
        schedule = dict(member=ref['member'], fold=0, images=20022, stop_epoch=6,
                        actual_batches_per_epoch=[641, 642, 641, 642, 641, 642])
        self.assertEqual(expected_attempts(schedule, ref, 0), 3849)
        schedule['images'] = 30344
        with self.assertRaises(AssertionError): expected_attempts(schedule, ref, 0)


if __name__ == '__main__':
    unittest.main()
