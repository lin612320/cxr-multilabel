"""CPU-only tests for evidence binding, no-negative admission, and time reserve."""
import copy
import unittest
from gpt_q_oof_policy import (OOF_CUTOFF, COMPUTE_GUARD, fold_config, oof_gate,
                              require_positive_full, timing_admission, validate_review)


def positive_summary():
    return dict(status='COMPLETE', original_N2_reproduction_exact=True, initialization_and_order_matched=True,
                reports={key: dict(delta=.0002, equal_patient_delta=.0001) for key in
                         ('w02_prior_ls_vs_original', 'w02_prior_ls_vs_control')})


def original(member):
    return dict(fold=0, valid_official=False, h_stop_epoch=6 if member == 'w02' else 4,
                h_patient_power=0., epochs=10, pretrained=True, loss='bce', pos_weight='auto',
                model='convnext_base' if member == 'w02' else 'densenet201', seed=7 if member == 'w02' else 42,
                grouped_batch=member == 'w02', lr=.0001, weight_decay=.0001, norm_mean=.4925987767386652,
                norm_std=.29365948591699464, agg='mean' if member == 'w02' else 'max',
                head_lr_mult=10., batch_size=32)


class PolicyTests(unittest.TestCase):
    def test_full_requires_both_comparators_and_both_patient_deltas(self):
        self.assertEqual(require_positive_full(positive_summary(), 'w02', 'prior_ls'), 'w02_prior_ls')
        for key in ('w02_prior_ls_vs_original', 'w02_prior_ls_vs_control'):
            for field, value in [('delta', 0.), ('delta', -.001), ('equal_patient_delta', -.00001),
                                 ('delta', float('nan')), ('equal_patient_delta', float('inf'))]:
                summary = positive_summary(); summary['reports'][key][field] = value
                with self.assertRaises(AssertionError): require_positive_full(summary, 'w02', 'prior_ls')

    def test_review_binds_exact_complete_full_evidence(self):
        digest = 'a'*64
        review = dict(approve_threefold_confirmation=True, member='w02', variant='prior_ls',
                      full_summary_sha256=digest, full_source_config_checkpoint_audit_passed=True)
        validate_review(review, 'w02', 'prior_ls', digest)
        for changes in ({'full_summary_sha256':'b'*64}, {'member':'g04'},
                        {'approve_threefold_confirmation':False}, {'full_source_config_checkpoint_audit_passed':False}):
            altered = dict(review, **changes)
            with self.assertRaises(AssertionError): validate_review(altered, 'w02', 'prior_ls', digest)

    def test_fold_norm_sampler_and_schedule_remain_historical(self):
        baseline = original('w02'); untouched = copy.deepcopy(baseline)
        cfg = fold_config(baseline, 'w02', 'prior_ls', 0)
        self.assertEqual(baseline, untouched)
        self.assertEqual({k: cfg[k] for k in baseline}, baseline)
        self.assertEqual(set(cfg)-set(baseline), {'q_member','q_variant','q_smoothing','q_deadline'})
        self.assertEqual(cfg['q_smoothing'], .05)

    def test_lion_transforms_only_fixed_lr_wd_and_disallows_cross_member_sweep(self):
        baseline = original('g04'); cfg = fold_config(baseline, 'g04', 'lion', 0)
        self.assertAlmostEqual(cfg['lr']*cfg['weight_decay'], baseline['lr']*baseline['weight_decay'])
        self.assertEqual([k for k in baseline if cfg[k] != baseline[k]], ['lr', 'weight_decay'])
        self.assertEqual(cfg['lr'], baseline['lr']/3)
        self.assertEqual(cfg['weight_decay'], baseline['weight_decay']*3)
        with self.assertRaises(AssertionError): fold_config(original('w02'), 'w02', 'lion', 0)

    def test_time_admission_completes_before_hard_cutoff_and_preserves_deployment(self):
        kwargs = dict(full_minutes=10, fold_steps=[3700,3800,3750], seconds_per_step=.07,
                      history_minutes=[8.,8.2,8.1])
        early = timing_admission(OOF_CUTOFF-60*60, **kwargs)
        self.assertTrue(early['allowed'])
        self.assertLessEqual(early['completion_cutoff_epoch'], COMPUTE_GUARD-45*60)
        self.assertFalse(timing_admission(OOF_CUTOFF-10*60, **kwargs)['allowed'])

    def test_oof_gate_requires_complete_positive_folds_and_patient_ci(self):
        report = dict(delta=.0011, equal_patient_delta=.0001, fold_deltas=[.001,.0012,.0011],
                      bootstrap={'mean_fold_macro_ci95':[.0001,.002]})
        self.assertTrue(oof_gate(report))
        for changes in ({'fold_deltas':[.002,-.0001,.0014]}, {'fold_deltas':[.001,.001]},
                        {'equal_patient_delta':-.00001}, {'bootstrap':{'mean_fold_macro_ci95':[-.0001,.002]}},
                        {'delta':float('nan')}):
            self.assertFalse(oof_gate(dict(report, **changes)))


if __name__ == '__main__':
    unittest.main()
