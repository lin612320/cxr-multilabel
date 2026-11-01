"""Pure admission boundaries and forbidden recipe changes; no Torch needed."""
from copy import deepcopy
from datetime import datetime
import unittest
from gpt_q4_policy import (CONTROL_CONFIG, full_config, validate_config,
                           evidence_grade, oof_admissible, timing_admission)


def report(delta=.001, eq=0, ci=(-.001, .002)):
    return dict(delta=delta, equal_patient_delta=eq, bootstrap={'macro_ci95': list(ci)})


class Q4PolicyTests(unittest.TestCase):
    def test_full_config_preserves_control_and_only_registered_delta(self):
        original = deepcopy(CONTROL_CONFIG)
        result = full_config(original)
        self.assertEqual(original, CONTROL_CONFIG)
        self.assertTrue(validate_config(result))
        self.assertEqual({k for k in result if result.get(k) != original.get(k)},
                         {'q4_recipe', 'q4_dropout', 'q4_private_seed', 'q_deadline'})

    def test_no_smoothing_optimizer_layer_probability_or_deadline_scan(self):
        for key, value in [('q_variant', 'prior_ls'), ('q_smoothing', .05), ('lr', 2e-4),
                           ('q4_dropout', .1), ('q4_private_seed', 42), ('h_stop_epoch', 7),
                           ('q_deadline', '2026-11-01T19:35:00+08:00'), ('q4_layer', 'features.5')]:
            cfg = full_config(CONTROL_CONFIG); cfg[key] = value
            with self.subTest(key=key), self.assertRaises(AssertionError): validate_config(cfg)

    def test_two_full_comparisons_and_equal_patient_gate(self):
        self.assertTrue(oof_admissible(report(), report()))
        for neg in [report(delta=0), report(delta=-.001), report(eq=-1e-15)]:
            self.assertFalse(oof_admissible(neg, report()))
            self.assertFalse(oof_admissible(report(), neg))
        self.assertEqual(evidence_grade(report(), report()), 'POSITIVE_EXPLORATORY')
        self.assertEqual(evidence_grade(report(ci=(.0001,.002)), report(ci=(.0002,.002))),
                         'STRONG_EXPLORATORY')
        self.assertEqual(evidence_grade(report(delta=.000999999,ci=(.0001,.002)),
                                        report(ci=(.0002,.002))), 'POSITIVE_EXPLORATORY')
        self.assertTrue(oof_admissible(report(delta=.000999999), report()))

    def test_nonfinite_or_invalid_interval_fails(self):
        for bad in [report(delta=float('nan')), report(eq=float('inf')), report(ci=(.2,.1))]:
            with self.assertRaises(AssertionError): evidence_grade(bad, report())

    def test_timing_measured_margin_with_two_deadlines(self):
        now = datetime.fromisoformat('2026-11-01T17:05:00+08:00').timestamp()
        good = timing_admission(now, .1)
        self.assertTrue(good['admitted'])
        self.assertAlmostEqual(good['estimated_minutes'], 5777*.1*1.35/60+3)
        late = datetime.fromisoformat('2026-11-01T18:14:00+08:00').timestamp()
        self.assertFalse(timing_admission(late,.1)['admitted'])
        self.assertFalse(timing_admission(now,10)['admitted'])

    def test_cannot_relax_runtime_or_reserve(self):
        now = datetime.fromisoformat('2026-11-01T17:05:00+08:00').timestamp()
        for kwargs in [dict(slow_s=0), dict(slow_s=float('nan')), dict(slow_s=.1,attempts=5700),
                       dict(slow_s=.1,reserve_minutes=30),
                       dict(slow_s=.1,deadline='2026-11-01T19:00:00+08:00')]:
            with self.assertRaises(AssertionError): timing_admission(now,**kwargs)


if __name__ == '__main__': unittest.main()
