"""Small mathematical tests for fixed CSV serialization and tied weighted AUC."""
import unittest

import numpy as np

from gpt_q_csv_precision_audit import (WeightedAUC, csv_six_decimal_roundtrip,
                                     paired_report, tie_audit)


def columns(values):
    return np.tile(np.asarray(values, dtype=np.float64)[:, None], (1, 10))


class PrecisionAuditTests(unittest.TestCase):
    def test_real_six_decimal_format_endpoints_and_threshold(self):
        actual = csv_six_decimal_roundtrip(columns([0., .1234564, .1234566, 1.]))
        np.testing.assert_array_equal(actual[:, 0], [0., .123456, .123457, 1.])
        for bad in (float('nan'), float('inf'), -.1, 1.1):
            with self.assertRaises(AssertionError):
                csv_six_decimal_roundtrip(columns([bad]))

    def test_serialization_can_destroy_a_real_positive_negative_order(self):
        y = columns([0, 1])
        before = columns([.1000003, .1000004])
        after = csv_six_decimal_roundtrip(before)
        np.testing.assert_array_equal(WeightedAUC(y, before)([1, 1]), np.ones(10))
        np.testing.assert_array_equal(WeightedAUC(y, after)([1, 1]), np.full(10, .5))
        for row in tie_audit(y, before, after):
            self.assertEqual(row['added_tied_pairs'], 1)
            self.assertEqual(row['added_positive_negative_tied_pairs'], 1)

    def test_weighted_auc_matches_independent_pair_enumeration(self):
        labels = np.asarray([0, 1, 0, 1])
        values = np.asarray([.1, .2, .2, .4])
        weights = np.asarray([.3, 1.2, 2., .5])
        numerator, denominator = 0., 0.
        for positive in np.flatnonzero(labels == 1):
            for negative in np.flatnonzero(labels == 0):
                mass = weights[positive]*weights[negative]
                denominator += mass
                numerator += mass*(float(values[positive] > values[negative]) +
                                   .5*float(values[positive] == values[negative]))
        np.testing.assert_allclose(WeightedAUC(columns(labels), columns(values))(weights),
                                   numerator/denominator, rtol=0, atol=2e-15)

    def test_new_ties_exclude_preexisting_ties(self):
        before = columns([.1000001, .1000001, .1000004, .2])
        rows = tie_audit(columns([0, 1, 1, 0]), before, csv_six_decimal_roundtrip(before))
        for row in rows:
            self.assertEqual(row['before']['tied_unordered_pairs'], 1)
            self.assertEqual(row['after']['tied_unordered_pairs'], 3)
            self.assertEqual(row['added_tied_pairs'], 2)
            self.assertEqual(row['added_positive_negative_tied_pairs'], 1)

    def test_identical_predictions_have_zero_paired_patient_interval(self):
        # Each patient contains both labels so every bootstrap draw is valid.
        y = columns([0, 1, 0, 1])
        p = columns([.1, .9, .2, .8])
        report = paired_report(y, p, p, np.asarray(['a', 'a', 'b', 'b']), replicates=100)
        self.assertEqual(report['delta'], 0.)
        self.assertEqual(report['equal_patient_delta'], 0.)
        self.assertEqual(report['bootstrap']['valid'], 100)
        self.assertEqual(report['bootstrap']['macro_ci95'], [0., 0.])


if __name__ == '__main__':
    unittest.main()
