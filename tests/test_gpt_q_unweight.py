"""Pure NumPy checks of the fixed inverse; no data/GPU/validation fitting."""
import unittest

import numpy as np

from gpt_q_unweight_policy import (
    MEMBERS, ORIGINAL_TABLE, assert_member_rank_unchanged, fuse_study_members,
    pos_weight_from_counts, unweight, validate_original_table,
)


def pair_auc(y, p):
    delta = p[y == 1, None] - p[y == 0][None, :]
    return float(np.mean((delta > 0) + .5 * (delta == 0)))


class FixedInverseTests(unittest.TestCase):
    def test_endpoints_identity_and_input_unchanged(self):
        p = np.tile(np.array([0., .1, .5, .9, 1.])[:, None], (1, 10))
        saved = p.copy()
        np.testing.assert_array_equal(unweight(p, np.ones(10)), p)
        q = unweight(p, np.linspace(1., 20., 10))
        np.testing.assert_array_equal(q[[0, -1]], p[[0, -1]])
        np.testing.assert_array_equal(p, saved)
        self.assertEqual(q.dtype, np.float64)

    def test_strict_monotonic_and_ties_include_boundaries(self):
        values = np.array([1., 0., .25, .25, 1., .5, 0., 1e-15,
                           np.nextafter(1., 0.), .99999])
        p = np.tile(values[:, None], (1, 10))
        w = np.linspace(1., 20., 10)
        q = unweight(p, w)
        self.assertTrue(assert_member_rank_unchanged(p, q))
        y = np.array([0, 0, 1, 0, 1, 1, 1, 0, 1, 0])
        for c in range(10):
            self.assertEqual(pair_auc(y, p[:, c]), pair_auc(y, q[:, c]))

    def test_inverse_of_weighted_bce_population_optimum(self):
        true_p = np.tile(np.linspace(.00001, .99999, 101)[:, None], (1, 10))
        w = np.linspace(1., 20., 10)[None, :]
        optimum = w * true_p / (1. - true_p + w * true_p)
        np.testing.assert_allclose(unweight(optimum, w[0]), true_p,
                                   rtol=5e-15, atol=2e-15)

    def test_bad_inputs_fail_without_clipping(self):
        p = np.full((3, 10), .5)
        for value in (-1e-15, 1. + 1e-15, np.nan, np.inf):
            bad = p.copy(); bad[0, 0] = value
            with self.assertRaises(AssertionError):
                unweight(bad, np.ones(10))
        for value in (0., -1., np.nan, np.inf):
            bad_w = np.ones(10); bad_w[0] = value
            with self.assertRaises(AssertionError):
                unweight(p, bad_w)
        with self.assertRaises(AssertionError):
            unweight(p, np.ones((1, 10)))

    def test_numeric_rank_collapse_is_rejected(self):
        p = np.tile(np.array([.5, np.nextafter(.5, 1.)])[:, None], (1, 10))
        q = p.copy(); q[1, 0] = q[0, 0]
        with self.assertRaisesRegex(AssertionError, 'order/tie changed'):
            assert_member_rank_unchanged(p, q)

    def test_exact_train_weight_rounding_and_cap(self):
        counts = [894, 1238, 1265, 2293, 3220, 5590, 5649, 6703, 6637, 12649]
        result = pos_weight_from_counts(30344, counts)
        expected = np.array([20., 20., 20., 12.233318328857422,
            8.423602104187012, 4.428264617919922, 4.371570110321045,
            3.526928186416626, 3.5719451904296875, 1.3989248275756836])
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(pos_weight_from_counts(10, [0] * 10)[0], 10.)
        with self.assertRaises(AssertionError):
            pos_weight_from_counts(10, [10] * 10)

    def test_fixed_table_transform_before_member_fusion(self):
        members = {name: np.full((2, 10), .05 + i * .1)
                   for i, name in enumerate(sorted(MEMBERS.values()))}
        weights = {name: np.full(10, 4.) for name in members}
        base = fuse_study_members(members, ORIGINAL_TABLE)
        candidate = fuse_study_members(members, ORIGINAL_TABLE, weights)
        manual = np.stack([np.mean([unweight(members[name], weights[name])[:, c]
                           for name in ORIGINAL_TABLE[f'c{c + 1}']], axis=0)
                           for c in range(10)], axis=1)
        np.testing.assert_array_equal(candidate, manual)
        self.assertFalse(np.array_equal(candidate, unweight(base, np.full(10, 4.))))
        self.assertEqual(candidate.dtype, np.float64)
        bad = {c: list(row) for c, row in ORIGINAL_TABLE.items()}
        bad['c1'] = bad['c1'][::-1]
        with self.assertRaises(AssertionError):
            validate_original_table(bad)
        with self.assertRaises(AssertionError):
            fuse_study_members(members, ORIGINAL_TABLE, {next(iter(members)): np.ones(10)})


if __name__ == '__main__':
    unittest.main()
