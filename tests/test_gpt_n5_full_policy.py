import copy
import unittest
from gpt_n5_full_policy import check_evidence, full_config


def fixture():
    review = dict(approve_fixed_recipe_full30344=True,
                  recipe='k04_l2sp_lambda0.01_epoch7', summary_sha256='abc',
                  audited_complete_folds=[0, 1, 2],
                  source_init_order_patient_hash_audit_passed=True)
    report = dict(delta=.002, fold_deltas=[.001, .002, .003],
                  bootstrap=dict(mean_fold_macro_ci95=[.0005, .0035]),
                  equal_patient_delta=.001)
    summary = dict(full_baseline_exact=True, completed_members=['k04'],
                   review_ready=['k04'], reports=dict(k04=report))
    return review, summary


class Policy(unittest.TestCase):
    def test_rejects_stale_or_unapproved_evidence(self):
        r, s = fixture()
        check_evidence(r, s, 'abc', 'abc')
        for key, value in [('approve_fixed_recipe_full30344', False),
                           ('summary_sha256', 'stale'),
                           ('audited_complete_folds', [0, 1]),
                           ('source_init_order_patient_hash_audit_passed', False)]:
            q = dict(r); q[key] = value
            with self.assertRaises(AssertionError): check_evidence(q, s, 'abc', 'abc')
        with self.assertRaises(AssertionError): check_evidence(r, s, 'abc', 'old')

    def test_rejects_partial_or_unreproduced_fusion(self):
        r, s = fixture()
        for key, value in [('full_baseline_exact', False), ('completed_members', []),
                           ('review_ready', [])]:
            q = dict(s); q[key] = value
            with self.assertRaises(AssertionError): check_evidence(r, q, 'abc', 'abc')

    def test_rejects_weak_or_inconsistent_gain(self):
        r, s = fixture()
        for key, value in [('delta', .0009), ('fold_deltas', [.004, -.0001, .002]),
                           ('bootstrap', dict(mean_fold_macro_ci95=[0, .004])),
                           ('equal_patient_delta', -.0001)]:
            q = copy.deepcopy(s); q['reports']['k04'][key] = value
            with self.assertRaises(AssertionError): check_evidence(r, q, 'abc', 'abc')

    def test_preserves_original_config_and_only_fixed_additions(self):
        original = dict(model='convnext_small', pretrained=True, valid_official=True,
                        fold=0, epochs=25, seed=42, loss='bce', pos_weight='auto',
                        lr=.0001, weight_decay=.0001, batch_size=32)
        before = dict(original); c = full_config(original)
        self.assertEqual(original, before)
        self.assertEqual({k: v for k, v in c.items() if k in original}, original)
        self.assertEqual(set(c)-set(original),
                         {'h_stop_epoch', 'h_patient_power', 'save_all_epochs', 'n5_lambda'})
        self.assertEqual((c['h_stop_epoch'], c['n5_lambda']), (7, .01))
        with self.assertRaises(AssertionError): full_config(dict(original, init_from='oof.pth'))


if __name__ == '__main__': unittest.main()
