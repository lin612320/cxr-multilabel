"""Meaningful CPU checks: table fidelity, isolation, provenance and release gates."""
import copy
import csv
import tempfile
import unittest
from pathlib import Path

from gpt_q_delivery_policy import (
    TABLE_SHA256, check_complete, check_csv, check_plan, check_review, check_selected_source,
    inside, replacements, weights,
)


class DeliveryPolicyTests(unittest.TestCase):
    def setUp(self):
        self.names = ['g04_a', 'i05_a', 'k01_a', 'k04_a', 'm02_a', 't02_a', 'w02_a']
        self.table = {f'c{i}': self.names[:] for i in range(1, 11)}
        self.table['c1'] = ['k01_a', 't02_a', 'w02_a']
        self.spec = dict(training_key='w02_prior_ls', checkpoint='results/new/epoch.pth', checkpoint_sha256='a' * 64,
                         complete_json='results/new/complete.json', complete_sha256='b' * 64)

    def plan(self):
        return dict(schema='round_q_delivery_v1', table_sha256=TABLE_SHA256,
                    full_screen_summary_sha256='e' * 64, full_screen_source_manifest_sha256='f' * 64,
                    fusion='probability', batch_size=1, norm=dict(mean=.492905, std=.293502),
                    candidates=[dict(slug='q_a', candidate_id='Q_A', rationale='fixed a', evidence_status='exploratory',
                                     replacements={'w02': copy.deepcopy(self.spec)}),
                                dict(slug='q_b', candidate_id='Q_B', rationale='fixed b', evidence_status='exploratory',
                                     replacements={'g04': dict(self.spec, training_key='g04_lion'), 'w02': copy.deepcopy(self.spec)})])

    def test_preserves_original_perclass_support(self):
        matrix = weights(self.table, self.names)
        self.assertEqual([i for i, v in enumerate(matrix[0]) if v], [2, 5, 6])
        self.assertEqual(matrix[0][2], 1 / 3)
        self.assertEqual(check_plan(self.plan(), self.table), self.names)

    def test_no_alias_duplicate_or_eighth_model(self):
        c = self.plan()['candidates'][0]
        c['replacements']['w02_a'] = copy.deepcopy(self.spec)
        with self.assertRaises(AssertionError):
            replacements(c, self.names)
        changed = copy.deepcopy(self.table)
        changed['c1'].append('new_eighth')
        with self.assertRaises(AssertionError):
            weights(changed, self.names + ['new_eighth'])

    def test_config_and_real_hash_required(self):
        p = self.plan()
        p['norm']['mean'] = .5
        with self.assertRaises(AssertionError):
            check_plan(p, self.table)
        p = self.plan()
        p['candidates'][0]['replacements']['w02']['checkpoint_sha256'] = 'TODO'
        with self.assertRaises(AssertionError):
            check_plan(p, self.table)

    def test_full_training_and_optimizer_accounting(self):
        rec = dict(checkpoint_sha256='a' * 64, initial_sha256='c' * 64, order_sha256='d' * 64,
                   protocol=dict(train_images=30344, official_valid_patient_overlap=0),
                   optimizer_audit=dict(attempted_batches=6636, successful_optimizer_calls=6632, amp_skipped_calls=4))
        self.assertEqual(check_complete(rec, 'a' * 64)['successful'], 6632)
        bad = copy.deepcopy(rec)
        bad['protocol']['train_images'] = 20200
        with self.assertRaises(AssertionError):
            check_complete(bad, 'a' * 64)
        bad = copy.deepcopy(rec)
        bad['optimizer_audit']['successful_optimizer_calls'] = 6636
        with self.assertRaises(AssertionError):
            check_complete(bad, 'a' * 64)

    def test_sha_bound_review_not_auc_gate(self):
        review = dict(approve_two_exploratory_csvs=True, plan_sha256='a' * 64,
                      validation_sha256='b' * 64, audited_candidates=['q_a', 'q_b'],
                      raw_baseline_reproduction_passed=True, source_and_full_training_audit_passed=True,
                      acknowledge_repeated_validation_and_no_online_gain_guarantee=True,
                      acknowledge_T4_unverified=True)
        check_review(review, 'a' * 64, 'b' * 64, ['q_a', 'q_b'])
        with self.assertRaises(AssertionError):
            check_review(review, 'a' * 64, 'c' * 64, ['q_a', 'q_b'])

    def selected_fixture(self):
        spec = dict(self.spec, checkpoint='results/gpt_20261101_q/full_screen/w02_prior_ls/epoch_06.pth')
        rec = dict(member='w02_a', short='w02', variant='prior_ls', checkpoint=spec['checkpoint'],
                   checkpoint_sha256='a' * 64, config_sha256='c' * 64,
                   initial_sha256='d' * 64, order_sha256='e' * 64,
                   protocol=dict(train_images=30344, official_valid_patient_overlap=0, q_member='w02',
                                 q_variant='prior_ls', schedule_epochs=10, fixed_stop_epoch=6, seed=7),
                   optimizer_audit=dict(attempted_batches=5777, successful_optimizer_calls=5773, amp_skipped_calls=4))
        summary = dict(status='COMPLETE', original_N2_reproduction_exact=True, initialization_and_order_matched=True,
                       no_test_access=True, no_csv=True,
                       training={'w02_prior_ls': copy.deepcopy(rec), 'w02_control': dict(rec, variant='control'),
                                 'g04_control': {}, 'g04_lion': {}})
        cfg = dict(q_member='w02', q_variant='prior_ls', model='convnext_base', seed=7, epochs=10, h_stop_epoch=6,
                   pretrained=True, valid_official=True, batch_size=32, size=320)
        path = 'tests/gpt_q_configs/w02_prior_ls.json'
        return rec, spec, 'w02_a', summary, {path: 'c' * 64}, cfg, path

    def test_full_screen_binding_rejects_control_or_other_checkpoint(self):
        args = self.selected_fixture()
        self.assertEqual(check_selected_source(*args)['attempted'], 5777)
        bad = list(copy.deepcopy(args))
        bad[0]['variant'] = 'control'
        with self.assertRaises(AssertionError):
            check_selected_source(*bad)
        bad = list(copy.deepcopy(args))
        bad[0]['checkpoint'] = 'old/epoch_06.pth'
        with self.assertRaises(AssertionError):
            check_selected_source(*bad)

    def test_full_screen_binding_rejects_wrong_fixed_endpoint(self):
        args = list(self.selected_fixture())
        args[0]['optimizer_audit']['attempted_batches'] = 6636
        args[3]['training']['w02_prior_ls'] = copy.deepcopy(args[0])
        with self.assertRaises(AssertionError):
            check_selected_source(*args)

    def test_no_path_escape(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(inside(root, 'results/q'), root / 'results/q')
            with self.assertRaises(AssertionError):
                inside(root, '../outside')

    def test_csv_exact_metadata_and_format(self):
        ids = [f'{i:05d}' for i in range(1414)]
        subjects = ['p' + x for x in ids]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'submission.csv'
            with p.open('w', newline='', encoding='utf-8') as f:
                w = csv.writer(f, lineterminator='\r\n')
                w.writerow(['Subject_id', 'Study_id', 'Predict_class', 'Probability'])
                w.writerows((subjects[i], s, c, '.500000') for i, s in enumerate(ids) for c in range(1, 11))
            with self.assertRaises(AssertionError):
                check_csv(p, ids, subjects)
            p.write_bytes(p.read_bytes().replace(b',.500000', b',0.500000'))
            self.assertEqual(check_csv(p, ids, subjects)['rows'], 14140)
            wrong = subjects[:]
            wrong[0] = 'wrong_subject'
            with self.assertRaises(AssertionError):
                check_csv(p, ids, wrong)


if __name__ == '__main__':
    unittest.main()
