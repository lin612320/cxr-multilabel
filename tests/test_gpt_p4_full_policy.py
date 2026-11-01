import ast
import json
import unittest
from pathlib import Path
import yaml
from gpt_p4_full_policy import (RECIPE, O1_SUMMARY_SHA, full_config, oof_gate,
                                check_review, production_gate)

R = Path(__file__).resolve().parents[1]


class PolicyTests(unittest.TestCase):
    def evidence(self):
        return dict(full_baseline_exact=True, p1_identity_member_exact=True, review_ready=True,
                    report=dict(delta=.002, fold_deltas=[.001, .002, .003],
                                equal_patient_delta=.001,
                                bootstrap=dict(mean_fold_macro_ci95=[.0002, .003])))

    def test_incomplete_or_weak_oof_rejected(self):
        self.assertTrue(oof_gate(self.evidence()))
        for key, value in [('delta', .0009), ('fold_deltas', [.002, .003]),
                           ('fold_deltas', [-.001, .002, .003]),
                           ('equal_patient_delta', -.0001),
                           ('bootstrap', dict(mean_fold_macro_ci95=[-.0001, .003]))]:
            s = self.evidence(); s['report'][key] = value
            self.assertFalse(oof_gate(s))
        s = self.evidence(); s['full_baseline_exact'] = False
        self.assertFalse(oof_gate(s))

    def test_review_binds_recipe_both_evidence_hashes_and_folds(self):
        r = dict(summary_sha256='current', recipe=RECIPE,
                 approve_fixed_recipe_full30344=True, audited_complete_folds=[0, 1, 2],
                 source_init_order_patient_hash_audit_passed=True,
                 o1_control_summary_sha256=O1_SUMMARY_SHA)
        check_review(self.evidence(), 'current', r)
        for k, v in [('summary_sha256', 'stale'), ('recipe', 'O4'),
                     ('approve_fixed_recipe_full30344', False), ('audited_complete_folds', [0, 1]),
                     ('source_init_order_patient_hash_audit_passed', False),
                     ('o1_control_summary_sha256', 'unverified')]:
            bad = dict(r); bad[k] = v
            with self.assertRaises(AssertionError):check_review(self.evidence(), 'current', bad)

    def test_negative_full_or_failed_reproduction_blocks_candidate(self):
        a = dict(delta=.0015, equal_patient_delta=.001,
                 bootstrap=dict(macro_ci95=[.0001, .003]))
        self.assertTrue(production_gate(a, a, True))
        self.assertFalse(production_gate(a, a, False))
        for bad in [dict(a, delta=-.0001), dict(a, equal_patient_delta=-.0001),
                    dict(a, bootstrap=dict(macro_ci95=[-.001, .002]))]:
            self.assertFalse(production_gate(bad, a, True))
            self.assertFalse(production_gate(a, bad, True))

    def test_config_roundtrip_cli_and_no_o4_training(self):
        p = R/'tests/gpt_p4_full_configs/k04_full.json'; cfg = json.loads(p.read_text())
        base = {k:v for k,v in cfg.items() if k not in
                ['h_stop_epoch', 'h_patient_power', 'save_all_epochs', 'p4_recipe']}
        self.assertEqual(cfg, full_config(base)); self.assertEqual(cfg, yaml.safe_load(p.read_text()))
        code = (R/'tests/gpt_p4_full_run.py').read_text()
        values = [n.value for n in ast.walk(ast.parse(code))
                  if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        for v in ['--data-split', '--data-dir', '--cache-dir', 'tests/gpt_p4_full_train.py']:
            self.assertIn(v, values)
        self.assertNotIn('tests/gpt_o4_full_train.py', values)
        self.assertIn("OUT = B/'adaptive_clipping_full'", code)
        trainer = (R/'tests/gpt_p4_full_train.py').read_text()
        self.assertIn('O.adapted_source()', trainer)
        self.assertNotIn('init_from=', trainer)


if __name__ == '__main__':unittest.main()
