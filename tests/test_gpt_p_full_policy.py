import ast
import copy
import json
import unittest
from pathlib import Path
import yaml
from gpt_p_full_policy import full_config, check_review, oof_gate, production_gate, RECIPE, RUNS

R = Path(__file__).resolve().parents[1]


class PolicyTests(unittest.TestCase):
    def evidence(self):
        a = dict(delta=.002, fold_deltas=[.001, .002, .003], equal_patient_delta=.001,
                 bootstrap=dict(mean_fold_macro_ci95=[.0002, .003]))
        return dict(full_baseline_exact=True, review_ready=True,
                    reports={'manifold_vs_H': a, 'manifold_vs_identity': copy.deepcopy(a)})

    def test_oof_rejects_negative_partial_or_unreproduced(self):
        self.assertTrue(oof_gate(self.evidence()))
        for arm, key, value in [('manifold_vs_identity', 'delta', -.0001),
                                ('manifold_vs_H', 'fold_deltas', [.001, .002]),
                                ('manifold_vs_H', 'fold_deltas', [-.001, .002, .003])]:
            s = self.evidence();s['reports'][arm][key] = value;self.assertFalse(oof_gate(s))
        s = self.evidence();s['full_baseline_exact'] = False;self.assertFalse(oof_gate(s))

    def test_review_binds_sha_recipe_and_all_six_runs(self):
        v = dict(summary_sha256='correct', recipe=RECIPE, approve_fixed_recipe_full30344=True,
                 audited_complete_runs=RUNS, source_init_order_patient_hash_audit_passed=True)
        check_review(self.evidence(), 'correct', v)
        for key, value in [('summary_sha256', 'stale'), ('recipe', 'old_O4'),
                           ('approve_fixed_recipe_full30344', False), ('audited_complete_runs', []),
                           ('source_init_order_patient_hash_audit_passed', False)]:
            bad = dict(v);bad[key] = value
            with self.assertRaises(AssertionError):check_review(self.evidence(), 'correct', bad)

    def test_production_requires_original_and_matched_control(self):
        r = dict(delta=.0015, equal_patient_delta=.0001, bootstrap=dict(macro_ci95=[.0001, .003]))
        self.assertTrue(production_gate(r, r))
        self.assertFalse(production_gate(dict(r, delta=.0009), r))
        self.assertFalse(production_gate(r, dict(r, bootstrap=dict(macro_ci95=[-.0001, .003]))))

    def test_full_config_cli_and_fail_closed_baseline(self):
        a = json.loads((R/'tests/gpt_p_full_configs/identity.json').read_text())
        base = {k:v for k,v in a.items() if k not in ['h_stop_epoch','h_patient_power','save_all_epochs','p_recipe','p_mix']}
        for arm, enabled in [('identity', False), ('manifold', True)]:
            p = R/f'tests/gpt_p_full_configs/{arm}.json';v = json.loads(p.read_text())
            self.assertEqual(v, yaml.safe_load(p.read_text()));self.assertEqual(v, full_config(base, enabled))
        source = (R/'tests/gpt_p_full_run.py').read_text();tree = ast.parse(source)
        values = [x.value for x in ast.walk(tree) if isinstance(x, ast.Constant) and isinstance(x.value, str)]
        for value in ['--data-split','--data-dir','--cache-dir','tests/gpt_p_full_train.py']:self.assertIn(value, values)
        self.assertIn('np.testing.assert_array_equal(probs,old[n])', source)


if __name__ == '__main__':unittest.main()
