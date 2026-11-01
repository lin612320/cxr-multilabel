"""Pure policy/source-transform tests; deliberately no torch import or GPU."""
import ast
import copy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from gpt_q_runtime_delivery_policy import (
    EXTRACTED_NAMES, PROBE_FILES, PROBE_SHA, backend_source, checked, check_review,
    fastest_eligible, patch_predict, require_hash, require_time, sha,
)


def evidence():
    exact = {'exact': True}
    summary = dict(status='COMPLETE', minimum_speed_improvement_fraction=.05,
                   rng_unchanged={'cpu': True, 'cuda': True}, online_score_claim=False, deployed=False,
                   test_accessed=False, benchmark_source_split='official_valid', official_timing_sample=False,
                   T4_compliance_proven=False, require_separate_candidate_runtime_validation=True,
                   all_measured_output_files_exact=True,
                   numerical_eligible_modes=['deferred_d2h', 'cuda_graph'], exact_modes=['deferred_d2h', 'cuda_graph'],
                   benchmark_exact_modes=['deferred_d2h', 'cuda_graph'], eligible_runtime_modes=['deferred_d2h', 'cuda_graph'],
                   graph_capture={'status': 'CAPTURED'})
    comparison = dict(all_exact=True, raw_valid_csv_byte_identical=True,
                      image_member_logits=exact, image_member_probabilities=exact,
                      study_member_probabilities=exact, complete_fusion=exact)
    audit = dict(reference_exact=True, test_accessed=False, reference_member_checks={'a': exact},
                 images=1422, studies=859, patients=228, batch_size=1,
                 comparisons={k: copy.deepcopy(comparison) for k in ('deferred_d2h', 'cuda_graph')})
    def arm(ms):
        return dict(mean_ms=ms, bitwise_vs_original=[dict(exact=True) for _ in range(3)],
                    rounds_ms=[[ms] * 100 for _ in range(3)])
    latency = dict(samples=100, rounds=3, warmup_images=5, batch_size=1, test_accessed=False,
                   benchmark_source_split='official_valid', official_timing_sample=False, T4_compliance_proven=False,
                   arms={'original': arm(120), 'deferred_d2h': arm(100), 'cuda_graph': arm(80)},
                   final_prediction_files_byte_identical={'original': True, 'deferred_d2h': True, 'cuda_graph': True})
    return summary, audit, latency


class PolicyTests(unittest.TestCase):
    def test_fastest_and_tie_break(self):
        s, a, t = evidence()
        self.assertEqual(fastest_eligible(s, a, t), 'cuda_graph')
        t['arms']['cuda_graph']['mean_ms'] = 100
        t['arms']['cuda_graph']['rounds_ms'] = [[100] * 100 for _ in range(3)]
        self.assertEqual(fastest_eligible(s, a, t), 'cuda_graph')

    def test_reject_forged_eligibility_or_insufficient_speed(self):
        s, a, t = evidence()
        s['eligible_runtime_modes'] = ['deferred_d2h']
        with self.assertRaises(AssertionError):
            fastest_eligible(s, a, t)

    def test_ineligible_other_mode_does_not_silently_select_it(self):
        s, a, t = evidence()
        t['final_prediction_files_byte_identical']['cuda_graph'] = False
        s['all_measured_output_files_exact'] = False
        s['benchmark_exact_modes'] = s['numerical_eligible_modes'] = s['eligible_runtime_modes'] = ['deferred_d2h']
        self.assertEqual(fastest_eligible(s, a, t), 'deferred_d2h')
        s, a, t = evidence()
        t['arms']['deferred_d2h']['mean_ms'] = 114
        t['arms']['cuda_graph']['mean_ms'] = 114
        t['arms']['deferred_d2h']['rounds_ms'] = [[114] * 100 for _ in range(3)]
        t['arms']['cuda_graph']['rounds_ms'] = [[114] * 100 for _ in range(3)]
        s['eligible_runtime_modes'] = []
        with self.assertRaises(AssertionError):
            fastest_eligible(s, a, t)

    def test_no_numeric_or_file_or_rng_exception(self):
        for change in ('logits', 'timing', 'file', 'rng', 'test', 'capture'):
            s, a, t = evidence()
            if change == 'logits':
                a['comparisons']['cuda_graph']['image_member_logits']['exact'] = False
            elif change == 'timing':
                t['arms']['cuda_graph']['bitwise_vs_original'][2]['exact'] = False
            elif change == 'file':
                t['final_prediction_files_byte_identical']['cuda_graph'] = False
            elif change == 'rng':
                s['rng_unchanged']['cuda'] = False
            elif change == 'test':
                t['test_accessed'] = True
            else:
                s['graph_capture']['status'] = 'CAPTURE_FAILED'
            with self.subTest(change=change), self.assertRaises(AssertionError):
                fastest_eligible(s, a, t)

    def test_explicit_review_and_two_ordered_parents(self):
        r = dict(schema='round_q_same_predictions_runtime_review_v1', approve_same_predictions_runtime_variant=True,
                 probe_source_numerical_latency_hash_audit_passed=True, parent_two_packages_and_csvs_audited=True,
                 acknowledge_T4_not_proven=True, acknowledge_same_predictions_not_additional_accuracy_candidate=True,
                 selected_mode='cuda_graph', probe_files_sha256=dict.fromkeys(PROBE_FILES, 'a' * 64),
                 audited_parent_candidates=['q_a', 'q_b'], parents={'q_a': {}, 'q_b': {}})
        check_review(r, 'cuda_graph', ['q_a', 'q_b'])
        for key in ('approve_same_predictions_runtime_variant', 'parent_two_packages_and_csvs_audited'):
            broken = copy.deepcopy(r); broken[key] = False
            with self.assertRaises(AssertionError):
                check_review(broken, 'cuda_graph', ['q_a', 'q_b'])
        with self.assertRaises(AssertionError):
            check_review(r, 'deferred_d2h', ['q_a', 'q_b'])
        with self.assertRaises(AssertionError):
            check_review(r, 'cuda_graph', ['q_b', 'q_a'])

    def test_guard_preserves_packing_time(self):
        require_time(1000, 1600, 599)
        with self.assertRaises(AssertionError):
            require_time(1000, 1600, 600)
        with self.assertRaises(AssertionError):
            require_time(1000, 1600, float('nan'))

    def test_path_and_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'proof.json'; p.write_text('{}', encoding='utf-8')
            self.assertEqual(checked(d, 'proof.json'), p.resolve())
            require_hash(p, sha(p))
            with self.assertRaises(AssertionError):
                checked(d, '../escape')
            with self.assertRaises(AssertionError):
                require_hash(p, 'a' * 64)

    def test_exact_probe_extraction_and_minimal_predict_patch(self):
        probe = Path(__file__).with_name('gpt_q_runtime_probe.py')
        require_hash(probe, PROBE_SHA)
        source = probe.read_text(encoding='utf-8')
        original_nodes = {x.name: ast.dump(x, include_attributes=False) for x in ast.parse(source).body
                          if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in EXTRACTED_NAMES}
        for mode in ('deferred_d2h', 'cuda_graph'):
            generated = backend_source(source, mode)
            generated_nodes = {x.name: ast.dump(x, include_attributes=False) for x in ast.parse(generated).body
                               if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in EXTRACTED_NAMES}
            self.assertEqual(original_nodes, generated_nodes)
            compile(generated, '<portable_backend>', 'exec')
        predict = ('import torch\ndef preprocess(x): return x + 1\n@torch.no_grad()\n'
                   'def infer_shared(nets,gray,cfg):\n    return 1\n'
                   'def main(): return preprocess(9)\n')
        new = patch_predict(predict)
        self.assertIn('return _q_runtime_backend.infer_shared(nets,gray,cfg)', new)
        self.assertIn('def main(): return preprocess(9)', new)
        compile(new, '<predict>', 'exec')

    def test_backend_rebinds_per_candidate_and_does_not_fallback(self):
        source = Path(__file__).with_name('gpt_q_runtime_probe.py').read_text(encoding='utf-8')
        class DummyNet:
            training = False
            def modules(self): return [self]
        class DummyGray:
            shape = (1, 320, 320)
        calls = []
        class FakeGraph:
            def __init__(self, torch, nets, cfg, gray):
                self.nets, self.cfg = nets, cfg
                calls.append(tuple(nets))
            def __call__(self, gray, diagnostics=False): return list(range(7))
        cfg = dict(members=[{'kind': 'standard'}] * 7, batch_size=1, fusion='probability',
                   norm={'mean': .492905, 'std': .293502})
        with patch.dict(sys.modules, {'torch': types.ModuleType('torch')}):
            ns = {}; exec(backend_source(source, 'cuda_graph'), ns)
        ns['GraphD2H'] = FakeGraph
        first, second = [DummyNet() for _ in range(7)], [DummyNet() for _ in range(7)]
        self.assertEqual(ns['infer_shared'](first, DummyGray(), cfg), list(range(7)))
        ns['infer_shared'](first, DummyGray(), cfg)
        self.assertEqual(len(calls), 1)
        ns['infer_shared'](second, DummyGray(), cfg)
        self.assertEqual(len(calls), 2)
        ns['release']()
        def fail(*args): raise RuntimeError('capture failed')
        ns['GraphD2H'] = fail
        with self.assertRaisesRegex(RuntimeError, 'capture failed'):
            ns['infer_shared'](first, DummyGray(), cfg)


if __name__ == '__main__':
    unittest.main()
