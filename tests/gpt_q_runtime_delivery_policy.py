"""Standard-library-only gates for an immutable, same-predictions runtime fork."""
import ast
import hashlib
import math
from pathlib import Path

PROBE_SHA = '89311517eaabb26fe0a7e062f34ff1ec3d8a82dcc3d26ea46051f760d88eb4e9'
LOCKED_DELIVERY_SHA = 'fb09e7e4180acc11ab38ad4086199331878422c6226fb729a7504ea83f7c6fc1'
RUNTIME_SHA = {
    'predict.py': '6da3ef423c9027f38244de3540ac5cbaef727729a4813c857e77df2177b46b7f',
    'model.py': '9adfddabeed7a28b8c15b37f372a175b016b0dd3866c9962f53e0c02279a9b6c',
    'utils.py': '3d376f2e05760d8f79dc2e654ae82dcf2e41acd949adcb02fba18b66e218ae82',
    'cost.py': '006b059c798c5da6c57a42685d1ea9bb21126dd15203db31e8a845ed758426b8',
    'requirements.txt': 'f7280eebdb6518b7827b50711d893b893af351f03db0703fdab9e232e54d990a',
}
PROBE_FILES = {
    'SUMMARY.json', 'FINISHED.json', 'SOURCE_MANIFEST.json', 'NUMERICAL_AUDIT.json',
    'LATENCY.json', 'BENCHMARK_INPUTS.json', 'GRAPH_CAPTURE.json', 'ENVIRONMENT.json',
    'EFFECTIVE_CONFIG.json', 'SOURCE_CONFIG.json',
}
MODES = ('deferred_d2h', 'cuda_graph')
EXTRACTED_NAMES = ('normalized_cpu', 'forward_gpu', 'DeferredD2H', 'GraphD2H')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def checked(root, name):
    root = Path(root).resolve()
    p = (root / name).resolve()
    assert p != root and p.is_relative_to(root), name
    return p


def require_hash(path, digest):
    assert isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
    actual = sha(path)
    assert actual == digest, (str(path), actual, digest)
    return actual


def fastest_eligible(summary, audit, latency):
    assert summary['status'] == 'COMPLETE'
    assert summary['minimum_speed_improvement_fraction'] == .05
    assert summary['rng_unchanged'] == {'cpu': True, 'cuda': True}
    assert summary['online_score_claim'] is False and summary['deployed'] is False
    assert summary['test_accessed'] is False and summary['benchmark_source_split'] == 'official_valid'
    assert summary['official_timing_sample'] is False and summary['T4_compliance_proven'] is False
    assert summary['require_separate_candidate_runtime_validation'] is True
    assert audit['reference_exact'] is True and audit['test_accessed'] is False
    assert all(x['exact'] is True for x in audit['reference_member_checks'].values())
    assert audit['reference_member_checks'] and audit['images'] == 1422 and audit['studies'] == 859
    assert audit['patients'] == 228 and audit['batch_size'] == 1
    assert latency['samples'] == 100 and latency['rounds'] == 3 and latency['warmup_images'] == 5
    assert latency['batch_size'] == 1 and latency['test_accessed'] is False
    assert latency['benchmark_source_split'] == 'official_valid' and latency['official_timing_sample'] is False
    assert latency['T4_compliance_proven'] is False
    for arm in latency['arms'].values():
        assert len(arm['rounds_ms']) == 3 and all(len(row) == 100 for row in arm['rounds_ms'])
        samples = [value for row in arm['rounds_ms'] for value in row]
        assert all(math.isfinite(value) and value > 0 for value in samples)
        assert math.isclose(arm['mean_ms'], math.fsum(samples) / 300, rel_tol=1e-12, abs_tol=1e-9)
    assert summary['all_measured_output_files_exact'] == all(latency['final_prediction_files_byte_identical'].values())
    exact_modes = [name for name, rec in audit['comparisons'].items() if rec['all_exact']]
    assert set(audit['comparisons']).issubset(MODES)
    assert sorted(exact_modes) == sorted(summary['exact_modes'])
    benchmark_exact = [name for name in exact_modes
                       if all(x['exact'] for x in latency['arms'][name]['bitwise_vs_original'])
                       and latency['final_prediction_files_byte_identical'][name]]
    assert sorted(benchmark_exact) == sorted(summary['benchmark_exact_modes'])
    assert sorted(benchmark_exact) == sorted(summary['numerical_eligible_modes'])
    base = latency['arms']['original']['mean_ms']
    assert math.isfinite(base) and base > 0
    calculated = []
    for mode in summary['numerical_eligible_modes']:
        assert mode in MODES and mode in summary['exact_modes'] and mode in summary['benchmark_exact_modes']
        rec = audit['comparisons'][mode]
        assert rec['all_exact'] is True and rec['raw_valid_csv_byte_identical'] is True
        assert all(rec[k]['exact'] is True for k in ('image_member_logits', 'image_member_probabilities',
                                                   'study_member_probabilities', 'complete_fusion'))
        arm = latency['arms'][mode]
        assert len(arm['bitwise_vs_original']) == 3 and all(x['exact'] is True for x in arm['bitwise_vs_original'])
        assert len(arm['rounds_ms']) == 3 and all(len(x) == 100 for x in arm['rounds_ms'])
        assert latency['final_prediction_files_byte_identical'][mode] is True
        assert math.isfinite(arm['mean_ms']) and arm['mean_ms'] > 0
        if arm['mean_ms'] < base * .95:
            calculated.append(mode)
    assert len(calculated) == len(set(calculated))
    assert sorted(calculated) == sorted(summary['eligible_runtime_modes'])
    assert calculated, 'No eligible runtime; preserve both original parent packages'
    selected = min(calculated, key=lambda name: (latency['arms'][name]['mean_ms'], name))
    if selected == 'cuda_graph':
        assert summary['graph_capture']['status'] == 'CAPTURED'
    return selected


def check_review(review, chosen, slugs):
    assert review['schema'] == 'round_q_same_predictions_runtime_review_v1'
    assert review['approve_same_predictions_runtime_variant'] is True
    assert review['probe_source_numerical_latency_hash_audit_passed'] is True
    assert review['parent_two_packages_and_csvs_audited'] is True
    assert review['acknowledge_T4_not_proven'] is True
    assert review['acknowledge_same_predictions_not_additional_accuracy_candidate'] is True
    assert review['selected_mode'] == chosen
    assert set(review['probe_files_sha256']) == PROBE_FILES
    assert review['audited_parent_candidates'] == slugs and len(slugs) == len(set(slugs)) == 2
    assert set(review['parents']) == set(slugs)


def require_time(now, gpu_deadline, needed_seconds):
    assert needed_seconds >= 0 and math.isfinite(needed_seconds)
    assert now + needed_seconds < gpu_deadline, 'Insufficient time before GPU guard; preserve ten-minute packing reserve'


def backend_source(probe_source, mode):
    assert mode in MODES
    tree = ast.parse(probe_source)
    nodes = {x.name: x for x in tree.body if isinstance(x, (ast.FunctionDef, ast.ClassDef))}
    extracted = '\n\n'.join(ast.get_source_segment(probe_source, nodes[name]) for name in EXTRACTED_NAMES)
    text = ('"""Fixed inference-only runtime; exact operators extracted from audited probe ' + PROBE_SHA + '."""\n'
            'import time\nimport torch\n\nMODE = ' + repr(mode) + '\n\n' + extracted + '\n\n' + '''
_RUNNER = None
_KEY = None

def _runner(nets, gray, cfg):
    global _RUNNER, _KEY
    assert len(nets) == len(cfg['members']) == 7
    assert cfg['batch_size'] == 1 and cfg['fusion'] == 'probability'
    assert tuple(gray.shape) == (1, 320, 320)
    key = (tuple(id(net) for net in nets), id(cfg))
    if key != _KEY:
        assert all(item['kind'] == 'standard' for item in cfg['members'])
        assert all(not module.training for net in nets for module in net.modules())
        assert cfg['norm'] == {'mean': .492905, 'std': .293502}
        # The runner retains nets and cfg, so object IDs cannot be reused while
        # a capture still owns their parameter addresses. Never cross candidates.
        candidate = GraphD2H(torch, nets, cfg, gray) if MODE == 'cuda_graph' else DeferredD2H(torch, nets, cfg)
        _RUNNER, _KEY = candidate, key
    return _RUNNER

def infer_shared(nets, gray, cfg):
    values = _runner(nets, gray, cfg)(gray)
    return [values[i] for i in range(7)]

def diagnostics(nets, gray, cfg):
    return _runner(nets, gray, cfg)(gray, diagnostics=True)

def capture_report():
    assert _RUNNER is not None
    return {'mode': MODE, 'capture_seconds': getattr(_RUNNER, 'capture_seconds', None),
            'no_fallback': True, 'static_shape': [1, 3, 320, 320]}

def release():
    global _RUNNER, _KEY
    _RUNNER = None
    _KEY = None
''')
    ast.parse(text)
    return text


def patch_predict(original):
    tree = ast.parse(original)
    nodes = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'infer_shared']
    assert len(nodes) == 1
    node = nodes[0]
    start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
    lines = original.splitlines(keepends=True)
    replacement = ('import q_runtime_backend as _q_runtime_backend\n\n@torch.no_grad()\n'
                   'def infer_shared(nets,gray,cfg):\n'
                   '    return _q_runtime_backend.infer_shared(nets,gray,cfg)\n')
    modified = ''.join(lines[:start]) + replacement + ''.join(lines[node.end_lineno:])
    newtree = ast.parse(modified)
    def rest(t):
        return [ast.dump(x, include_attributes=False) for x in t.body
                if not (isinstance(x, ast.FunctionDef) and x.name == 'infer_shared')
                and not (isinstance(x, ast.Import) and any(a.name == 'q_runtime_backend' for a in x.names))]
    assert rest(tree) == rest(newtree), 'Only infer_shared and its adapter import may change'
    return modified
