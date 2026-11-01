"""Slurm-only numerical/latency probe; never changes a delivery or trains.

Three fixed arms: original portable runtime, deferred single D2H, and one
batch-1 seven-model CUDA Graph. CPU preprocessing, normalization, weights,
autocast FP16, member order and original per-class fusion remain fixed.
Official CUDA Graph constraints: https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs
"""
import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

R = Path(__file__).resolve().parents[1]
HARD_DEADLINE = datetime.fromisoformat('2026-11-01T19:35:00+08:00').timestamp()
DEADLINE = HARD_DEADLINE
TABLE_SHA = '7b8d66cb6bb9e477ae45a2d26d71f2f48e7b77d27bda5cb084789e7b1e8ff58a'
REFERENCE_SHA = 'de54c445dc7f72e7eab667b6919fff5098d61bc7538472c85cc25b41f2ef17c9'
RUNTIME_SHA = {
    'predict.py': '6da3ef423c9027f38244de3540ac5cbaef727729a4813c857e77df2177b46b7f',
    'model.py': '9adfddabeed7a28b8c15b37f372a175b016b0dd3866c9962f53e0c02279a9b6c',
    'utils.py': '3d376f2e05760d8f79dc2e654ae82dcf2e41acd949adcb02fba18b66e218ae82',
    'cost.py': '006b059c798c5da6c57a42685d1ea9bb21126dd15203db31e8a845ed758426b8',
    'requirements.txt': 'f7280eebdb6518b7827b50711d893b893af351f03db0703fdab9e232e54d990a',
}


def guard(reserve=0):
    assert time.time() + reserve < DEADLINE, 'Round Q compute guard reached'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    path = Path(path)
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def path_in_repo(value):
    path = (R / value).resolve()
    assert path.is_relative_to(R) and path != R, value
    return path


def load_runtime(root):
    for name, digest in RUNTIME_SHA.items():
        assert sha(root / 'code' / name) == digest, name
    sys.path.insert(0, str(root / 'code'))
    spec = importlib.util.spec_from_file_location('q_runtime_probe_original', root / 'code/predict.py')
    impl = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = impl
    spec.loader.exec_module(impl)
    for name in ('model', 'utils'):
        assert Path(sys.modules[name].__file__).resolve().parent == (root / 'code').resolve()
    return impl


def effective_config(root):
    original = load(root / 'model/candidate.json')
    assert original['batch_size'] == 1 and original['fusion'] == 'probability'
    assert original['norm'] == {'mean': .492905, 'std': .293502}
    names = [m['id'] for m in original['members']]
    assert len(names) == len(set(names)) == 7
    assert all(m['kind'] == 'standard' for m in original['members'])
    table_path = R / 'ops/perclass_w02.json'
    assert sha(table_path) == TABLE_SHA
    table = load(table_path)['per_class_members']
    assert sorted({n for row in table.values() for n in row}) == sorted(names)
    cfg = copy.deepcopy(original)
    # The old package is only the seven-weight/runtime source. Its candidate18
    # equal-seven fusion is closed; all probe arms use the original77.71 table.
    cfg['weights'] = [[1 / len(table[f'c{i}']) if n in table[f'c{i}'] else 0.0
                       for n in names] for i in range(1, 11)]
    cfg['form'] = 'q_probe_original77_71_perclass'
    return cfg, original


def normalized_cpu(torch, gray, cfg):
    # Keep these CPU operators and their order identical to portable infer_shared.
    x = torch.from_numpy(gray[:, None].copy()).float() / 255
    return ((x - cfg['norm']['mean']) / cfg['norm']['std']).repeat(1, 3, 1, 1)


def forward_gpu(torch, nets, x):
    logits, probabilities = [], []
    with torch.autocast('cuda', dtype=torch.float16):
        for net in nets:
            z = net(x)
            logits.append(z)
            probabilities.append(z.sigmoid().float())
    return logits, torch.stack(probabilities)


class DeferredD2H:
    def __init__(self, torch, nets, cfg):
        self.torch, self.nets, self.cfg = torch, nets, cfg

    def __call__(self, gray, diagnostics=False):
        torch = self.torch
        with torch.no_grad():
            logits, p = forward_gpu(torch, self.nets, normalized_cpu(torch, gray, self.cfg).cuda())
            result = p.cpu().numpy()  # One D2H for all seven member probabilities.
            if diagnostics:
                return result, torch.stack([z.float() for z in logits]).cpu().numpy()
            return result


class GraphD2H:
    def __init__(self, torch, nets, cfg, example):
        self.torch, self.nets, self.cfg = torch, nets, cfg
        self.static_input = normalized_cpu(torch, example, cfg).cuda()
        assert tuple(self.static_input.shape) == (1, 3, 320, 320)
        self.graph = torch.cuda.CUDAGraph()
        started = time.perf_counter()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(side):
            for _ in range(5):
                self.logits, self.probabilities = forward_gpu(torch, nets, self.static_input)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        # Capture contains only GPU forward/sigmoid/float/stack, never CPU copy,
        # data-dependent Python, .item(), preprocessing, optimizer or fitting.
        with torch.no_grad(), torch.cuda.graph(self.graph):
            self.logits, self.probabilities = forward_gpu(torch, nets, self.static_input)
        torch.cuda.synchronize()
        self.capture_seconds = time.perf_counter() - started

    def __call__(self, gray, diagnostics=False):
        torch = self.torch
        with torch.no_grad():
            cpu = normalized_cpu(torch, gray, self.cfg)
            assert tuple(cpu.shape) == tuple(self.static_input.shape)
            self.static_input.copy_(cpu)  # Update values; retain captured addresses.
            self.graph.replay()
            result = self.probabilities.cpu().numpy()
            if diagnostics:
                return result, torch.stack([z.float() for z in self.logits]).cpu().numpy()
            return result


def bitwise(a, b):
    import numpy as np
    assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape, a.dtype, b.dtype)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    ba = np.ascontiguousarray(a).view(np.uint8).reshape(a.size, a.dtype.itemsize)
    bb = np.ascontiguousarray(b).view(np.uint8).reshape(b.size, b.dtype.itemsize)
    changed = np.any(ba != bb, axis=1)
    first = np.flatnonzero(changed)
    return dict(exact=not bool(changed.any()), changed_elements=int(changed.sum()),
                max_abs=float(np.max(np.abs(a.astype(float) - b.astype(float)))),
                first_flat_index=int(first[0]) if len(first) else None)


def raw_valid(impl, data_root):
    import numpy as np
    data = data_root / 'cxr_first'
    rows = impl.read_meta_csv(data / 'valid.csv')
    index = impl.index_images(data / 'valid')
    by, subjects = {}, {}
    for row in rows:
        study, dicom, patient = row['Study_id'], row['Dicom_id'], row['Subject_id']
        assert dicom in index and (study not in subjects or subjects[study] == patient)
        subjects[study] = patient
        by.setdefault(study, []).append(dicom)
    ids, paths, si = sorted(by), [], []
    for i, study in enumerate(ids):
        assert len(by[study]) == len(set(by[study]))
        paths.extend(index[d] for d in sorted(by[study]))
        si.extend([i] * len(by[study]))
    assert len(ids) == 859 and len(paths) == 1422 and len(set(subjects.values())) == 228
    gray = np.empty((len(paths), 320, 320), dtype=np.uint8)
    for i, path in enumerate(paths):
        guard()
        gray[i] = impl.preprocess(path)
    return np.asarray(ids), np.asarray([subjects[s] for s in ids]), gray, np.asarray(si), paths


def valid_csv(path, ids, subjects, p):
    with path.open('x', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\r\n')
        w.writerow(['Subject_id', 'Study_id', 'Predict_class', 'Probability'])
        for i, study in enumerate(ids):
            for c in range(10):
                w.writerow([subjects[i], study, c + 1, format(p[i, c], '.6f')])
    return sha(path)


def numerical_audit(torch, np, impl, nets, cfg, modes, gray, ids, groups, si, out, reference):
    image_probs, image_logits, audit = {}, {}, {}
    captured = {}
    hooks = [net.register_forward_hook(lambda module, args, value, j=j: captured.__setitem__(j, value.detach()))
             for j, net in enumerate(nets)]
    try:
        ps, zs = [], []
        with torch.no_grad():
            for i in range(len(gray)):
                guard()
                captured.clear()
                p = np.stack(impl.infer_shared(nets, gray[i:i + 1], cfg))
                assert len(captured) == 7
                z = torch.stack([captured[j].float() for j in range(7)]).cpu().numpy()
                ps.append(p[:, 0]); zs.append(z[:, 0])
                if (i + 1) % 250 == 0:
                    print('Q_RUNTIME_ORIGINAL_RAW', i + 1, flush=True)
        image_probs['original'] = np.stack(ps)
        image_logits['original'] = np.stack(zs)
    finally:
        for hook in hooks:
            hook.remove()
    for name, infer in modes.items():
        ps, zs = [], []
        for i in range(len(gray)):
            guard()
            p, z = infer(gray[i:i + 1], diagnostics=True)
            ps.append(p[:, 0]); zs.append(z[:, 0])
            if (i + 1) % 250 == 0:
                print('Q_RUNTIME_CANDIDATE_RAW', name, i + 1, flush=True)
        image_probs[name], image_logits[name] = np.stack(ps), np.stack(zs)
        audit[name] = dict(image_member_logits=bitwise(image_logits['original'], image_logits[name]),
                           image_member_probabilities=bitwise(image_probs['original'], image_probs[name]))
    study, fusion, csv_shas = {}, {}, {}
    for name, p in image_probs.items():
        study[name] = np.stack([impl.agg_study_mean(p[:, j, :], si, len(ids)).astype(np.float32).astype(float)
                               for j in range(7)], axis=1)
        fusion[name] = impl.fuse([study[name][:, j, :] for j in range(7)], cfg)
        csv_shas[name] = valid_csv(out / (name + '_RAW_VALID_ONLY.csv'), ids, groups, fusion[name])
        np.savez_compressed(out / (name + '_raw_valid.npz'), study_ids=ids, groups=groups,
                            image_logits=image_logits[name], image_probabilities=p,
                            study_probabilities=study[name], fusion=fusion[name])
    ref = np.load(reference, allow_pickle=False)
    np.testing.assert_array_equal(ref['study_ids'], ids)
    np.testing.assert_array_equal(ref['groups'], groups)
    reference_audit = {}
    for j, member in enumerate(cfg['members']):
        n = member['id']
        reference_audit[n] = bitwise(ref['quant_' + n], study['original'][:, j, :])
    for name in modes:
        audit[name]['study_member_probabilities'] = bitwise(study['original'], study[name])
        audit[name]['complete_fusion'] = bitwise(fusion['original'], fusion[name])
        audit[name]['raw_valid_csv_byte_identical'] = csv_shas[name] == csv_shas['original']
        audit[name]['all_exact'] = (all(audit[name][k]['exact'] for k in
                                      ('image_member_logits', 'image_member_probabilities',
                                       'study_member_probabilities', 'complete_fusion'))
                                   and audit[name]['raw_valid_csv_byte_identical'])
    result = dict(images=1422, studies=859, patients=228, batch_size=1,
                  reference_member_checks=reference_audit,
                  reference_exact=all(x['exact'] for x in reference_audit.values()),
                  comparisons=audit, raw_valid_only_csv_sha256=csv_shas, test_accessed=False)
    save(out / 'NUMERICAL_AUDIT.json', result)
    return result


def valid_benchmark_cohort(valid_paths):
    # E/benchmark_inputs was created from test.csv. Never reuse that test-backed
    # cohort in this pre-delivery runtime experiment. Select once by filename,
    # without labels, scores, timings, image statistics or model predictions.
    unique = sorted(set(Path(p) for p in valid_paths), key=lambda p: str(p))
    assert len(unique) >= 105
    warm, paths = unique[:5], unique[5:105]
    assert len(paths) == 100 and len(warm) == 5
    assert not set(paths) & set(warm)
    assert len({p.stem for p in paths + warm}) == 105
    return paths, warm


def benchmark(torch, np, impl, nets, cfg, modes, valid_paths, out):
    paths, warm = valid_benchmark_cohort(valid_paths)
    cohort = dict(source_split='official_valid', test_accessed=False,
                  selection='Sort unique full raw-valid image paths; first5 warmup, next100 timing',
                  official_timing_sample=False,
                  warmup=[dict(path=str(p), sha256=sha(p)) for p in warm],
                  measured=[dict(path=str(p), sha256=sha(p)) for p in paths])
    save(out / 'BENCHMARK_INPUTS.json', cohort)
    methods = {'original': lambda gray: impl.infer_shared(nets, gray, cfg)}
    methods.update(modes)
    directories = {}
    for name in methods:
        directory = out / ('timing_predictions_' + name)
        directory.mkdir()
        directories[name] = directory

    def one(name, path):
        gray = impl.preprocess(path)[None]
        parts = methods[name](gray)
        p = impl.fuse([parts[j].astype(float) for j in range(7)], cfg)
        with (directories[name] / (path.stem + '.csv')).open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\r\n')
            w.writerow(['Predict_class', 'Probability'])
            w.writerows((j + 1, format(p[0, j], '.6f')) for j in range(10))
        return p

    # Exactly five actual warmup images per arm, outside measured timings.
    with torch.no_grad():
        for name in methods:
            for path in warm:
                guard()
                one(name, path)
        times, predictions = {n: [] for n in methods}, {n: [] for n in methods}
        order = list(methods)
        round_orders = []
        # Serial 100-image rounds; deterministic rotation prevents always giving
        # one arm the coldest filesystem or thermal position. No batching.
        for rep in range(3):
            rotation = order[rep % len(order):] + order[:rep % len(order)]
            round_orders.append(rotation)
            for name in rotation:
                row, values = [], []
                for path in paths:
                    guard()
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    values.append(one(name, path))
                    torch.cuda.synchronize()
                    row.append((time.perf_counter() - started) * 1000)
                times[name].append(row); predictions[name].append(np.concatenate(values))
                print('Q_RUNTIME_TIMING_ROUND', name, rep, float(np.mean(row)), flush=True)
    results = {}
    for name in methods:
        mean_each = np.mean(times[name], axis=0)
        results[name] = dict(mean_ms=float(np.mean(mean_each)), median_ms=float(np.median(mean_each)),
                             p95_ms=float(np.quantile(mean_each, .95)), rounds_ms=times[name],
                             per_image_three_round_mean_ms=mean_each.tolist(),
                             bitwise_vs_original=[bitwise(predictions['original'][r], predictions[name][r])
                                                  for r in range(3)])
        results[name]['speedup_vs_original'] = results['original']['mean_ms'] / results[name]['mean_ms']
    reference_files = {p.name: sha(p) for p in directories['original'].glob('*.csv')}
    # This local, fixed valid-only cohort has 105 distinct images. It is not the
    # organizer's official test-backed timing cohort or a T4 certification.
    assert len({p.stem for p in paths}) == 100 and len({p.stem for p in warm}) == 5
    assert len(reference_files) == len({p.stem for p in warm + paths})
    file_checks = {}
    for name in methods:
        current = {p.name: sha(p) for p in directories[name].glob('*.csv')}
        file_checks[name] = current == reference_files
    report = dict(device=torch.cuda.get_device_name(), actual_T4='T4' in torch.cuda.get_device_name(),
                  T4_compliance_proven=False, batch_size=1, samples=100, rounds=3,
                  warmup_images=5, round_orders=round_orders, arms=results,
                  final_prediction_files_byte_identical=file_checks,
                  benchmark_inputs_sha256=sha(out / 'BENCHMARK_INPUTS.json'),
                  benchmark_source_split='official_valid', official_timing_sample=False,
                  test_accessed=False,
                  includes='raw image read/preprocess, CPU normalize, transfer, seven networks, D2H, fusion and output CSV write',
                  excludes='model loading, graph capture, numerical audit and five warmup images')
    save(out / 'LATENCY.json', report)
    return report


def main():
    global DEADLINE
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--runtime-root', default='results/gpt_20261031_m/deploy/seven_global_int8')
    ap.add_argument('--data-root', type=Path, default=Path('/home/scc/pb24010438/projects/cxr-data/extracted'))
    ap.add_argument('--deadline', default='2026-11-01T19:35:00+08:00')
    args = ap.parse_args()
    deadline = datetime.fromisoformat(args.deadline)
    assert deadline.tzinfo is not None and deadline.timestamp() <= HARD_DEADLINE
    DEADLINE = deadline.timestamp()
    assert os.environ.get('SLURM_JOB_ID'), 'This probe is Slurm-only; never run GPU work on login/local host'
    import numpy as np
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    guard()
    out = path_in_repo(args.output)
    assert out.is_relative_to(R / 'results/gpt_20261101_q') and not out.exists()
    out.mkdir(parents=True)
    try:
        root = path_in_repo(args.runtime_root)
        impl = load_runtime(root)
        cfg, source_cfg = effective_config(root)
        reference = R / 'results/gpt_20261031_m/deploy/raw_valid_resume_predictions.npz'
        assert sha(reference) == REFERENCE_SHA
        for item in cfg['members']:
            assert sha(root / 'model' / item['file']) == item['sha256'], item['id']
        sources = {str(Path(__file__).relative_to(R)): sha(__file__),
                   'ops/perclass_w02.json': TABLE_SHA,
                   str(reference.relative_to(R)): REFERENCE_SHA,
                   str((root / 'model/candidate.json').relative_to(R)): sha(root / 'model/candidate.json')}
        sources.update({str((root / 'code' / p).relative_to(R)): s for p, s in RUNTIME_SHA.items()})
        sources.update({str((root / 'model' / m['file']).relative_to(R)): m['sha256'] for m in cfg['members']})
        save(out / 'SOURCE_MANIFEST.json', sources)
        save(out / 'EFFECTIVE_CONFIG.json', cfg)
        save(out / 'SOURCE_CONFIG.json', source_cfg)
        save(out / 'ENVIRONMENT.json', dict(torch=torch.__version__, cuda=torch.version.cuda,
             cudnn=torch.backends.cudnn.version(), device=torch.cuda.get_device_name(),
             cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
             matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
             channels_last_enabled=False, torch_compile_used=False, job=os.environ['SLURM_JOB_ID'],
             start=datetime.now().astimezone().isoformat()))
        nets = [impl.load_member(root / 'model', m) for m in cfg['members']]
        assert all(not module.training for net in nets for module in net.modules())
        cpu_rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
        ids, groups, gray, si, valid_paths = raw_valid(impl, args.data_root)
        modes = {'deferred_d2h': DeferredD2H(torch, nets, cfg)}
        capture = dict(status='NOT_STARTED')
        torch.cuda.reset_peak_memory_stats()
        try:
            guard(30)
            modes['cuda_graph'] = GraphD2H(torch, nets, cfg, gray[:1])
            capture = dict(status='CAPTURED', seconds=modes['cuda_graph'].capture_seconds,
                           side_stream_warmup_iterations=5, static_shape=[1, 3, 320, 320])
        except Exception:
            # Capture failure is evidence, never a reason to change precision or
            # silently fall back while labelling the result a successful graph.
            capture = dict(status='CAPTURE_FAILED', traceback=traceback.format_exc())
        save(out / 'GRAPH_CAPTURE.json', capture)
        audit = numerical_audit(torch, np, impl, nets, cfg, modes, gray, ids, groups, si, out, reference)
        assert audit['reference_exact'], 'Original RAW baseline changed; no latency recommendation is valid'
        exact_modes = {name: modes[name] for name, value in audit['comparisons'].items() if value['all_exact']}
        timing = benchmark(torch, np, impl, nets, cfg, exact_modes, valid_paths, out)
        unchanged_rng = dict(cpu=torch.equal(cpu_rng, torch.get_rng_state()),
                             cuda=torch.equal(cuda_rng, torch.cuda.get_rng_state()))
        benchmark_exact_modes = [name for name in exact_modes
                                 if all(r['exact'] for r in timing['arms'][name]['bitwise_vs_original'])
                                 and timing['final_prediction_files_byte_identical'][name]]
        numerical_eligible_modes = benchmark_exact_modes if all(unchanged_rng.values()) else []
        # Fixed material-speedup threshold, not a claim of T4 compliance.
        eligible_runtime_modes = [name for name in numerical_eligible_modes
                                  if timing['arms'][name]['mean_ms'] < timing['arms']['original']['mean_ms'] * .95]
        for p, digest in sources.items():
            assert sha(R / p) == digest, p
        result = dict(status='COMPLETE', source_manifest_sha256=sha(out / 'SOURCE_MANIFEST.json'),
                      numerical_audit_sha256=sha(out / 'NUMERICAL_AUDIT.json'), latency_sha256=sha(out / 'LATENCY.json'),
                      graph_capture=capture, exact_modes=list(exact_modes), rng_unchanged=unchanged_rng,
                      benchmark_exact_modes=benchmark_exact_modes,
                      numerical_eligible_modes=numerical_eligible_modes,
                      eligible_runtime_modes=eligible_runtime_modes,
                      minimum_speed_improvement_fraction=.05,
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                      all_measured_output_files_exact=all(timing['final_prediction_files_byte_identical'].values()),
                      online_score_claim=False, deployed=False, test_accessed=False,
                      benchmark_source_split='official_valid', official_timing_sample=False,
                      T4_compliance_proven=False, require_separate_candidate_runtime_validation=True,
                      completed=datetime.now().astimezone().isoformat(), job=os.environ['SLURM_JOB_ID'])
        save(out / 'SUMMARY.json', result)
        save(out / 'FINISHED.json', dict(summary_sha256=sha(out / 'SUMMARY.json'), status='COMPLETE'))
        print('Q_RUNTIME_PROBE_COMPLETE', json.dumps(result), flush=True)
    except BaseException:
        (out / 'Q_RUNTIME_PROBE_FAILURE.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
