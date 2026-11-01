"""Reviewed, Slurm-only runtime forks of two already released Round Q parents.

No training, weight/table/preprocessing change, accuracy selection or submission.
GPU verification ends at 19:25, preserving ten minutes before the 19:35 guard.
Any failure preserves the attempt and stops; there is no fallback or overwrite.
"""
import argparse
import gc
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

from gpt_q_runtime_delivery_policy import (
    PROBE_SHA, LOCKED_DELIVERY_SHA, RUNTIME_SHA, PROBE_FILES, backend_source,
    check_review, checked, fastest_eligible, patch_predict, require_hash, require_time, sha,
)

R = Path(__file__).resolve().parents[1]
PACK_DEADLINE = datetime.fromisoformat('2026-11-01T19:35:00+08:00').timestamp()
GPU_DEADLINE = PACK_DEADLINE - 600


def guard(reserve=0):
    require_time(time.time(), GPU_DEADLINE, reserve)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def relative(path):
    return str(Path(path).resolve().relative_to(R))


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def runtime(root, name):
    # Each loaded predict module retains its own helper references. A fresh
    # backend module prevents cached graphs leaking into the other candidate.
    for key in ('model', 'utils', 'q_runtime_backend'):
        sys.modules.pop(key, None)
    sys.path.insert(0, str(root / 'code'))
    impl = import_file(root / 'code/predict.py', name)
    for key in ('model', 'utils'):
        assert Path(sys.modules[key].__file__).resolve().parent == (root / 'code').resolve()
    if hasattr(impl, '_q_runtime_backend'):
        assert Path(impl._q_runtime_backend.__file__).resolve().parent == (root / 'code').resolve()
    return impl


def file_records(root):
    return [dict(path=str(p.relative_to(root)), bytes=p.stat().st_size, sha256=sha(p))
            for folder in ('code', 'model', 'licenses') for p in sorted((root / folder).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts]


def proof_checks(review_path):
    review = load(review_path)
    probe_root = checked(R, review['probe_root'])
    assert probe_root.is_relative_to(R / 'results/gpt_20261101_q')
    assert set(review['probe_files_sha256']) == PROBE_FILES
    proofs = {relative(review_path): sha(review_path)}
    for name, digest in review['probe_files_sha256'].items():
        require_hash(probe_root / name, digest)
        proofs[relative(probe_root / name)] = digest
    assert not list(probe_root.glob('*FAILURE*'))
    summary, audit, latency = [load(probe_root / name) for name in ('SUMMARY.json', 'NUMERICAL_AUDIT.json', 'LATENCY.json')]
    finished = load(probe_root / 'FINISHED.json')
    assert finished == dict(summary_sha256=sha(probe_root / 'SUMMARY.json'), status='COMPLETE')
    for key, name in (('source_manifest_sha256', 'SOURCE_MANIFEST.json'),
                      ('numerical_audit_sha256', 'NUMERICAL_AUDIT.json'), ('latency_sha256', 'LATENCY.json')):
        assert summary[key] == sha(probe_root / name)
    assert summary['graph_capture'] == load(probe_root / 'GRAPH_CAPTURE.json')
    assert latency['benchmark_inputs_sha256'] == sha(probe_root / 'BENCHMARK_INPUTS.json')
    sources = load(probe_root / 'SOURCE_MANIFEST.json')
    probe_path = R / 'tests/gpt_q_runtime_probe.py'
    assert sources[relative(probe_path)] == PROBE_SHA
    for path, digest in sources.items():
        require_hash(checked(R, path), digest)
        proofs[path] = digest
    require_hash(R / 'tests/gpt_q_delivery.py', LOCKED_DELIVERY_SHA)
    chosen = fastest_eligible(summary, audit, latency)
    cohort = load(probe_root / 'BENCHMARK_INPUTS.json')
    assert cohort['source_split'] == 'official_valid' and cohort['test_accessed'] is False
    assert len(cohort['warmup']) == 5 and len(cohort['measured']) == 100
    cohort_paths = [Path(x['path']) for x in cohort['warmup'] + cohort['measured']]
    assert len(set(cohort_paths)) == 105
    for item in cohort['warmup'] + cohort['measured']:
        require_hash(Path(item['path']), item['sha256'])

    release_path = checked(R, review['parent_release_complete'])
    require_hash(release_path, review['parent_release_complete_sha256'])
    proofs[relative(release_path)] = sha(release_path)
    parent_out, release = release_path.parent, load(release_path)
    assert parent_out.is_relative_to(R / 'results/gpt_20261101_q')
    assert release_path.name == 'RELEASE_COMPLETE.json'
    assert release['online_submission_performed'] is False and release['recommend'] is False
    slugs = [x['candidate'] for x in release['deliveries']]
    check_review(review, chosen, slugs)
    parent_records = {}
    for record in release['deliveries']:
        slug = record['candidate']
        root = checked(parent_out, slug)
        assert root.parent == parent_out
        reviewed = review['parents'][slug]
        manifest_path = root / 'candidate_manifest.json'
        assert record['manifest_sha256'] == reviewed['manifest_sha256']
        require_hash(manifest_path, reviewed['manifest_sha256'])
        require_hash(root / 'raw_valid.npz', reviewed['raw_valid_sha256'])
        require_hash(root / 'submission.csv', reviewed['csv_sha256'])
        require_hash(root / 'model/candidate.json', reviewed['config_sha256'])
        for p in (manifest_path, root / 'raw_valid.npz', root / 'submission.csv'):
            proofs[relative(p)] = sha(p)
        manifest, cfg = load(manifest_path), load(root / 'model/candidate.json')
        assert manifest['candidate'] == slug and manifest['candidate_id'] == cfg['candidate_id']
        assert manifest['status'] == 'VERIFIED_EXPLORATORY_CANDIDATE_ONLINE_UNTESTED'
        assert manifest['recommend'] is False and manifest['online_score'] is None
        assert manifest['csv']['sha256'] == record['csv_sha256'] == reviewed['csv_sha256']
        assert manifest['csv']['rows'] == 14140 and manifest['csv']['studies'] == 1414
        assert manifest['raw_reproduction']['byte_identical'] is True
        assert manifest['raw_reproduction']['sha256'] == reviewed['csv_sha256']
        assert manifest['validation']['baseline_member_predictions_exact'] is True
        assert manifest['provenance']['config_sha256'] == reviewed['config_sha256']
        assert cfg['batch_size'] == 1 and cfg['fusion'] == 'probability'
        assert cfg['norm'] == {'mean': .492905, 'std': .293502}
        assert len(cfg['members']) == 7 and len({x['id'] for x in cfg['members']}) == 7
        for name, digest in RUNTIME_SHA.items():
            require_hash(root / 'code' / name, digest)
        assert len(manifest['files']) == len({x['path'] for x in manifest['files']})
        assert file_records(root) == manifest['files'], 'Parent package file set changed'
        for item in manifest['files']:
            p = checked(root, item['path'])
            require_hash(p, item['sha256'])
            assert p.stat().st_size == item['bytes']
            proofs[relative(p)] = item['sha256']
        for item in cfg['members']:
            require_hash(checked(root / 'model', item['file']), item['sha256'])
        assert manifest['loaded_model_code_license_bytes'] <= 500000000
        archive = checked(R, record['archive'])
        require_hash(archive, record['sha256'])
        assert archive.parent == parent_out and archive.stat().st_size == record['bytes']
        assert record['unpacked_bytes'] <= 500000000
        proofs[relative(archive)] = record['sha256']
        parent_records[slug] = dict(root=root, manifest=manifest, cfg=cfg, reviewed=reviewed)
    assert len({p['reviewed']['csv_sha256'] for p in parent_records.values()}) == 2
    for p in (Path(__file__), Path(__file__).with_name('gpt_q_runtime_delivery_policy.py'), R / 'tests/gpt_q_delivery.py'):
        proofs[relative(p)] = sha(p)
    return review, probe_root, chosen, parent_records, proofs


def build(parent, destination, mode, probe_source):
    assert not destination.exists()
    destination.mkdir()
    for name in ('model', 'code', 'licenses'):
        shutil.copytree(parent / name, destination / name, ignore=shutil.ignore_patterns('__pycache__'))
    predict = destination / 'code/predict.py'
    original = predict.read_text(encoding='utf-8')
    predict.write_text(patch_predict(original), encoding='utf-8', newline='\n')
    backend = destination / 'code/q_runtime_backend.py'
    assert not backend.exists()
    backend.write_text(backend_source(probe_source, mode), encoding='utf-8', newline='\n')
    for name in ('model', 'licenses'):
        for path in (parent / name).rglob('*'):
            if path.is_file():
                require_hash(destination / path.relative_to(parent), sha(path))
    for name, digest in RUNTIME_SHA.items():
        if name != 'predict.py':
            require_hash(destination / 'code' / name, digest)
    return dict(parent_predict_sha256=RUNTIME_SHA['predict.py'], new_predict_sha256=sha(predict),
                backend_sha256=sha(backend), extracted_probe_sha256=PROBE_SHA,
                only_infer_shared_changed=True, weights_config_licenses_unchanged=True)


def valid_audit(torch, np, probe, parent_impl, variant_impl, parent_nets, variant_nets,
                cfg, gray, ids, groups, si, parent_reference, out):
    results = {}
    captured = {}
    hooks = [net.register_forward_hook(lambda module, args, value, j=j: captured.__setitem__(j, value.detach()))
             for j, net in enumerate(parent_nets)]
    try:
        ps, zs = [], []
        for i in range(len(gray)):
            guard()
            captured.clear()
            p = np.stack(parent_impl.infer_shared(parent_nets, gray[i:i + 1], cfg))
            assert len(captured) == 7
            z = torch.stack([captured[j].float() for j in range(7)]).cpu().numpy()
            ps.append(p[:, 0]); zs.append(z[:, 0])
            if (i + 1) % 250 == 0:
                print('Q_RUNTIME_PARENT_RAW', out.name, i + 1, flush=True)
        results['parent'] = dict(image_probabilities=np.stack(ps), image_logits=np.stack(zs))
    finally:
        for hook in hooks:
            hook.remove()
    ps, zs = [], []
    for i in range(len(gray)):
        guard()
        p, z = variant_impl._q_runtime_backend.diagnostics(variant_nets, gray[i:i + 1], cfg)
        ps.append(p[:, 0]); zs.append(z[:, 0])
        if (i + 1) % 250 == 0:
            print('Q_RUNTIME_VARIANT_RAW', out.name, i + 1, flush=True)
    results['variant'] = dict(image_probabilities=np.stack(ps), image_logits=np.stack(zs))
    csv_hashes = {}
    for name, value in results.items():
        p = value['image_probabilities']
        value['study_probabilities'] = np.stack([
            parent_impl.agg_study_mean(p[:, j, :], si, len(ids)).astype(np.float32).astype(float)
            for j in range(7)], axis=1)
        value['fusion'] = parent_impl.fuse([value['study_probabilities'][:, j, :] for j in range(7)], cfg)
        csv_hashes[name] = probe.valid_csv(out / (name + '_RAW_VALID_ONLY.csv'), ids, groups, value['fusion'])
    comparisons = {key: probe.bitwise(results['parent'][key], results['variant'][key])
                   for key in ('image_logits', 'image_probabilities', 'study_probabilities', 'fusion')}
    reference = np.load(parent_reference, allow_pickle=False)
    assert np.array_equal(reference['study_ids'], ids) and np.array_equal(reference['groups'], groups)
    previous = probe.bitwise(reference['candidate'], results['parent']['fusion'])
    report = dict(images=1422, studies=859, patients=228, comparisons=comparisons,
                  parent_fusion_reproduces_released_raw=previous,
                  raw_valid_csv_byte_identical=csv_hashes['parent'] == csv_hashes['variant'],
                  raw_valid_csv_sha256=csv_hashes, parent_reference_sha256=sha(parent_reference),
                  all_exact=previous['exact'] and all(x['exact'] for x in comparisons.values())
                            and csv_hashes['parent'] == csv_hashes['variant'])
    save(out / 'RAW_NUMERICAL_AUDIT.json', report)
    arrays = dict(study_ids=ids, groups=groups)
    for name, value in results.items():
        arrays.update({name + '_' + key: a for key, a in value.items()})
    np.savez_compressed(out / 'raw_member_predictions.npz', **arrays)
    assert report['all_exact'], 'Parent/new runtime are not bitwise identical; no fallback'
    return report


def environment(torch):
    return dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                device=torch.cuda.get_device_name(), cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)


def validate(torch, np, probe, parent, root, mode, data_root, shared_valid):
    parent_impl = runtime(parent['root'], 'q_parent_' + root.name)
    variant_impl = runtime(root, 'q_variant_' + root.name)
    cfg = load(root / 'model/candidate.json')
    assert cfg == parent['cfg']
    parent_nets = [parent_impl.load_member(parent['root'] / 'model', item) for item in cfg['members']]
    variant_nets = [variant_impl.load_member(root / 'model', item) for item in cfg['members']]
    cpu_rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
    if shared_valid is None:
        shared_valid = probe.raw_valid(parent_impl, data_root)
    ids, groups, gray, si, valid_paths = shared_valid
    audit = valid_audit(torch, np, probe, parent_impl, variant_impl, parent_nets, variant_nets,
                        cfg, gray, ids, groups, si, parent['root'] / 'raw_valid.npz', root)
    timing_dir = root / 'timing_audit'
    timing_dir.mkdir()
    modes = {mode: lambda g: variant_impl.infer_shared(variant_nets, g, cfg)}
    latency = probe.benchmark(torch, np, parent_impl, parent_nets, cfg, modes, valid_paths, timing_dir)
    assert all(x['exact'] for x in latency['arms'][mode]['bitwise_vs_original'])
    assert latency['final_prediction_files_byte_identical'][mode]
    rng = dict(cpu=torch.equal(cpu_rng, torch.get_rng_state()), cuda=torch.equal(cuda_rng, torch.cuda.get_rng_state()))
    capture = variant_impl._q_runtime_backend.capture_report()
    save(root / 'RNG_AND_CAPTURE_AUDIT.json', dict(rng_unchanged=rng, capture=capture))
    assert all(rng.values())
    assert latency['arms'][mode]['mean_ms'] < latency['arms']['original']['mean_ms'] * .95, 'Actual candidate speedup below fixed 5%; no fallback'
    # Release all parent/captured nets before starting one independent test
    # process. The parent already has a verified CSV, so do not infer test twice.
    modes.clear()
    variant_impl._q_runtime_backend.release()
    del parent_nets, variant_nets, modes
    gc.collect()
    torch.cuda.empty_cache()
    guard(60)
    output_csv = root / 'submission.csv'
    assert not output_csv.exists()
    with (root / 'test_reproduction.log').open('x', encoding='utf-8') as log:
        subprocess.run([sys.executable, str(root / 'code/predict.py'), '--data-root', str(data_root),
                        '--model-dir', str(root / 'model'), '--out', str(output_csv),
                        '--expected-csv', str(parent['root'] / 'submission.csv')],
                       cwd=R, stdout=log, stderr=subprocess.STDOUT, text=True, check=True,
                       timeout=max(1, GPU_DEADLINE - time.time() - 5))
    guard()
    reproduced = load(root / 'submission.reproduction.json')
    require_hash(output_csv, parent['reviewed']['csv_sha256'])
    assert reproduced['byte_identical'] is True and reproduced['sha256'] == parent['reviewed']['csv_sha256']
    assert reproduced['images'] == 2218 and reproduced['studies'] == 1414 and reproduced['rows'] == 14140
    assert reproduced['config_sha256'] == parent['reviewed']['config_sha256']
    result = dict(status='VALIDATED_SAME_PREDICTIONS_RUNTIME', mode=mode, raw_validation=audit,
                  latency=latency, rng_unchanged=rng, capture=capture, test_reproduction=reproduced,
                  parent_manifest_sha256=parent['reviewed']['manifest_sha256'],
                  csv_sha256=sha(output_csv), completed=datetime.now().astimezone().isoformat(),
                  job=os.environ['SLURM_JOB_ID'], T4_compliance_proven=False,
                  no_new_accuracy_candidate=True, no_online_score_claim=True)
    save(root / 'VALIDATED.json', result)
    return result, shared_valid


def pack(root, parent, report, build_record, review_path, probe_root, source_manifest_sha):
    assert time.time() < PACK_DEADLINE
    files = file_records(root)
    size = sum(x['bytes'] for x in files)
    assert size <= 500000000
    manifest = dict(candidate=root.name, candidate_id=parent['cfg']['candidate_id'],
                    status='VERIFIED_SAME_PREDICTIONS_RUNTIME_VARIANT_ONLINE_UNTESTED', recommend=False,
                    online_score=None, no_new_accuracy_candidate=True,
                    parent_root=relative(parent['root']), parent_manifest_sha256=parent['reviewed']['manifest_sha256'],
                    csv_sha256=parent['reviewed']['csv_sha256'], parent_validation=parent['manifest']['validation'],
                    parent_provenance=parent['manifest']['provenance'],
                    runtime_review_sha256=sha(review_path), probe_summary_sha256=sha(probe_root / 'SUMMARY.json'),
                    source_manifest_sha256=source_manifest_sha, runtime_build=build_record,
                    runtime_validation=report, files=files, loaded_model_code_license_bytes=size,
                    source_git_head=subprocess.check_output(['git', '-c', 'user.name=Codex', '-c', 'user.email=codex@openai.com',
                                                             'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
                    limitations=['Same CSV as parent; no additional accuracy candidate',
                                 'No online improvement claim', 'Fixed valid timing cohort is not official timing sample',
                                 'RTX5090 timing does not establish T4 compliance'])
    save(root / 'candidate_manifest.json', manifest)
    save(root / 'FILES_SHA256.json', files)
    (root / 'README.txt').write_text(
        'Round Q same-predictions runtime variant; retain immutable parent package.\n'
        f'Runtime mode: {report["mode"]}; capture failure stops, no fallback.\n'
        'python code/predict.py --data-root /path/to/extracted --model-dir model --out reproduced.csv --expected-csv submission.csv\n'
        'python code/cost.py --images-dir /path/to/images100 --warmup-dir /path/to/warmup5 --model-dir model --out latency.json\n'
        'Provided 100x3 timing is valid-only RTX5090 evidence, not official T4 certification.\n'
        f'CSV unchanged from parent: {parent["reviewed"]["csv_sha256"]}\n', encoding='utf-8')
    archive = root.parent / ('DEPLOY_RUNTIME_' + root.name + '.zip')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for item in files:
            assert time.time() < PACK_DEADLINE
            z.write(root / item['path'], item['path'])
        for name in ('submission.csv', 'candidate_manifest.json', 'FILES_SHA256.json', 'README.txt'):
            z.write(root / name, name)
        unpacked = sum(x.file_size for x in z.infolist())
        assert unpacked <= 500000000
    return dict(candidate=root.name, candidate_id=parent['cfg']['candidate_id'], archive=relative(archive),
                bytes=archive.stat().st_size, sha256=sha(archive), unpacked_bytes=unpacked,
                manifest_sha256=sha(root / 'candidate_manifest.json'), csv_sha256=sha(root / 'submission.csv'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--review', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--data-root', type=Path, default=Path('/home/scc/pb24010438/projects/cxr-data/extracted'))
    a = ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'All GPU verification must run in the authorized Slurm allocation'
    review_path, out = checked(R, a.review), checked(R, a.output)
    assert out.is_relative_to(R / 'results/gpt_20261101_q') and not out.exists()
    guard()
    out.mkdir(parents=True)
    try:
        review, probe_root, chosen, parents, proofs = proof_checks(review_path)
        # Two parent+variant valid passes, one fresh test pass, and two arms of
        # 100x3 timing per candidate. Include conservative 25% overhead plus 3min.
        base_ms = load(probe_root / 'LATENCY.json')['arms']['original']['mean_ms']
        required = sum(5662 * max(.12, base_ms / 1000, p['manifest']['latency']['mean_ms'] / 1000) * 1.25
                       for p in parents.values()) + 180
        guard(required)
        import numpy as np
        import torch
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        torch.set_num_threads(1)
        probe_path = R / 'tests/gpt_q_runtime_probe.py'
        probe = import_file(probe_path, 'q_runtime_delivery_probe_locked')
        probe.DEADLINE = GPU_DEADLINE
        env = environment(torch)
        probe_env = load(probe_root / 'ENVIRONMENT.json')
        assert all(env[k] == probe_env[k] for k in env), 'Probe software/backend/device environment differs'
        save(out / 'ENVIRONMENT.json', env)
        save(out / 'SOURCE_MANIFEST.json', proofs)
        save(out / 'frozen_review.json', review)
        save(out / 'TIMING_ADMISSION.json', dict(required_seconds=required, gpu_deadline='2026-11-01T19:25:00+08:00',
                                                pack_deadline='2026-11-01T19:35:00+08:00', final_pack_reserve_seconds=600,
                                                selected_mode=chosen, admitted=datetime.now().astimezone().isoformat()))
        builds, reports, shared_valid = {}, {}, None
        probe_source = probe_path.read_text(encoding='utf-8')
        for slug, parent in parents.items():
            guard()
            root = out / slug
            builds[slug] = build(parent['root'], root, chosen, probe_source)
            save(root / 'BUILD.json', builds[slug])
            reports[slug], shared_valid = validate(torch, np, probe, parent, root, chosen, a.data_root, shared_valid)
        guard()
        # Rehash once after all inference; only then create final archives.
        for path, digest in proofs.items():
            require_hash(checked(R, path), digest)
        deliveries = [pack(out / slug, parent, reports[slug], builds[slug], review_path,
                           probe_root, sha(out / 'SOURCE_MANIFEST.json')) for slug, parent in parents.items()]
        assert len({x['csv_sha256'] for x in deliveries}) == 2
        save(out / 'RUNTIME_RELEASE_COMPLETE.json', dict(deliveries=deliveries, selected_mode=chosen,
                    status='COMPLETE_SAME_PREDICTIONS_RUNTIME_VARIANTS', parent_release_complete_sha256=review['parent_release_complete_sha256'],
                    review_sha256=sha(review_path), online_submission_performed=False, recommend=False,
                    completed=datetime.now().astimezone().isoformat(), job=os.environ['SLURM_JOB_ID'],
                    T4_compliance_proven=False, no_new_accuracy_candidates=True))
        print('Q_RUNTIME_DELIVERY_COMPLETE', sha(out / 'RUNTIME_RELEASE_COMPLETE.json'), flush=True)
    except BaseException:
        (out / 'Q_RUNTIME_DELIVERY_FAILURE.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
