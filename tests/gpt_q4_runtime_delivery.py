"""One immutable Q4 parent -> one numerically identical runtime derivative.

This is not another accuracy candidate. No training or source-parent mutation.
"""
import argparse
import gc
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

from gpt_q_runtime_delivery_policy import PROBE_SHA, RUNTIME_SHA, PROBE_FILES, checked, fastest_eligible, require_hash, require_time, sha
from gpt_q4_runtime_delivery_policy import HELPER_SHA, HELPER_POLICY_SHA, Q4_DELIVERY_SHA, Q4_POLICY_SHA, RECIPE, check_review

R = Path(__file__).resolve().parents[1]
PACK_DEADLINE = datetime.fromisoformat('2026-11-01T19:35:00+08:00').timestamp()
GPU_DEADLINE = PACK_DEADLINE - 600


def guard(reserve=0):
    require_time(time.time(), GPU_DEADLINE, reserve)


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def save(p, value):
    p = Path(p)
    assert not p.exists(), p
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def rel(p):
    return str(Path(p).resolve().relative_to(R))


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def proofs(review_path, helper):
    review = load(review_path)
    proof = {rel(review_path): sha(review_path)}
    probe_root = checked(R, review['probe_root'])
    assert probe_root.is_relative_to(R / 'results/gpt_20261101_q')
    assert set(review['probe_files_sha256']) == PROBE_FILES
    for name, digest in review['probe_files_sha256'].items():
        require_hash(probe_root / name, digest); proof[rel(probe_root / name)] = digest
    assert not list(probe_root.glob('*FAILURE*'))
    summary, audit, latency = [load(probe_root / n) for n in ('SUMMARY.json', 'NUMERICAL_AUDIT.json', 'LATENCY.json')]
    assert load(probe_root / 'FINISHED.json') == dict(summary_sha256=sha(probe_root / 'SUMMARY.json'), status='COMPLETE')
    for key, name in (('source_manifest_sha256', 'SOURCE_MANIFEST.json'), ('numerical_audit_sha256', 'NUMERICAL_AUDIT.json'),
                      ('latency_sha256', 'LATENCY.json')):
        assert summary[key] == sha(probe_root / name)
    assert summary['graph_capture'] == load(probe_root / 'GRAPH_CAPTURE.json')
    assert latency['benchmark_inputs_sha256'] == sha(probe_root / 'BENCHMARK_INPUTS.json')
    probe_sources = load(probe_root / 'SOURCE_MANIFEST.json')
    assert probe_sources['tests/gpt_q_runtime_probe.py'] == PROBE_SHA
    for name, digest in probe_sources.items():
        require_hash(checked(R, name), digest); proof[name] = digest
    chosen = fastest_eligible(summary, audit, latency)
    cohort = load(probe_root / 'BENCHMARK_INPUTS.json')
    assert cohort['source_split'] == 'official_valid' and cohort['test_accessed'] is False
    assert len(cohort['warmup']) == 5 and len(cohort['measured']) == 100
    assert len({x['path'] for x in cohort['warmup'] + cohort['measured']}) == 105
    for item in cohort['warmup'] + cohort['measured']:
        require_hash(Path(item['path']), item['sha256'])

    release_path = checked(R, review['parent_release_complete'])
    require_hash(release_path, review['parent_release_complete_sha256'])
    assert release_path.name == 'RELEASE_COMPLETE.json'
    parent_out, release = release_path.parent, load(release_path)
    assert parent_out.is_relative_to(R / 'results/gpt_20261101_q')
    assert not list(parent_out.glob('Q4_DELIVERY_FAILURE_*'))
    root = checked(parent_out, release['candidate'])
    assert root.parent == parent_out
    parent_review = review['parent']
    for name, digest in (('candidate_manifest.json', parent_review['manifest_sha256']),
                         ('submission.csv', parent_review['csv_sha256']), ('model/candidate.json', parent_review['config_sha256'])):
        require_hash(root / name, digest); proof[rel(root / name)] = digest
    assert release['manifest_sha256'] == parent_review['manifest_sha256']
    manifest, cfg = load(root / 'candidate_manifest.json'), load(root / 'model/candidate.json')
    check_review(review, chosen, release, manifest, cfg)
    raw_reference = parent_out / 'raw_valid.npz'
    require_hash(raw_reference, parent_review['raw_valid_sha256'])
    complete, prepared = load(parent_out / 'VALIDATION_COMPLETE.json'), load(parent_out / 'PREPARED.json')
    assert complete['predictions_sha256'] == parent_review['raw_valid_sha256']
    require_hash(parent_out / 'PREPARED.json', complete['prepared_sha256'])
    require_hash(parent_out / 'RAW_VALIDATION.json', complete['raw_validation_sha256'])
    require_hash(parent_out / 'SOURCE_MANIFEST.json', prepared['source_manifest_sha256'])
    assert load(parent_out / 'RAW_VALIDATION.json') == manifest['raw_validation']
    assert prepared['candidate'] == release['candidate'] and prepared['config_sha256'] == parent_review['config_sha256']
    assert prepared['initial_review_sha256'] == manifest['initial_review_sha256']
    assert prepared['files'] == manifest['files'] == helper.file_records(root)
    assert prepared['provenance'] == manifest['provenance']
    parent_sources = load(parent_out / 'SOURCE_MANIFEST.json')
    assert parent_sources['tests/gpt_q4_delivery.py'] == Q4_DELIVERY_SHA
    assert parent_sources['tests/gpt_q4_delivery_policy.py'] == Q4_POLICY_SHA
    for name, digest in parent_sources.items():
        require_hash(checked(R, name), digest); proof[name] = digest
    initial_paths = [checked(R, name) for name, digest in parent_sources.items() if digest == manifest['initial_review_sha256']]
    assert len(initial_paths) == 1 and load(initial_paths[0]) == load(parent_out / 'frozen_review.json')
    release_review = checked(R, parent_review['release_review_path'])
    require_hash(release_review, manifest['release_review_sha256'])
    from gpt_q4_delivery_policy import check_release
    check_release(load(release_review), manifest['initial_review_sha256'], complete['raw_validation_sha256'], prepared['config_sha256'])
    for name, digest in RUNTIME_SHA.items():
        require_hash(root / 'code' / name, digest)
    for item in manifest['files']:
        p = checked(root, item['path']); require_hash(p, item['sha256'])
        assert p.stat().st_size == item['bytes']; proof[rel(p)] = item['sha256']
    for item in cfg['members']:
        require_hash(checked(root / 'model', item['file']), item['sha256'])
    archive = checked(R, release['archive'])
    require_hash(archive, release['archive_sha256'])
    assert archive.parent == parent_out and archive.stat().st_size == release['bytes']
    for p in (release_path, archive, raw_reference, release_review, parent_out / 'VALIDATION_COMPLETE.json',
              parent_out / 'PREPARED.json', parent_out / 'RAW_VALIDATION.json', parent_out / 'SOURCE_MANIFEST.json',
              parent_out / 'frozen_review.json', Path(__file__), Path(__file__).with_name('gpt_q4_runtime_delivery_policy.py'),
              R / 'tests/gpt_q_runtime_delivery.py', R / 'tests/gpt_q_runtime_delivery_policy.py'):
        proof[rel(p)] = sha(p)
    return review, probe_root, chosen, dict(root=root, raw_reference=raw_reference, manifest=manifest,
               cfg=cfg, reviewed=parent_review), proof


def validate(torch, np, probe, helper, parent, root, mode, data_root):
    parent_impl = helper.runtime(parent['root'], 'q4_runtime_parent')
    variant_impl = helper.runtime(root, 'q4_runtime_variant')
    cfg = load(root / 'model/candidate.json')
    assert cfg == parent['cfg']
    parent_nets = [parent_impl.load_member(parent['root'] / 'model', m) for m in cfg['members']]
    variant_nets = [variant_impl.load_member(root / 'model', m) for m in cfg['members']]
    cpu_rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
    ids, groups, gray, si, valid_paths = probe.raw_valid(parent_impl, data_root)
    audit = helper.valid_audit(torch, np, probe, parent_impl, variant_impl, parent_nets, variant_nets,
              cfg, gray, ids, groups, si, parent['raw_reference'], root)
    timing_dir = root / 'timing_audit'; timing_dir.mkdir()
    modes = {mode: lambda g: variant_impl.infer_shared(variant_nets, g, cfg)}
    latency = probe.benchmark(torch, np, parent_impl, parent_nets, cfg, modes, valid_paths, timing_dir)
    assert all(x['exact'] for x in latency['arms'][mode]['bitwise_vs_original'])
    assert latency['final_prediction_files_byte_identical'][mode]
    rng = dict(cpu=torch.equal(cpu_rng, torch.get_rng_state()), cuda=torch.equal(cuda_rng, torch.cuda.get_rng_state()))
    capture = variant_impl._q_runtime_backend.capture_report()
    save(root / 'RNG_AND_CAPTURE_AUDIT.json', dict(rng_unchanged=rng, capture=capture))
    assert all(rng.values())
    assert latency['arms'][mode]['mean_ms'] < latency['arms']['original']['mean_ms'] * .95, 'New Q4 speedup below fixed 5%; no fallback'
    modes.clear(); variant_impl._q_runtime_backend.release()
    del parent_nets, variant_nets, modes
    gc.collect(); torch.cuda.empty_cache(); guard(60)
    output = root / 'submission.csv'; assert not output.exists()
    with (root / 'test_reproduction.log').open('x', encoding='utf-8') as log:
        subprocess.run([sys.executable, str(root / 'code/predict.py'), '--data-root', str(data_root),
                        '--model-dir', str(root / 'model'), '--out', str(output),
                        '--expected-csv', str(parent['root'] / 'submission.csv')], cwd=R,
                       stdout=log, stderr=subprocess.STDOUT, text=True, check=True,
                       timeout=max(1, GPU_DEADLINE - time.time() - 5))
    guard()
    reproduced = load(root / 'submission.reproduction.json')
    require_hash(output, parent['reviewed']['csv_sha256'])
    assert reproduced['byte_identical'] is True and reproduced['sha256'] == parent['reviewed']['csv_sha256']
    assert (reproduced['images'], reproduced['studies'], reproduced['rows']) == (2218, 1414, 14140)
    assert reproduced['config_sha256'] == parent['reviewed']['config_sha256']
    result = dict(status='VALIDATED_SINGLE_Q4_SAME_PREDICTIONS_RUNTIME', mode=mode, raw_validation=audit,
           latency=latency, rng_unchanged=rng, capture=capture, test_reproduction=reproduced,
           parent_manifest_sha256=parent['reviewed']['manifest_sha256'], csv_sha256=sha(output),
           completed=datetime.now().astimezone().isoformat(), job=os.environ['SLURM_JOB_ID'],
           T4_compliance_proven=False, no_new_accuracy_candidate=True, no_online_score_claim=True)
    save(root / 'VALIDATED.json', result)
    return result


def pack(helper, root, parent, report, build, review_path, probe_root, source_sha):
    assert time.time() < PACK_DEADLINE
    files = helper.file_records(root)
    size = sum(x['bytes'] for x in files); assert size <= 500000000
    manifest = dict(candidate=root.name, candidate_id=parent['cfg']['candidate_id'], recipe=RECIPE,
        status='VERIFIED_SINGLE_Q4_SAME_PREDICTIONS_RUNTIME_ONLINE_UNTESTED', recommend=False, online_score=None,
        no_new_accuracy_candidate=True, parent_root=rel(parent['root']),
        parent_manifest_sha256=parent['reviewed']['manifest_sha256'], csv_sha256=parent['reviewed']['csv_sha256'],
        parent_full_reports=parent['manifest']['full_reports'], parent_raw_validation=parent['manifest']['raw_validation'],
        parent_provenance=parent['manifest']['provenance'], runtime_review_sha256=sha(review_path),
        probe_summary_sha256=sha(probe_root / 'SUMMARY.json'), source_manifest_sha256=source_sha,
        runtime_build=build, runtime_validation=report, files=files, loaded_model_code_license_bytes=size,
        T4_compliance_proven=False, no_online_score_claim=True,
        source_git_head=subprocess.check_output(['git','-c','user.name=Codex','-c','user.email=codex@openai.com',
                    'rev-parse','HEAD'], cwd=R, text=True).strip(),
        limitations=['Same Q4 CSV; this is not an additional accuracy candidate', 'No online gain guarantee',
                     'Valid-only RTX5090 timing is not official T4 certification'])
    save(root / 'candidate_manifest.json', manifest); save(root / 'FILES_SHA256.json', files)
    (root / 'README.txt').write_text('Single Q4 same-predictions runtime derivative. Preserve original parent package.\n'
         f'Runtime: {report["mode"]}. Exact Q4 CSV SHA256 {parent["reviewed"]["csv_sha256"]}. No new accuracy candidate.\n'
         'python code/predict.py --data-root /path/to/extracted --model-dir model --out reproduced.csv --expected-csv submission.csv\n'
         '100x3 timing uses fixed official-valid images on RTX5090; T4 <=100ms is unverified.\n', encoding='utf-8')
    archive = root.parent / ('DEPLOY_RUNTIME_' + root.name + '.zip')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for item in files:
            assert time.time() < PACK_DEADLINE
            z.write(root / item['path'], item['path'])
        for name in ('submission.csv','candidate_manifest.json','FILES_SHA256.json','README.txt'):
            z.write(root / name, name)
        unpacked = sum(x.file_size for x in z.infolist()); assert unpacked <= 500000000
    return dict(candidate=root.name, candidate_id=parent['cfg']['candidate_id'], archive=rel(archive),
            bytes=archive.stat().st_size, archive_sha256=sha(archive), unpacked_bytes=unpacked,
            manifest_sha256=sha(root / 'candidate_manifest.json'), csv_sha256=sha(root / 'submission.csv'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--review', required=True); ap.add_argument('--output', required=True)
    ap.add_argument('--data-root', type=Path, default=Path('/home/scc/pb24010438/projects/cxr-data/extracted'))
    a = ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'All GPU verification uses authorized Slurm'
    review_path, out = checked(R,a.review), checked(R,a.output)
    assert out.is_relative_to(R / 'results/gpt_20261101_q') and not out.exists()
    guard(); out.mkdir(parents=True)
    try:
        require_hash(R / 'tests/gpt_q_runtime_delivery.py', HELPER_SHA)
        require_hash(R / 'tests/gpt_q_runtime_delivery_policy.py', HELPER_POLICY_SHA)
        require_hash(R / 'tests/gpt_q4_delivery.py', Q4_DELIVERY_SHA)
        require_hash(R / 'tests/gpt_q4_delivery_policy.py', Q4_POLICY_SHA)
        helper = import_file(R / 'tests/gpt_q_runtime_delivery.py', 'q4_runtime_locked_helper')
        helper.GPU_DEADLINE = GPU_DEADLINE
        review, probe_root, chosen, parent, proof = proofs(review_path, helper)
        base_ms = load(probe_root / 'LATENCY.json')['arms']['original']['mean_ms']
        required = 5662 * max(.12,base_ms/1000,parent['manifest']['latency']['mean_ms']/1000)*1.25+180
        guard(required)
        import numpy as np
        import torch
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        torch.set_num_threads(1)
        probe_path = R / 'tests/gpt_q_runtime_probe.py'
        probe = import_file(probe_path,'q4_runtime_locked_probe'); probe.DEADLINE=GPU_DEADLINE
        env = helper.environment(torch); old_env=load(probe_root / 'ENVIRONMENT.json')
        assert all(env[k] == old_env[k] for k in env), 'Probe device/software/backend environment changed'
        save(out / 'ENVIRONMENT.json',env); save(out / 'SOURCE_MANIFEST.json',proof); save(out / 'frozen_review.json',review)
        save(out / 'TIMING_ADMISSION.json',dict(required_seconds=required, gpu_deadline='2026-11-01T19:25:00+08:00',
             pack_deadline='2026-11-01T19:35:00+08:00',final_pack_reserve_seconds=600,selected_mode=chosen,
             admitted=datetime.now().astimezone().isoformat()))
        root=out / parent['cfg']['candidate_id']
        build=helper.build(parent['root'],root,chosen,probe_path.read_text(encoding='utf-8'))
        save(root / 'BUILD.json',build)
        report=validate(torch,np,probe,helper,parent,root,chosen,a.data_root)
        guard()
        for path,digest in proof.items():
            require_hash(checked(R,path),digest)
        delivery=pack(helper,root,parent,report,build,review_path,probe_root,sha(out / 'SOURCE_MANIFEST.json'))
        save(out / 'Q4_RUNTIME_RELEASE_COMPLETE.json',dict(status='COMPLETE_SINGLE_SAME_PREDICTIONS_RUNTIME',
             delivery=delivery,selected_mode=chosen,parent_release_complete_sha256=review['parent_release_complete_sha256'],
             review_sha256=sha(review_path),online_submission_performed=False,recommend=False,
             completed=datetime.now().astimezone().isoformat(),job=os.environ['SLURM_JOB_ID'],
             T4_compliance_proven=False,no_new_accuracy_candidate=True))
        print('Q4_RUNTIME_DELIVERY_COMPLETE',sha(out / 'Q4_RUNTIME_RELEASE_COMPLETE.json'),flush=True)
    except BaseException:
        (out / 'Q4_RUNTIME_DELIVERY_FAILURE.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise


if __name__=='__main__':
    main()
