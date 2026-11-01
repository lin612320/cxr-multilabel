"""One separately reviewed original-seven train-prior candidate; no fitting.

Two stages: prepare-valid (no test) and explicitly reviewed release. Original
runtime only. No graph implementation is enabled or claimed by this runner.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

from gpt_q_delivery_policy import RUNTIME_SHA256, TABLE_SHA256, check_csv, inside, require_hash, sha, weights
from gpt_q_unweight_delivery_policy import RECIPE, REVIEW_FILES, UNWEIGHT_SOURCE_SHA, check_evidence, check_release, patch_predict

R = Path(__file__).resolve().parents[1]
PACK_DEADLINE = datetime.fromisoformat('2026-11-01T19:35:00+08:00').timestamp()
GPU_DEADLINE = PACK_DEADLINE - 600
OLD_RUNTIME = R / 'results/gpt_20261031_m/deploy/seven_global_int8'
COMPACT_POOL = R / 'results/gpt_20261031_m/legacy_audit/compact_pool'
COMPACT_AUDIT = R / 'results/gpt_20261031_m/legacy_audit/summary.json'
RAW_REFERENCE = R / 'results/gpt_20261031_m/deploy/raw_valid_resume_predictions.npz'
CACHE_REFERENCE = R / 'results/gpt_20261031_n/runtime_audit/full_fp32_cache32.npz'
RAW_REFERENCE_SHA = 'de54c445dc7f72e7eab667b6919fff5098d61bc7538472c85cc25b41f2ef17c9'
COMPACT_AUDIT_SHA = 'fca4ffc35407f37b7dd8a026faf57a572773b44617c857a738296340bab84968'
DELIVERY_HELPER_SHA = 'fb09e7e4180acc11ab38ad4086199331878422c6226fb729a7504ea83f7c6fc1'
DELIVERY_POLICY_SHA = 'b231c70f13021c5c4c9a3b4d28541fa584447a8dd906899a534856229cfbce15'


def guard(reserve=0):
    assert time.time() + reserve < GPU_DEADLINE, 'GPU guard 19:25; ten minutes reserved for final packing to19:35'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def rel(path):
    p = Path(path).resolve()
    return str(p.relative_to(R)) if p.is_relative_to(R) else str(p)


def source_path(value):
    p = Path(value)
    return p.resolve() if p.is_absolute() else inside(R, value)


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def runtime(root, name):
    for key in ('model', 'utils', 'q_train_prior'):
        sys.modules.pop(key, None)
    sys.path.insert(0, str(root / 'code'))
    module = import_file(root / 'code/predict.py', name)
    for key in ('model', 'utils'):
        assert Path(sys.modules[key].__file__).resolve().parent == (root / 'code').resolve()
    return module


def verify_experiment(review_path):
    import numpy as np
    review = load(review_path)
    experiment = inside(R, review['experiment_root'])
    assert experiment == R / 'results/gpt_20261101_q/train_prior_inverse'
    assert set(review['experiment_files_sha256']) == REVIEW_FILES
    proofs = {rel(review_path): sha(review_path)}
    for name, digest in review['experiment_files_sha256'].items():
        require_hash(experiment / name, digest)
        proofs[rel(experiment / name)] = digest
    assert not (experiment / 'NOT_EVALUATED.json').exists()
    summary, defined = load(experiment / 'summary.json'), load(experiment / 'defined_training_weights.json')
    check_evidence(summary, defined, review)
    assert not (experiment.parent / ('Q_UNWEIGHT_FAILURE_' + str(summary['job']) + '.txt')).exists()
    finished = load(experiment / 'FINISHED.json')
    assert finished == dict(status='COMPLETE', summary_sha256=sha(experiment / 'summary.json'),
                            official_valid_sha256=sha(experiment / 'official_valid.npz'),
                            oof_sha256=sha(experiment / 'full_fusion_oof.npz'))
    for key, name in (('source_manifest_sha256', 'source_manifest.json'), ('input_manifest_sha256', 'input_manifest.json'),
                      ('training_weight_manifest_sha256', 'defined_training_weights.json')):
        assert summary[key] == sha(experiment / name)
    sources, inputs = load(experiment / 'source_manifest.json'), load(experiment / 'input_manifest.json')
    for p, digest in UNWEIGHT_SOURCE_SHA.items():
        assert sources[p] == digest
    for p, digest in {**sources, **inputs}.items():
        guard()
        require_hash(source_path(p), digest)
        proofs[p] = digest
    for p, digest in sources.items():
        assert inputs[p] == digest
    require_hash(R / 'ops/perclass_w02.json', TABLE_SHA256)
    require_hash(COMPACT_AUDIT, COMPACT_AUDIT_SHA)
    require_hash(RAW_REFERENCE, RAW_REFERENCE_SHA)
    require_hash(R / 'tests/gpt_q_delivery.py', DELIVERY_HELPER_SHA)
    require_hash(R / 'tests/gpt_q_delivery_policy.py', DELIVERY_POLICY_SHA)
    for name, digest in RUNTIME_SHA256.items():
        require_hash(OLD_RUNTIME / 'code' / name, digest)
        proofs[rel(OLD_RUNTIME / 'code' / name)] = digest
    policy = import_file(R / 'tests/gpt_q_unweight_policy.py', 'q_unweight_delivery_frozen_policy')
    table = load(R / 'ops/perclass_w02.json')['per_class_members']
    names = policy.validate_original_table(table)
    prod = defined['production']
    reconstructed = policy.pos_weight_from_counts(prod['images'], prod['positive_image_counts'])
    np.testing.assert_array_equal(reconstructed, np.asarray(prod['weights'], dtype=np.float64))
    assert hashlib.sha256(reconstructed.astype(np.float32).tobytes()).hexdigest() == prod['weight_fp32_bytes_sha256']
    old_items = {x['id']: x for x in load(OLD_RUNTIME / 'model/candidate.json')['members']}
    assert sorted(old_items) == names
    audit = load(COMPACT_AUDIT)['models']
    for name in names:
        path = OLD_RUNTIME / 'model' / old_items[name]['file']
        require_hash(path, old_items[name]['sha256'])
        proofs[rel(path)] = old_items[name]['sha256']
        require_hash(COMPACT_POOL / (name + '.pth'), audit[name]['exported_sha256'])
        proofs[rel(COMPACT_POOL / (name + '.pth'))] = audit[name]['exported_sha256']
    for p in (COMPACT_AUDIT, RAW_REFERENCE, OLD_RUNTIME / 'model/candidate.json',
              R / 'ops/perclass_w02.json', R / 'tests/gpt_q_delivery.py', R / 'tests/gpt_q_delivery_policy.py',
              Path(__file__), Path(__file__).with_name('gpt_q_unweight_delivery_policy.py')):
        proofs[rel(p)] = sha(p)
    assert rel(CACHE_REFERENCE) in inputs
    candidate_id = review['candidate_id']
    assert re.fullmatch(r'q_[a-z0-9_]+', candidate_id)
    return review, experiment, summary, defined, policy, table, names, old_items, audit, proofs


def cache_reference_check(np, policy, table, defined, experiment, summary):
    from gpt_m_valid_metrics import evaluate
    cached, expected = np.load(CACHE_REFERENCE, allow_pickle=False), np.load(experiment / 'official_valid.npz', allow_pickle=False)
    for key in ('study_ids', 'y'):
        np.testing.assert_array_equal(cached[key], expected[key])
    names = policy.validate_original_table(table)
    members = {name: cached[name] for name in names}
    w = defined['production']['weights']
    base = policy.fuse_study_members(members, table).astype(np.float32)
    candidate = policy.fuse_study_members(members, table, {name: w for name in names}).astype(np.float32)
    assert np.array_equal(base.view(np.uint8), expected['baseline'].view(np.uint8))
    assert np.array_equal(candidate.view(np.uint8), expected['candidate'].view(np.uint8))
    report = evaluate(expected['y'], base, candidate, expected['groups'])
    assert report == summary['full_report'], 'Cached complete fusion report did not reproduce exactly'
    return dict(cache_baseline_candidate_bitwise=True, complete_score_report_exact=True, report=report,
                cache_reference_sha256=sha(CACHE_REFERENCE), experiment_prediction_sha256=sha(experiment / 'official_valid.npz'))


def round_six(np, value):
    return np.asarray([[float(format(float(x), '.6f')) for x in row] for row in value], dtype=np.float64)


def rounding_ties(np, original, rounded):
    return dict(original_unique_per_class=[int(len(np.unique(original[:, c]))) for c in range(10)],
                csv_unique_per_class=[int(len(np.unique(rounded[:, c]))) for c in range(10)],
                lost_distinct_values_per_class=[int(len(np.unique(original[:, c])) - len(np.unique(rounded[:, c]))) for c in range(10)])


def prepare_valid(review_path, out, data_root, helper):
    import numpy as np
    from gpt_m_valid_metrics import evaluate
    guard(600)
    assert not out.exists()
    out.mkdir(parents=True)
    data = verify_experiment(review_path)
    review, experiment, summary, defined, policy, table, names, old_items, audit, proofs = data
    guard(480)
    cache_check = cache_reference_check(np, policy, table, defined, experiment, summary)
    save(out / 'SOURCE_MANIFEST.json', proofs)
    save(out / 'frozen_review.json', review)
    save(out / 'CACHE_REFERENCE_AUDIT.json', cache_check)
    root = out / review['candidate_id']
    (root / 'model').mkdir(parents=True)
    for name in ('code', 'licenses'):
        shutil.copytree(OLD_RUNTIME / name, root / name, ignore=shutil.ignore_patterns('__pycache__'))
    for name in names:
        shutil.copy2(OLD_RUNTIME / 'model' / old_items[name]['file'], root / 'model' / (name + '.pth'))
    shutil.copy2(R / 'ops/perclass_w02.json', root / 'model/perclass_w02.json')
    shutil.copy2(experiment / 'defined_training_weights.json', root / 'model/defined_training_weights.json')
    shutil.copy2(R / 'tests/gpt_q_unweight_policy.py', root / 'code/q_train_prior.py')
    original_predict = (root / 'code/predict.py').read_text(encoding='utf-8')
    (root / 'code/predict.py').write_text(patch_predict(original_predict), encoding='utf-8', newline='\n')
    cfg = dict(candidate_id=review['candidate_id'], form=review['candidate_id'], batch_size=1, fusion='probability',
               norm={'mean': .492905, 'std': .293502},
               members=[dict(id=name, kind='standard', file=name + '.pth', sha256=sha(root / 'model' / (name + '.pth'))) for name in names],
               weights=weights(table, names), per_class_members=table, original_table_sha256=TABLE_SHA256,
               score_transform_recipe=RECIPE, defined_train_prior_weights=defined['production']['weights'],
               training_weight_manifest_sha256=sha(experiment / 'defined_training_weights.json'),
               arithmetic='after study mean: member transform and per-class mean float64; final fusion float32; CSV six decimals',
               legacy_actual_weight_equivalence_claimed=False, exact_posterior_recovery_claimed=False,
               graph_enabled=False, frozen_before_test=True)
    save(root / 'model/candidate.json', cfg)
    files = helper.files_record(root)
    assert sum(x['bytes'] for x in files) <= 500000000
    save(out / 'PREPARED.json', dict(candidate=review['candidate_id'], initial_review_sha256=sha(review_path),
                                   source_manifest_sha256=sha(out / 'SOURCE_MANIFEST.json'),
                                   config_sha256=sha(root / 'model/candidate.json'), files=files,
                                   experiment_summary_sha256=sha(experiment / 'summary.json'), no_test_access=True))
    impl = runtime(OLD_RUNTIME, 'q_train_prior_original_runtime')
    ids, groups, gray, si = helper.raw_set(impl, data_root, 'valid')
    assert len(ids) == 859 and len(gray) == 1422 and len(set(groups)) == 228
    expected = np.load(experiment / 'official_valid.npz', allow_pickle=False)
    np.testing.assert_array_equal(expected['study_ids'], ids)
    np.testing.assert_array_equal(expected['groups'], groups)
    entries = [(root / 'model' / item['file'], item) for item in cfg['members']]
    unquantized_w = next(name for name in names if name.startswith('w02_'))
    w_item = dict(id=unquantized_w, kind='standard', file=unquantized_w + '.pth', sha256=audit[unquantized_w]['exported_sha256'])
    entries.append((COMPACT_POOL / w_item['file'], w_item))
    predictions = helper.infer_unique(impl, entries, cfg, gray, si, len(ids), out / 'raw_member_predictions')
    rawref = np.load(RAW_REFERENCE, allow_pickle=False)
    for key, value in (('study_ids', ids), ('groups', groups), ('y', expected['y'])):
        np.testing.assert_array_equal(rawref[key], value)
    packed_members = {m['id']: predictions[m['sha256']] for m in cfg['members']}
    raw_members = dict(packed_members)
    raw_members[unquantized_w] = predictions[w_item['sha256']]
    for name in names:
        assert np.array_equal(packed_members[name].view(np.uint8), rawref['quant_' + name].view(np.uint8)), name
        assert np.array_equal(raw_members[name].view(np.uint8), rawref['original_' + name].view(np.uint8)), name
    prior = {name: defined['production']['weights'] for name in names}
    baseline_raw = impl.fuse([raw_members[name] for name in names], cfg)
    baseline_packed = impl.fuse([packed_members[name] for name in names], cfg)
    transformed_raw = policy.fuse_study_members(raw_members, table, prior).astype(np.float32)
    transformed_packed = policy.fuse_study_members(packed_members, table, prior).astype(np.float32)
    portable = runtime(root, 'q_train_prior_portable_runtime')
    actual_packed = portable.fuse([packed_members[name] for name in names], cfg)
    assert actual_packed.dtype == np.float32
    assert np.array_equal(actual_packed.view(np.uint8), transformed_packed.view(np.uint8))
    rounded_original, rounded_packed_base, rounded_candidate = [round_six(np, x) for x in (baseline_raw, baseline_packed, transformed_packed)]
    y = expected['y']
    pairs = {
        'raw_unquantized_transform_vs_original_raw': (baseline_raw, transformed_raw),
        'packed_transform_vs_matched_packed_original': (baseline_packed, transformed_packed),
        'packed_transform_vs_original_raw': (baseline_raw, transformed_packed),
        'raw_baseline_vs_cache_FP32_baseline': (expected['baseline'], baseline_raw),
        'raw_unquantized_transform_vs_cache_FP32_transform': (expected['candidate'], transformed_raw),
        'packed_transform_vs_raw_unquantized_transform': (transformed_raw, transformed_packed),
        'actual_6dp_candidate_vs_6dp_original_raw': (rounded_original, rounded_candidate),
        'actual_6dp_candidate_vs_6dp_matched_packed_original': (rounded_packed_base, rounded_candidate),
        'candidate_rounding_effect': (transformed_packed, rounded_candidate),
        'original_raw_rounding_effect': (baseline_raw, rounded_original),
        'matched_packed_original_rounding_effect': (baseline_packed, rounded_packed_base),
    }
    reports = {name: evaluate(y, a, b, groups) for name, (a, b) in pairs.items()}
    report = dict(status='RAW_VALIDATED_RELEASE_REVIEW_REQUIRED', recipe=RECIPE,
                  cache_reference=cache_check, all_raw_original_and_packed_member_references_exact=True,
                  portable_study_fusion_bitwise_matches_frozen_formula=True, reports=reports,
                  candidate_six_decimal_ties=rounding_ties(np, transformed_packed, rounded_candidate),
                  original_raw_six_decimal_ties=rounding_ties(np, baseline_raw, rounded_original),
                  storage_transform_max_abs=float(np.max(np.abs(transformed_packed - transformed_raw))),
                  cache_to_raw_transform_max_abs=float(np.max(np.abs(transformed_raw - expected['candidate']))),
                  no_test_access=True, no_submission_csv=True, recommend=False,
                  precision='Exactly six decimal CSV; no precision/epsilon/temperature scan',
                  raw_precision_caveat='N2 cache uses FP32 models/cache32; raw compact uses FP16 Conv/Linear; packed adds stored int8 w02. Differences are measured, never forced equal.',
                  initial_review_sha256=sha(review_path), config_sha256=sha(root / 'model/candidate.json'),
                  experiment_summary_sha256=sha(experiment / 'summary.json'))
    save(out / 'RAW_VALIDATION.json', report)
    np.savez_compressed(out / 'raw_valid.npz', study_ids=ids, groups=groups, y=y,
                        original_raw=baseline_raw, packed_original=baseline_packed,
                        raw_unquantized_candidate=transformed_raw, packed_candidate=transformed_packed,
                        actual_six_decimal_candidate=rounded_candidate,
                        six_decimal_original_raw=rounded_original, six_decimal_packed_original=rounded_packed_base)
    save(out / 'VALIDATION_COMPLETE.json', dict(raw_validation_sha256=sha(out / 'RAW_VALIDATION.json'),
          predictions_sha256=sha(out / 'raw_valid.npz'), prepared_sha256=sha(out / 'PREPARED.json'),
          job=os.environ['SLURM_JOB_ID'], completed=datetime.now().astimezone().isoformat(), no_test_access=True))
    print('Q_UNWEIGHT_RAW_VALIDATED', json.dumps(reports['actual_6dp_candidate_vs_6dp_original_raw']), flush=True)


def verify_prepared(review_path, out):
    data = verify_experiment(review_path)
    prepared = load(out / 'PREPARED.json')
    assert prepared['initial_review_sha256'] == sha(review_path)
    assert load(out / 'frozen_review.json') == data[0]
    require_hash(out / 'SOURCE_MANIFEST.json', prepared['source_manifest_sha256'])
    for path, digest in load(out / 'SOURCE_MANIFEST.json').items():
        guard()
        require_hash(source_path(path), digest)
    root = inside(out, prepared['candidate'])
    require_hash(root / 'model/candidate.json', prepared['config_sha256'])
    for item in prepared['files']:
        require_hash(inside(root, item['path']), item['sha256'])
    complete = load(out / 'VALIDATION_COMPLETE.json')
    require_hash(out / 'RAW_VALIDATION.json', complete['raw_validation_sha256'])
    require_hash(out / 'raw_valid.npz', complete['predictions_sha256'])
    require_hash(out / 'PREPARED.json', complete['prepared_sha256'])
    return data, prepared, root


def fixed_valid_timing(impl, data_root, out):
    directory = Path(data_root) / 'cxr_first'
    index = impl.index_images(directory / 'valid')
    rows = impl.read_meta_csv(directory / 'valid.csv')
    paths = sorted({index[row['Dicom_id']].resolve() for row in rows}, key=str)
    assert len(paths) == 1422 and len({p.stem for p in paths[:105]}) == 105
    base = out / 'fixed_valid_timing_inputs'
    records = dict(source_split='official_valid', selection='sort unique valid paths; first5 warmup then100 measured',
                   test_accessed=False, official_timing_sample=False)
    for name, selected in (('warmup5', paths[:5]), ('images100', paths[5:105])):
        target = base / name
        target.mkdir(parents=True)
        records[name] = []
        for path in selected:
            (target / path.name).symlink_to(path)
            records[name].append(dict(path=str(path), sha256=sha(path)))
    save(base / 'BENCHMARK_INPUTS.json', records)
    return base


def release(review_path, release_review_path, out, data_root, helper):
    import numpy as np
    import torch
    guard(900)
    data, prepared, root = verify_prepared(review_path, out)
    review, experiment, summary, defined, policy, table, names, old_items, audit, proofs = data
    release_review = load(release_review_path)
    check_release(release_review, sha(review_path), sha(out / 'RAW_VALIDATION.json'), prepared['config_sha256'])
    raw_report = load(out / 'RAW_VALIDATION.json')
    assert raw_report['all_raw_original_and_packed_member_references_exact'] is True
    assert raw_report['portable_study_fusion_bitwise_matches_frozen_formula'] is True
    assert not (root / 'submission.csv').exists() and not (out / 'test_member_predictions').exists()
    cfg = load(root / 'model/candidate.json')
    impl = runtime(OLD_RUNTIME, 'q_train_prior_release_original_runtime')
    ids, groups, gray, si = helper.raw_set(impl, data_root, 'test')
    assert len(ids) == 1414 and len(gray) == 2218
    entries = [(root / 'model' / item['file'], item) for item in cfg['members']]
    predictions = helper.infer_unique(impl, entries, cfg, gray, si, len(ids), out / 'test_member_predictions')
    p = policy.fuse_study_members({m['id']: predictions[m['sha256']] for m in cfg['members']}, table,
                                  {name: defined['production']['weights'] for name in names}).astype(np.float32)
    with (root / 'submission.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\r\n')
        writer.writerow(['Subject_id', 'Study_id', 'Predict_class', 'Probability'])
        for i, study in enumerate(ids):
            for c in range(10):
                writer.writerow([groups[i], study, c + 1, format(p[i, c], '.6f')])
    csv_audit = check_csv(root / 'submission.csv', ids, groups)
    np.savez_compressed(out / 'test_fusion.npz', study_ids=ids, groups=groups, probs=p)
    helper.run_child([sys.executable, str(root / 'code/predict.py'), '--data-root', str(data_root),
                      '--model-dir', str(root / 'model'), '--out', str(root / 'submission_reproduced.csv'),
                      '--expected-csv', str(root / 'submission.csv')], root / 'raw_reproduction.log')
    reproduced = load(root / 'submission_reproduced.reproduction.json')
    assert reproduced['byte_identical'] is True and reproduced['sha256'] == csv_audit['sha256']
    check_csv(root / 'submission_reproduced.csv', ids, groups)
    timing_inputs = fixed_valid_timing(impl, data_root, out)
    helper.run_child([sys.executable, str(root / 'code/cost.py'), '--images-dir', str(timing_inputs / 'images100'),
                      '--warmup-dir', str(timing_inputs / 'warmup5'), '--model-dir', str(root / 'model'),
                      '--out', str(root / 'latency.json')], root / 'latency.log')
    latency = load(root / 'latency.json')
    assert (latency['batch_size'], latency['samples'], latency['rounds'], latency['warmup_images']) == (1, 100, 3, 5)
    guard()
    files = helper.files_record(root)
    assert files == prepared['files'], 'Frozen runtime/model/config changed during validation'
    for path, digest in proofs.items():
        require_hash(source_path(path), digest)
    size = sum(x['bytes'] for x in files)
    assert size <= 500000000
    manifest = dict(candidate=cfg['candidate_id'], candidate_id=cfg['candidate_id'], recipe=RECIPE,
                    status='VERIFIED_EXPLORATORY_TRAIN_PRIOR_CANDIDATE_ONLINE_UNTESTED', online_score=None,
                    recommend=False, initial_review_sha256=sha(review_path), release_review_sha256=sha(release_review_path),
                    experiment_summary_sha256=sha(experiment / 'summary.json'), full_and_oof_reports=summary,
                    raw_validation=raw_report, training_weight_manifest_sha256=sha(experiment / 'defined_training_weights.json'),
                    csv=csv_audit, raw_reproduction=reproduced, latency=latency,
                    timing_cohort=dict(source='official_valid', official_timing_sample=False,
                                       sha256=sha(timing_inputs / 'BENCHMARK_INPUTS.json')),
                    T4_compliance_proven=False, graph_enabled=False,
                    arithmetic=cfg['arithmetic'], model_count=7, loaded_model_code_license_bytes=size, files=files,
                    source_git_head=subprocess.check_output(['git', '-c', 'user.name=Codex', '-c', 'user.email=codex@openai.com',
                                                             'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
                    limitations=['Fixed TRAIN-prior-inspired transform; not exact historical loss/posterior inversion',
                                 'Cache/FP16/int8/6dp effects separately audited', 'Repeated validation is exploratory',
                                 'No proved online gain', '5090/valid timing is not official T4 certification'])
    save(root / 'candidate_manifest.json', manifest)
    save(root / 'FILES_SHA256.json', files)
    (root / 'README.txt').write_text(
        'Round Q fixed original-seven training-prior score transform. Captain submits; no guarantee of gain.\n'
        'Transform is after per-member study means. Float64 transform/mean, final float32, six-decimal CSV.\n'
        'python code/predict.py --data-root /path/to/extracted --model-dir model --out reproduced.csv --expected-csv submission.csv\n'
        'python code/cost.py --images-dir /path/to/images100 --warmup-dir /path/to/warmup5 --model-dir model --out latency.json\n'
        'No graph mode in this package. T4 compliance is unproven.\n'
        f'CSV SHA256 {csv_audit["sha256"]}\n', encoding='utf-8')
    archive = out / ('DEPLOY_' + cfg['candidate_id'] + '.zip')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for item in files:
            assert time.time() < PACK_DEADLINE
            z.write(root / item['path'], item['path'])
        for name in ('submission.csv', 'candidate_manifest.json', 'FILES_SHA256.json', 'README.txt'):
            z.write(root / name, name)
        unpacked = sum(x.file_size for x in z.infolist())
        assert unpacked <= 500000000
    save(out / 'RELEASE_COMPLETE.json', dict(status='COMPLETE', candidate=cfg['candidate_id'],
                 archive=rel(archive), archive_sha256=sha(archive), archive_bytes=archive.stat().st_size,
                 unpacked_bytes=unpacked, manifest_sha256=sha(root / 'candidate_manifest.json'), csv_sha256=csv_audit['sha256'],
                 online_submission_performed=False, recommend=False, graph_enabled=False,
                 completed=datetime.now().astimezone().isoformat(), job=os.environ['SLURM_JOB_ID']))
    print('Q_UNWEIGHT_CANDIDATE_DELIVERED', csv_audit['sha256'], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('prepare-valid', 'release'), required=True)
    ap.add_argument('--review', required=True)
    ap.add_argument('--release-review')
    ap.add_argument('--output', required=True)
    ap.add_argument('--data-root', type=Path, default=Path('/home/scc/pb24010438/projects/cxr-data/extracted'))
    args = ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'No GPU or dataset processing on login/local host'
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    guard()
    sys.path.insert(0, str(R))
    require_hash(R / 'tests/gpt_q_delivery.py', DELIVERY_HELPER_SHA)
    helper = import_file(R / 'tests/gpt_q_delivery.py', 'q_unweight_delivery_locked_generic_helpers')
    helper.DEADLINE = GPU_DEADLINE
    review_path, out = inside(R, args.review), inside(R, args.output)
    assert out.is_relative_to(R / 'results/gpt_20261101_q') and out != R / 'results/gpt_20261101_q'
    try:
        if args.phase == 'prepare-valid':
            prepare_valid(review_path, out, args.data_root, helper)
        else:
            assert args.release_review
            release(review_path, inside(R, args.release_review), out, args.data_root, helper)
    except BaseException:
        if out.exists():
            (out / ('Q_UNWEIGHT_DELIVERY_FAILURE_' + args.phase + '_' + datetime.now().strftime('%H%M%S') + '.txt')).write_text(traceback.format_exc(), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
