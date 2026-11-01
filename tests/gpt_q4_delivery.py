"""Independent Q4 single-candidate raw validation and delivery; no inference hook."""
import argparse
import csv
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
from gpt_q4_delivery_policy import ARTIFACTS, CONTROL_SUMMARY_SHA, Q4_MECHANISM_SHA, Q4_TRAIN_SHA, RECIPE, check_release, check_review

R = Path(__file__).resolve().parents[1]
PACK_DEADLINE = datetime.fromisoformat('2026-11-01T19:35:00+08:00').timestamp()
GPU_DEADLINE = PACK_DEADLINE - 600
EXPERIMENT = R / 'results/gpt_20261101_q/head_dropout_full'
CONTROL = R / 'results/gpt_20261101_q/full_screen'
OLD_RUNTIME = R / 'results/gpt_20261031_m/deploy/seven_global_int8'
POOL = R / 'results/gpt_20261031_m/legacy_audit/compact_pool'
AUDIT = R / 'results/gpt_20261031_m/legacy_audit/summary.json'
RAW_REF = R / 'results/gpt_20261031_m/deploy/raw_valid_resume_predictions.npz'
HELPER_SHA = 'fb09e7e4180acc11ab38ad4086199331878422c6226fb729a7504ea83f7c6fc1'
POLICY_SHA = 'b231c70f13021c5c4c9a3b4d28541fa584447a8dd906899a534856229cfbce15'
GENERIC_RAW_SHA = 'eb638d0e88a771385d233b51b60f5713d949607b303f27f54dd35bf3962dbb61'
RAW_REF_SHA = 'de54c445dc7f72e7eab667b6919fff5098d61bc7538472c85cc25b41f2ef17c9'
AUDIT_SHA = 'fca4ffc35407f37b7dd8a026faf57a572773b44617c857a738296340bab84968'


def guard(reserve=0):
    assert time.time() + reserve < GPU_DEADLINE, 'GPU cutoff19:25 preserves ten-minute packaging reserve'


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def save(p, value):
    p = Path(p)
    assert not p.exists(), p
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def rel(p):
    return str(Path(p).resolve().relative_to(R))


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def sources(review_path):
    review = load(review_path)
    assert set(review['artifacts_sha256']) == ARTIFACTS
    proof = {rel(review_path): sha(review_path)}
    for name, digest in review['artifacts_sha256'].items():
        require_hash(EXPERIMENT / name, digest)
        proof[rel(EXPERIMENT / name)] = digest
    summary, full = load(EXPERIMENT / 'summary.json'), load(CONTROL / 'summary.json')
    require_hash(CONTROL / 'summary.json', CONTROL_SUMMARY_SHA)
    require_hash(CONTROL / 'full_fusion_valid.npz', review['control_predictions_sha256'])
    require_hash(R / 'tests/gpt_q4_mechanism.py', Q4_MECHANISM_SHA)
    require_hash(R / 'tests/gpt_q4_train.py', Q4_TRAIN_SHA)
    finished = load(EXPERIMENT / 'FINISHED.json')
    assert finished == dict(status='COMPLETE', summary_sha256=sha(EXPERIMENT / 'summary.json'), job=summary['job'])
    assert not (EXPERIMENT.parent / ('Q4_FULL_FAILURE_' + str(summary['job']) + '.txt')).exists()
    assert load(EXPERIMENT / 'train/complete.json') == summary['training']
    require_hash(EXPERIMENT / 'source_manifest.json', summary['source_manifest_sha256'])
    cfgpath = R / 'tests/gpt_q4_configs/w02_full.json'
    cfg, native = load(cfgpath), load(R / 'tests/gpt_q_configs/w02_control.json')
    check_review(summary, full, cfg, native, review)
    check = load(EXPERIMENT / 'control_reference.json')
    assert check['summary_sha256'] == CONTROL_SUMMARY_SHA and check['record'] == full['training']['w02_control']
    require_hash(CONTROL / 'w02_control/heldout_official.npz', check['heldout_sha256'])
    assert load(EXPERIMENT / 'smoke.json')['status'] == 'PASS'
    for path, digest in load(EXPERIMENT / 'source_manifest.json').items():
        guard()
        require_hash(inside(R, path), digest)
        proof[path] = digest
    record, control = summary['training'], full['training']['w02_control']
    assert record['checkpoint'] == rel(EXPERIMENT / 'train/epoch_06.pth')
    for rec in (record, control):
        require_hash(inside(R, rec['checkpoint']), rec['checkpoint_sha256'])
        proof[rec['checkpoint']] = rec['checkpoint_sha256']
    require_hash(cfgpath, record['config_sha256'])
    require_hash(EXPERIMENT / 'train/val_pred.npz', record['prediction_sha256'])
    assert load(CONTROL / 'w02_control/complete.json') == control
    require_hash(R / 'ops/perclass_w02.json', TABLE_SHA256)
    require_hash(AUDIT, AUDIT_SHA)
    require_hash(RAW_REF, RAW_REF_SHA)
    table = load(R / 'ops/perclass_w02.json')['per_class_members']
    names = sorted({n for row in table.values() for n in row})
    assert len(names) == 7 and record['member'] in names and record['member'].startswith('w02_')
    audit = load(AUDIT)['models']
    old_items = {m['id']: m for m in load(OLD_RUNTIME / 'model/candidate.json')['members']}
    assert sorted(old_items) == names
    for name, digest in RUNTIME_SHA256.items():
        require_hash(OLD_RUNTIME / 'code' / name, digest)
        proof[rel(OLD_RUNTIME / 'code' / name)] = digest
    for name in names:
        if name != record['member']:
            assert audit[name]['exported_sha256'] == old_items[name]['sha256'], 'Only original w02 uses int8 storage'
        for p, digest in ((POOL / (name + '.pth'), audit[name]['exported_sha256']),
                          (OLD_RUNTIME / 'model' / old_items[name]['file'], old_items[name]['sha256'])):
            require_hash(p, digest)
            proof[rel(p)] = digest
    for p in (AUDIT, RAW_REF, CONTROL / 'summary.json', CONTROL / 'full_fusion_valid.npz',
              OLD_RUNTIME / 'model/candidate.json', R / 'ops/perclass_w02.json',
              Path(__file__), Path(__file__).with_name('gpt_q4_delivery_policy.py'),
              R / 'tests/gpt_q_delivery.py', R / 'tests/gpt_q_delivery_policy.py',
              R / 'tests/gpt_q_unweight_delivery.py'):
        proof[rel(p)] = sha(p)
    assert re.fullmatch(r'q_[a-z0-9_]+', review['candidate_id'])
    return review, summary, full, table, names, audit, old_items, proof


def reference_check(np, summary, table):
    from gpt_n_cached_audit import fuse
    from gpt_m_valid_metrics import evaluate
    new = np.load(EXPERIMENT / 'full_fusion_valid.npz', allow_pickle=False)
    old = np.load(CONTROL / 'full_fusion_valid.npz', allow_pickle=False)
    for k in ('study_ids', 'y', 'groups', 'baseline'):
        np.testing.assert_array_equal(new[k], old[k])
    np.testing.assert_array_equal(new['control'], old['w02_control'])
    names = sorted({n for row in table.values() for n in row})
    for n in names:
        np.testing.assert_array_equal(new[n], old[n])
    candidate = fuse({n: new['replacement'] if n == summary['training']['member'] else new[n] for n in names}, table)
    assert np.array_equal(candidate.view(np.uint8), new['candidate'].view(np.uint8))
    for name, base in (('candidate_vs_original', new['baseline']), ('candidate_vs_control', new['control'])):
        assert evaluate(new['y'], base, candidate, new['groups']) == summary['reports'][name]
    return dict(full_cache_baseline_control_candidate_exact=True, complete_reports_exact=True)


def reuse_cache(np, spec, control, names, audit, old_items, full, proof):
    """No inference fallback after a supplied cache fails its proof chain."""
    if spec is None:
        return None
    base = inside(R, spec['root'])
    assert base.is_relative_to(R / 'results/gpt_20261101_q')
    for field, name in (('prepared_sha256', 'PREPARED.json'), ('validation_sha256', 'evaluation/VALIDATION_COMPLETE.json')):
        require_hash(base / name, spec[field]); proof[rel(base / name)] = spec[field]
    prepared, valid = load(base / 'PREPARED.json'), load(base / 'evaluation/VALIDATION_COMPLETE.json')
    assert valid['prepared_sha256'] == spec['prepared_sha256']
    assert valid['plan_sha256'] == prepared['plan_sha256']
    assert valid['baseline_member_predictions_exact'] and valid['raw_reference_sha256'] == RAW_REF_SHA
    require_hash(base / 'frozen_plan.json', prepared['frozen_plan_sha256'])
    proof[rel(base / 'frozen_plan.json')] = prepared['frozen_plan_sha256']
    plan = load(base / 'frozen_plan.json')
    assert plan['full_screen_summary_sha256'] == CONTROL_SUMMARY_SHA
    assert plan['raw_valid_reference_sha256'] == RAW_REF_SHA and plan['table_sha256'] == TABLE_SHA256
    for path, digest in prepared['helper_sha256'].items():
        require_hash(inside(R, path), digest); proof[path] = digest
    identity = inside(base, spec['identity_npz'])
    require_hash(identity, spec['identity_npz_sha256']); proof[rel(identity)] = spec['identity_npz_sha256']
    meta = np.load(identity, allow_pickle=False)
    reference = np.load(RAW_REF, allow_pickle=False)
    for k in ('study_ids', 'groups', 'y'):
        np.testing.assert_array_equal(meta[k], reference[k])
        np.testing.assert_array_equal(meta[k], full[k])
    matches = [c for c in plan['candidates'] if any(s['training_key'] == 'w02_control' for s in c['replacements'].values())]
    assert len(matches) == 1
    slug = matches[0]['slug']
    provenance = prepared['candidates'][slug]['provenance'][control['member']]
    assert provenance['training_key'] == 'w02_control' and provenance['source_sha256'] == control['checkpoint_sha256']
    assert provenance['full_screen_summary_sha256'] == CONTROL_SUMMARY_SHA
    diagnostic = prepared['quantization_diagnostics'][slug]
    assert diagnostic['member'] == control['member'] and diagnostic['deployment_file'] is False
    assert diagnostic['export']['source_sha256'] == control['checkpoint_sha256']
    control_quant, control_fp16 = provenance['exported_sha256'], diagnostic['sha256']
    needed = {audit[n]['exported_sha256'] for n in names} | {old_items[n]['sha256'] for n in names} | {control_quant, control_fp16}
    values = {}
    for digest in needed:
        path = base / 'evaluation/member_predictions' / (digest + '.npz')
        require_hash(path, spec['member_predictions_sha256'][digest])
        proof[rel(path)] = spec['member_predictions_sha256'][digest]
        p = np.load(path, allow_pickle=False)['probs']
        assert p.shape == (859, 10) and p.dtype == np.float64 and np.isfinite(p).all()
        values[digest] = p
    for n in names:
        assert np.array_equal(values[audit[n]['exported_sha256']].view(np.uint8), reference['original_' + n].view(np.uint8))
        assert np.array_equal(values[old_items[n]['sha256']].view(np.uint8), reference['quant_' + n].view(np.uint8))
    return dict(predictions=values, control_quant=control_quant, control_fp16=control_fp16,
                audit=dict(reused=True, root=rel(base), identity_sha256=sha(identity), original_member_references_bitwise=True,
                           cached_checkpoint_digests=sorted(needed), matched_control_source_sha256=control['checkpoint_sha256']))


def prepare(review_path, out, data_root, helper, generic):
    import numpy as np
    from gpt_m_valid_metrics import evaluate
    guard(600)
    assert not out.exists()
    out.mkdir(parents=True)
    review, summary, old, table, names, audit, old_items, proof = sources(review_path)
    ref_check = reference_check(np, summary, table)
    full = np.load(EXPERIMENT / 'full_fusion_valid.npz', allow_pickle=False)
    control = old['training']['w02_control']
    reused = reuse_cache(np, review.get('reuse_raw_cache'), control, names, audit, old_items, full, proof)
    guard(480 if reused is None else 240)
    target = summary['training']['member']
    root = out / review['candidate_id']
    (root / 'model').mkdir(parents=True)
    for folder in ('code', 'licenses'):
        shutil.copytree(OLD_RUNTIME / folder, root / folder, ignore=shutil.ignore_patterns('__pycache__'))
    impl = generic.runtime(OLD_RUNTIME, 'q4_original_runtime')
    provenance = {}
    for n in names:
        if n == target:
            provenance[n] = helper.export_member(impl, inside(R, summary['training']['checkpoint']), root / 'model' / (n + '.pth'), POOL / (n + '.pth'), True)
        else:
            src = OLD_RUNTIME / 'model' / old_items[n]['file']
            shutil.copy2(src, root / 'model' / (n + '.pth'))
            provenance[n] = dict(reused_unchanged=True, source=rel(src), sha256=sha(src))
    diag = out / 'diagnostics/new_fp16'
    diag.mkdir(parents=True)
    fp16_path = diag / (target + '.pth')
    fp16_record = helper.export_member(impl, inside(R, summary['training']['checkpoint']), fp16_path, POOL / (target + '.pth'), False)
    fp16_item = dict(id=target, file=fp16_path.name, kind='standard', sha256=sha(fp16_path))
    cfg = dict(candidate_id=review['candidate_id'], form=review['candidate_id'], batch_size=1, fusion='probability',
               norm={'mean': .492905, 'std': .293502}, weights=weights(table, names),
               original_table_sha256=TABLE_SHA256, training_recipe=RECIPE, inference_hook=False,
               frozen_before_test=True,
               members=[dict(id=n, file=n + '.pth', kind='standard', sha256=sha(root / 'model' / (n + '.pth'))) for n in names])
    save(root / 'model/candidate.json', cfg)
    new_item = next(m for m in cfg['members'] if m['id'] == target)
    entries = [(root / 'model' / new_item['file'], new_item), (fp16_path, fp16_item)]
    if reused is None:
        entries += [(OLD_RUNTIME / 'model' / old_items[n]['file'], old_items[n]) for n in names]
        entries += [(POOL / (target + '.pth'), dict(id=target, file=target + '.pth', kind='standard', sha256=audit[target]['exported_sha256']))]
        control_items = {}
        for form, quantized in (('quant', True), ('fp16', False)):
            folder = out / 'diagnostics' / ('control_' + form)
            folder.mkdir()
            path = folder / (target + '.pth')
            helper.export_member(impl, inside(R, control['checkpoint']), path, POOL / (target + '.pth'), quantized)
            control_items[form] = dict(id=target, file=path.name, kind='standard', sha256=sha(path))
            entries.append((path, control_items[form]))
        prior_predictions = {}
        control_quant, control_fp16 = control_items['quant']['sha256'], control_items['fp16']['sha256']
        cache_audit = dict(reused=False, original_and_control_members_recomputed=True)
    else:
        prior_predictions = reused['predictions']
        control_quant, control_fp16 = reused['control_quant'], reused['control_fp16']
        cache_audit = reused['audit']
    ids, groups, gray, si = helper.raw_set(impl, data_root, 'valid')
    assert len(ids) == 859 and len(gray) == 1422 and len(set(groups)) == 228
    for key, value in (('study_ids', ids), ('groups', groups)):
        np.testing.assert_array_equal(full[key], value)
    actual = helper.infer_unique(impl, entries, cfg, gray, si, len(ids), out / 'actual_new_raw_predictions')
    predictions = dict(prior_predictions, **actual)
    reference = np.load(RAW_REF, allow_pickle=False)
    for key in ('study_ids', 'groups', 'y'):
        np.testing.assert_array_equal(full[key], reference[key])
    originals = [predictions[audit[n]['exported_sha256']] for n in names]
    packed = [predictions[old_items[n]['sha256']] for n in names]
    for n, a, b in zip(names, originals, packed):
        assert np.array_equal(a.view(np.uint8), reference['original_' + n].view(np.uint8)), n
        assert np.array_equal(b.view(np.uint8), reference['quant_' + n].view(np.uint8)), n
    base, packed_base = impl.fuse(originals, cfg), impl.fuse(packed, cfg)
    def replacement(digest):
        return impl.fuse([predictions[digest] if n == target else packed[j] for j, n in enumerate(names)], cfg)
    candidate, candidate_fp16 = replacement(new_item['sha256']), replacement(fp16_item['sha256'])
    matched_control, matched_control_fp16 = replacement(control_quant), replacement(control_fp16)
    rounded = {k: generic.round_six(np, p) for k, p in [('candidate', candidate), ('original', base),
                                                       ('packed_original', packed_base), ('control', matched_control)]}
    pairs = {
        'candidate_vs_original_raw': (base, candidate), 'candidate_vs_matched_packed_original': (packed_base, candidate),
        'candidate_vs_matched_control': (matched_control, candidate),
        'unquantized_candidate_vs_unquantized_control': (matched_control_fp16, candidate_fp16),
        'new_w02_storage_quantization_effect': (candidate_fp16, candidate),
        'cache_FP32_to_raw_FP16_candidate_effect': (full['candidate'], candidate_fp16),
        'actual_6dp_candidate_vs_6dp_original_raw': (rounded['original'], rounded['candidate']),
        'actual_6dp_candidate_vs_6dp_matched_packed_original': (rounded['packed_original'], rounded['candidate']),
        'actual_6dp_candidate_vs_6dp_matched_control': (rounded['control'], rounded['candidate']),
        'candidate_rounding_effect': (candidate, rounded['candidate']),
        'original_rounding_effect': (base, rounded['original']),
        'control_rounding_effect': (matched_control, rounded['control']),
    }
    reports = {k: evaluate(full['y'], a, b, groups) for k, (a, b) in pairs.items()}
    files = helper.files_record(root)
    assert sum(x['bytes'] for x in files) <= 500000000
    for path, digest in proof.items():
        require_hash(inside(R, path), digest)
    save(out / 'SOURCE_MANIFEST.json', proof)
    save(out / 'frozen_review.json', review)
    save(out / 'PREPARED.json', dict(candidate=review['candidate_id'], initial_review_sha256=sha(review_path),
                 config_sha256=sha(root / 'model/candidate.json'), source_manifest_sha256=sha(out / 'SOURCE_MANIFEST.json'),
                 files=files, provenance=provenance, fp16_diagnostic=fp16_record,
                 new_int8_raw_prediction_sha256=sha(out / 'actual_new_raw_predictions' / (new_item['sha256'] + '.npz')),
                 new_fp16_raw_prediction_sha256=sha(out / 'actual_new_raw_predictions' / (fp16_item['sha256'] + '.npz'))))
    report = dict(status='RAW_VALIDATED_REVIEW_REQUIRED', recipe=RECIPE, reports=reports,
                  full_entry_classification=('POSITIVE_FULL_EXPLORATORY' if summary['eligible_for_oof_review'] else 'WEAK_FULL_EXPLORATORY_NO_OOF'),
                  oof_authorized=False,
                  full_cache_reference=ref_check, cache_reuse=cache_audit,
                  original_and_packed_raw_members_exact=True, actual_new_q4_raw_inference_completed=True,
                  new_member_storage_max_abs=float(np.max(np.abs(predictions[new_item['sha256']] - predictions[fp16_item['sha256']]))),
                  new_fusion_storage_max_abs=float(np.max(np.abs(candidate - candidate_fp16))),
                  candidate_rounding_ties=generic.rounding_ties(np, candidate, rounded['candidate']),
                  original_rounding_ties=generic.rounding_ties(np, base, rounded['original']),
                  control_rounding_ties=generic.rounding_ties(np, matched_control, rounded['control']),
                  inference_hook=False, model_count=7, extra_fp16_diagnostic_is_not_deployed=True,
                  no_test_access=True, no_submission_csv=True, recommend=False,
                  initial_review_sha256=sha(review_path), config_sha256=sha(root / 'model/candidate.json'))
    save(out / 'RAW_VALIDATION.json', report)
    np.savez_compressed(out / 'raw_valid.npz', study_ids=ids, groups=groups, y=full['y'], original_raw=base,
                        packed_original=packed_base, candidate=candidate, candidate_fp16=candidate_fp16,
                        control=matched_control, control_fp16=matched_control_fp16, actual_six_decimal_candidate=rounded['candidate'])
    save(out / 'VALIDATION_COMPLETE.json', dict(raw_validation_sha256=sha(out / 'RAW_VALIDATION.json'),
                 predictions_sha256=sha(out / 'raw_valid.npz'), prepared_sha256=sha(out / 'PREPARED.json'),
                 job=os.environ['SLURM_JOB_ID'], completed=datetime.now().astimezone().isoformat(), no_test_access=True))
    print('Q4_RAW_VALIDATED', json.dumps(reports['actual_6dp_candidate_vs_6dp_original_raw']), flush=True)


def release(review_path, release_review_path, out, data_root, helper, generic):
    import numpy as np
    guard(900)
    assert not list(out.glob('Q4_DELIVERY_FAILURE_*')), 'Preserve and diagnose failed attempt; use a new directory'
    review, summary, old, table, names, audit, old_items, proof = sources(review_path)
    prepared, complete = load(out / 'PREPARED.json'), load(out / 'VALIDATION_COMPLETE.json')
    root = inside(out, prepared['candidate'])
    assert prepared['initial_review_sha256'] == sha(review_path) and load(out / 'frozen_review.json') == review
    for name, digest in (('SOURCE_MANIFEST.json', prepared['source_manifest_sha256']), ('PREPARED.json', complete['prepared_sha256']),
                         ('RAW_VALIDATION.json', complete['raw_validation_sha256']), ('raw_valid.npz', complete['predictions_sha256'])):
        require_hash(out / name, digest)
    for path, digest in load(out / 'SOURCE_MANIFEST.json').items():
        require_hash(inside(R, path), digest)
    for item in prepared['files']:
        require_hash(inside(root, item['path']), item['sha256'])
    require_hash(root / 'model/candidate.json', prepared['config_sha256'])
    check_release(load(release_review_path), sha(review_path), sha(out / 'RAW_VALIDATION.json'), prepared['config_sha256'])
    report = load(out / 'RAW_VALIDATION.json')
    assert report['original_and_packed_raw_members_exact'] and report['actual_new_q4_raw_inference_completed']
    assert not (root / 'submission.csv').exists() and not (out / 'test_member_predictions').exists()
    cfg = load(root / 'model/candidate.json')
    new_member = next(m for m in cfg['members'] if m['id'] == summary['training']['member'])
    require_hash(out / 'actual_new_raw_predictions' / (new_member['sha256'] + '.npz'), prepared['new_int8_raw_prediction_sha256'])
    require_hash(out / 'actual_new_raw_predictions' / (prepared['fp16_diagnostic']['exported_sha256'] + '.npz'), prepared['new_fp16_raw_prediction_sha256'])
    impl = generic.runtime(root, 'q4_release_runtime')
    ids, groups, gray, si = helper.raw_set(impl, data_root, 'test')
    assert len(ids) == 1414 and len(gray) == 2218
    pmap = helper.infer_unique(impl, [(root / 'model' / m['file'], m) for m in cfg['members']], cfg, gray, si,
                              len(ids), out / 'test_member_predictions')
    p = impl.fuse([pmap[m['sha256']] for m in cfg['members']], cfg)
    with (root / 'submission.csv').open('x', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\r\n')
        w.writerow(['Subject_id', 'Study_id', 'Predict_class', 'Probability'])
        for i, study in enumerate(ids):
            for c in range(10):
                w.writerow([groups[i], study, c + 1, format(p[i, c], '.6f')])
    csv_audit = check_csv(root / 'submission.csv', ids, groups)
    helper.run_child([sys.executable, str(root / 'code/predict.py'), '--data-root', str(data_root), '--model-dir', str(root / 'model'),
                      '--out', str(root / 'submission_reproduced.csv'), '--expected-csv', str(root / 'submission.csv')], root / 'raw_reproduction.log')
    reproduction = load(root / 'submission_reproduced.reproduction.json')
    assert reproduction['byte_identical'] and reproduction['sha256'] == csv_audit['sha256']
    check_csv(root / 'submission_reproduced.csv', ids, groups)
    timing = generic.fixed_valid_timing(impl, data_root, out)
    helper.run_child([sys.executable, str(root / 'code/cost.py'), '--images-dir', str(timing / 'images100'), '--warmup-dir', str(timing / 'warmup5'),
                      '--model-dir', str(root / 'model'), '--out', str(root / 'latency.json')], root / 'latency.log')
    latency = load(root / 'latency.json')
    assert (latency['batch_size'], latency['samples'], latency['rounds'], latency['warmup_images']) == (1, 100, 3, 5)
    guard()
    files = helper.files_record(root)
    assert files == prepared['files']
    for path, digest in load(out / 'SOURCE_MANIFEST.json').items():
        require_hash(inside(R, path), digest)
    size = sum(x['bytes'] for x in files)
    assert size <= 500000000
    manifest = dict(candidate=cfg['candidate_id'], candidate_id=cfg['candidate_id'], recipe=RECIPE,
         status='VERIFIED_EXPLORATORY_Q4_CANDIDATE_ONLINE_UNTESTED', recommend=False, online_score=None,
         initial_review_sha256=sha(review_path), release_review_sha256=sha(release_review_path),
         full_summary_sha256=sha(EXPERIMENT / 'summary.json'), full_reports=summary['reports'],
         full_entry_classification=report['full_entry_classification'], oof_authorized=False,
         raw_validation=report, provenance=prepared['provenance'], csv=csv_audit, raw_reproduction=reproduction,
         latency=latency, timing_source='fixed official_valid105, not official timing sample',
         T4_compliance_proven=False, graph_enabled=False, inference_hook=False,
         loaded_model_code_license_bytes=size, model_count=7, files=files,
         source_git_head=subprocess.check_output(['git', '-c', 'user.name=Codex', '-c', 'user.email=codex@openai.com', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
         limitations=['No proven online gain; repeated valid is exploratory', 'Raw precision and fixed6dp effects separately audited', 'RTX5090 timing does not establish T4 compliance'])
    save(root / 'candidate_manifest.json', manifest)
    save(root / 'FILES_SHA256.json', files)
    (root / 'README.txt').write_text(
        'Q4 fixed head-dropout-trained w02 replacement, original probability table. No inference dropout/hook.\n'
        f'Full-evidence classification: {report["full_entry_classification"]}; no OOF was performed/authorized by this delivery.\n'
        'python code/predict.py --data-root /path/to/extracted --model-dir model --out reproduced.csv --expected-csv submission.csv\n'
        'python code/cost.py --images-dir /path/to/images100 --warmup-dir /path/to/warmup5 --model-dir model --out latency.json\n'
        f'CSV SHA256 {csv_audit["sha256"]}\nNo online gain guarantee; T4 unverified.\n', encoding='utf-8')
    archive = out / ('DEPLOY_' + cfg['candidate_id'] + '.zip')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for item in files:
            assert time.time() < PACK_DEADLINE
            z.write(root / item['path'], item['path'])
        for name in ('submission.csv', 'candidate_manifest.json', 'FILES_SHA256.json', 'README.txt'):
            z.write(root / name, name)
        unpacked = sum(x.file_size for x in z.infolist())
        assert unpacked <= 500000000
    save(out / 'RELEASE_COMPLETE.json', dict(status='COMPLETE', candidate=cfg['candidate_id'], archive=rel(archive),
                 archive_sha256=sha(archive), bytes=archive.stat().st_size, unpacked_bytes=unpacked,
                 manifest_sha256=sha(root / 'candidate_manifest.json'), csv_sha256=csv_audit['sha256'],
                 online_submission_performed=False, recommend=False, completed=datetime.now().astimezone().isoformat(), job=os.environ['SLURM_JOB_ID']))
    print('Q4_SINGLE_DELIVERED', csv_audit['sha256'], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('prepare-valid', 'release'), required=True)
    ap.add_argument('--review', required=True)
    ap.add_argument('--release-review')
    ap.add_argument('--output', required=True)
    ap.add_argument('--data-root', type=Path, default=Path('/home/scc/pb24010438/projects/cxr-data/extracted'))
    a = ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'Authorized Slurm GPU only'
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    sys.path.insert(0, str(R))
    require_hash(R / 'tests/gpt_q_delivery.py', HELPER_SHA)
    require_hash(R / 'tests/gpt_q_delivery_policy.py', POLICY_SHA)
    require_hash(R / 'tests/gpt_q_unweight_delivery.py', GENERIC_RAW_SHA)
    helper = module(R / 'tests/gpt_q_delivery.py', 'q4_delivery_generic_helpers')
    helper.DEADLINE = GPU_DEADLINE
    generic = module(R / 'tests/gpt_q_unweight_delivery.py', 'q4_delivery_generic_raw_helpers')
    review_path, out = inside(R, a.review), inside(R, a.output)
    assert out.is_relative_to(R / 'results/gpt_20261101_q') and out != R / 'results/gpt_20261101_q'
    try:
        if a.phase == 'prepare-valid':
            prepare(review_path, out, a.data_root, helper, generic)
        else:
            assert a.release_review
            release(review_path, inside(R, a.release_review), out, a.data_root, helper, generic)
    except BaseException:
        if out.exists():
            (out / ('Q4_DELIVERY_FAILURE_' + a.phase + '_' + datetime.now().strftime('%H%M%S') + '.txt')).write_text(traceback.format_exc(), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
