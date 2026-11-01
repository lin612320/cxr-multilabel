"""One fixed original-seven training-prior score transform; no model forward.

All computations and checkpoint/data hashing run under Slurm. The production
weight is DEFINED from current official TRAIN image hard labels, not asserted
to equal every legacy checkpoint's historical loss weight. H uses its own
training fold. No validation labels fit any transform parameter.
"""
import argparse
import gc
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from src.dataset import CXRCache, CXRDataset, load_label_map
from src.train import compute_pos_weight
from gpt_h_evaluate import bootstrap, score, sha
from gpt_m_valid_metrics import evaluate
from gpt_n_cached_audit import fuse, save
from gpt_q_unweight_policy import (RECIPE, assert_member_rank_unchanged,
                                  fuse_study_members, pos_weight_from_counts,
                                  unweight, validate_original_table)

B = R / 'results/gpt_20261101_q'
OUT = B / 'train_prior_inverse'
H = R / 'results/gpt_20261030_h'
M = R / 'results/gpt_20261031_m'
N = R / 'results/gpt_20261031_n'
CUTOFF = datetime.fromisoformat('2026-11-01T19:00:00+08:00').timestamp()
TRAIN_SOURCE_SHA = '62df035432d29ceaf32088f69525eb66abfe382d9c4651f15c105469f41aca29'
DATASET_SOURCE_SHA = '023855afbc0366956d85b52d11e0a1c00a5f9f7a20be21fd480e41924eace78f'
CREATED_OUTPUT = False


def guard(*_):
    if time.time() >= CUTOFF:
        raise TimeoutError('Q_FIXED_TRANSFORM_1900_CUTOFF')


def jread(path):
    with Path(path).open(encoding='utf8') as stream:
        return json.load(stream)


def record_file(path, records, expected=None):
    guard()
    path = Path(path)
    digest = sha(path)
    if expected is not None:
        assert digest == expected, (str(path), digest, expected)
    key = str(path.relative_to(R)) if path.is_relative_to(R) else str(path)
    records[key] = digest
    return digest


def validate_member_scores(y, before, after):
    assert_member_rank_unchanged(before, after)
    a = roc_auc_score(y, before, average=None)
    z = roc_auc_score(y, after, average=None)
    np.testing.assert_array_equal(a, z)
    return dict(auc_before=a.tolist(), auc_after=z.tolist(), exact_rank_and_auc=True)


def weights_for(studies, cache, label_map, expected_images):
    keep = set(studies)
    rows = [entry for entry in cache.entries if entry['split'] == 'train' and entry['study'] in keep]
    assert len(rows) == expected_images
    assert {entry['study'] for entry in rows} == keep
    native_dataset = CXRDataset(cache, 'train', label_map, sorted(keep), False, .492905, .293502)
    assert len(native_dataset) == expected_images
    assert native_dataset.indices == [int(entry['i']) for entry in rows]
    image_labels = np.ascontiguousarray(native_dataset.labels, dtype=np.float32)
    np.testing.assert_array_equal(image_labels, np.stack([label_map[entry['study']] for entry in rows]))
    assert cache._mm is None, 'Metadata reconstruction must not open images'
    assert image_labels.shape == (expected_images, 10)
    assert np.isin(image_labels, [0., 1.]).all()
    pos = image_labels.sum(0, dtype=np.float64)
    w = pos_weight_from_counts(expected_images, pos)
    reference = compute_pos_weight(native_dataset).numpy().astype(np.float64)
    np.testing.assert_array_equal(w, reference)
    row_digest = hashlib.sha256()
    for entry in rows:
        row_digest.update(json.dumps([int(entry['i']), entry['study']], ensure_ascii=True,
                                     separators=(',', ':')).encode())
        row_digest.update(b'\n')
    return w, dict(images=expected_images, studies=len(keep), positive_image_counts=pos.astype(int).tolist(),
                   negative_image_counts=(expected_images-pos).astype(int).tolist(),
                   weights=w.tolist(), weight_fp32_bytes_sha256=hashlib.sha256(w.astype(np.float32).tobytes()).hexdigest(),
                   ordered_image_study_index_sha256=row_digest.hexdigest(),
                   ordered_hard_labels_sha256=hashlib.sha256(image_labels.tobytes()).hexdigest(),
                   matches_current_native_compute_pos_weight_exact=True)


def main():
    global CREATED_OUTPUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-csv', default=str(Path.home()/'projects/cxr-data/extracted/cxr_first/train.csv'))
    ap.add_argument('--cache-index', default=str(Path.home()/'projects/cxr-cache/v1_320/index.json'))
    args = ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'All data/hash/bootstrap computation must use Slurm'
    assert int(os.environ.get('SLURM_CPUS_PER_TASK', '4')) <= 4
    torch.set_num_threads(4)
    guard()
    signal.signal(signal.SIGALRM, guard)
    signal.alarm(max(1, int(CUTOFF-time.time())+1))
    OUT.mkdir()
    CREATED_OUTPUT = True
    started = time.time()
    inputs = {}
    sources = ['tests/gpt_q_unweight_policy.py', 'tests/test_gpt_q_unweight.py',
               'tests/gpt_q_unweight_run.py', 'tests/gpt_h_evaluate.py',
               'tests/gpt_m_valid_metrics.py', 'tests/gpt_n_cached_audit.py',
               'src/train.py', 'src/dataset.py', 'ops/perclass_w02.json',
               'tests/gpt_oof3_20261029.json',
               'results/gpt_20261101_q/ROUND_Q_UNWEIGHT_PROTOCOL_CN.txt']
    source_manifest = {path: record_file(R/path, inputs) for path in sources}
    assert source_manifest['src/train.py'] == TRAIN_SOURCE_SHA
    assert source_manifest['src/dataset.py'] == DATASET_SOURCE_SHA
    for path in sources:
        subprocess.run(['git', '-c', 'user.name=Codex', '-c', 'user.email=codex@openai.com',
                        'ls-files', '--error-unmatch', path], check=True, stdout=subprocess.DEVNULL)
    save(OUT/'source_manifest.json', source_manifest)
    subprocess.run([sys.executable, 'tests/test_gpt_q_unweight.py'], check=True)
    table = jread(R/'ops/perclass_w02.json')['per_class_members']
    names = validate_original_table(table)

    train_csv, cache_index = Path(args.train_csv), Path(args.cache_index)
    assert train_csv.name == 'train.csv' and cache_index.name == 'index.json'
    record_file(train_csv, inputs)
    index_sha = record_file(cache_index, inputs)
    labels = load_label_map(train_csv)
    cache = CXRCache(cache_index.parent)
    entries = cache.entries
    assert len({int(entry['i']) for entry in entries}) == len(entries)
    train_studies = sorted({entry['study'] for entry in entries if entry['split'] == 'train'})
    assert len(train_studies) == 18513 and all(study in labels for study in train_studies)
    record_file(R/'tests/gpt_oof3_20261029.json', inputs)
    splits = jread(R/'tests/gpt_oof3_20261029.json')['folds']
    assert len(splits) == 3

    meta_path = H/'evaluation/full_fusion_oof.npz'
    record_file(meta_path, inputs)
    meta = np.load(meta_path, allow_pickle=False)
    ids, y, groups, folds = [meta[k] for k in ('study_ids', 'y', 'groups', 'fold')]
    assert y.shape == (18513, 10) and len(set(ids.tolist())) == 18513
    assert set(ids.tolist()) == set(train_studies)
    np.testing.assert_array_equal(y, np.stack([labels[str(study)] for study in ids]))
    idmap = {str(study): i for i, study in enumerate(ids)}
    groupmap = {str(study): group for study, group in zip(ids, groups)}
    patient_fold = {}
    for group, fold in zip(groups, folds):
        assert group not in patient_fold or patient_fold[group] == int(fold)
        patient_fold[group] = int(fold)
    full_w, full_weight_record = weights_for(train_studies, cache, labels, 30344)
    control_loss_path = B/'full_screen/w02_control/q_loss_audit.json'
    record_file(control_loss_path, inputs)
    control_loss = jread(control_loss_path)
    assert control_loss['train_images'] == 30344
    assert full_weight_record['ordered_hard_labels_sha256'] == control_loss['hard_labels_sha256']
    np.testing.assert_array_equal(full_w, np.asarray(control_loss['pos_weight'], dtype=np.float64))
    q_source_manifest_path = B/'full_screen/source_manifest.json'
    record_file(q_source_manifest_path, inputs)
    for source_path, digest in jread(q_source_manifest_path).items():
        record_file(R/source_path, inputs, digest)
    fold_weights, fold_weight_records = {}, {}
    for fold in range(3):
        split = next(s for s in splits if int(s['fold']) == fold)
        train, valid = set(split['train_studies']), set(split['val_studies'])
        assert train.isdisjoint(valid) and train | valid == set(train_studies)
        assert {groupmap[s] for s in train}.isdisjoint({groupmap[s] for s in valid})
        assert valid == {str(study) for study, f in zip(ids, folds) if int(f) == fold}
        fold_weights[fold], fold_weight_records[fold] = weights_for(
            train, cache, labels, [20022, 20392, 20274][fold])
    save(OUT/'defined_training_weights.json', dict(
        recipe=RECIPE, production=full_weight_record, H_training_folds=fold_weight_records,
        production_definition='current official TRAIN image hard-label counts, float32 neg/max(pos,1), cap20',
        legacy_actual_weight_equivalence_claimed=False,
        current_train_labels_equal_all_H_heldout_labels_exact=True,
        train_csv_sha256=sha(train_csv), cache_index_sha256=index_sha,
        Q_control_hard_labels_crosscheck_exact=True,
        no_validation_or_test_label_estimation=True))

    # Rehash original production checkpoints and inspect their embedded configs.
    # This validates their identities and known BCE recipe, not the missing
    # historical label-source chain of every original run.
    audit_path = M/'legacy_audit/summary.json'
    record_file(audit_path, inputs)
    audit = jread(audit_path)['models']
    preflight_path = H/'preflight.json'
    record_file(preflight_path, inputs)
    preflight = {row['member']: row for row in jread(preflight_path)['members']}
    n_summary_path = N/'runtime_audit/summary.json'
    record_file(n_summary_path, inputs, jread(N/'runtime_audit/FINISHED.json')['summary_sha256'])
    nsummary = jread(n_summary_path)
    n_records = {row['member']: row for row in nsummary['sources'] if row['fold'] == 'full'}
    legacy_records = []
    for name in names:
        source = R/audit[name]['source']
        digest = record_file(source, inputs, audit[name]['source_sha256'])
        assert n_records[name]['checkpoint_sha256'] == digest
        ckpt = torch.load(source, map_location='cpu', weights_only=False)
        cfg = ckpt['config']
        assert cfg == preflight[name]['config'], name
        assert cfg.get('loss') == 'bce' and cfg.get('pos_weight') == 'auto' and cfg.get('valid_official') is True
        assert int(ckpt['epoch']) == int(audit[name]['original_meta']['epoch'])
        original_run = R/Path(audit[name]['original_meta']['ckpt']).parent
        legacy = dict(member=name, checkpoint=str(source.relative_to(R)), checkpoint_sha256=digest,
                      config=cfg, original_meta=audit[name]['original_meta'],
                      source_and_config_identity_passed=True, actual_original_pos_weight_verified=False,
                      applied_weight_definition='current official TRAIN reconstructed prior; fixed intervention')
        for basename in ('metrics.json', 'provenance.json'):
            path = original_run/basename
            if path.is_file():
                record_file(path, inputs)
                value = jread(path)
                keep = ('run_id', 'git_commit', 'train_images', 'config_sha256', 'data_split_sha256',
                        'config', 'config_snapshot', 'data_split', 'cache', 'best')
                legacy[basename] = {k: value[k] for k in keep if k in value}
            else:
                legacy[basename] = dict(missing=True)
        legacy_records.append(legacy)
        del ckpt
        gc.collect()

    # Reuse full original predictions: Q same-device baseline must exactly equal
    # N2 member arrays and original fusion, including ordered IDs and labels.
    full_path = N/'runtime_audit/full_fp32_cache32.npz'
    q_path = B/'full_screen/baseline_same_device.npz'
    for path in (full_path, q_path, B/'full_screen/baseline_sources.json'):
        record_file(path, inputs)
    full = np.load(full_path, allow_pickle=False)
    q_base = np.load(q_path, allow_pickle=False)
    full_ids, full_y = full['study_ids'], full['y']
    assert full_y.shape == (859, 10) and len(set(full_ids.tolist())) == 859
    for key in ('study_ids', 'y'):
        np.testing.assert_array_equal(full[key], q_base[key])
    q_sources = {x['member']: x for x in jread(B/'full_screen/baseline_sources.json')}
    full_members = {}
    full_member_audits = {}
    for name in names:
        assert q_sources[name]['sha256'] == audit[name]['source_sha256']
        np.testing.assert_array_equal(full[name], q_base[name])
        full_members[name] = full[name]
        full_member_audits[name] = validate_member_scores(full_y, full[name], unweight(full[name], full_w))
    full_baseline = fuse(full_members, table)
    np.testing.assert_array_equal(fuse_study_members(full_members, table).astype(np.float32), full_baseline)
    np.testing.assert_array_equal(full_baseline, q_base['baseline'])
    reference_auc = nsummary['reports']['full_fp32_cache32']['auc']['original_table']['macro']
    assert abs(float(roc_auc_score(full_y, full_baseline))-reference_auc) < 1e-12
    full_candidate = fuse_study_members(full_members, table, {name: full_w for name in names}).astype(np.float32)

    # All H folds, all original seven: checkpoint, config, predictions, labels,
    # cache index, source protocol, training population and patient isolation.
    h_members = {name: np.full(y.shape, np.nan, np.float32) for name in names}
    corrected_h = {name: np.full(y.shape, np.nan, np.float64) for name in names}
    h_records = []
    for fold in range(3):
        for name in names:
            short = name.split('_')[0]
            directory = H/f'baseline/fold{fold}/{short}'
            cp, pp, hp = directory/'complete.json', directory/'provenance.json', directory/'h_protocol.json'
            for path in (cp, pp, hp):
                record_file(path, inputs)
            complete, provenance, protocol = jread(cp), jread(pp), jread(hp)
            assert complete['member'] == name and complete['fold'] == fold and complete['arm'] == 'baseline'
            assert complete['train_images'] == [20022, 20392, 20274][fold]
            assert protocol['patient_overlap'] == 0 and protocol['patient_power'] == 0
            assert protocol['train_source_sha256'] == TRAIN_SOURCE_SHA
            assert provenance['cache']['index']['sha256'] == index_sha
            record_file(R/complete['path'], inputs, complete['config_sha256'])
            cfg = jread(R/complete['path'])
            assert cfg == provenance['config_snapshot']
            assert cfg['fold'] == fold and cfg['valid_official'] is False
            assert cfg['pos_weight'] == 'auto' and cfg['loss'] == 'bce' and cfg['h_patient_power'] == 0
            for key in ('merge_official_valid', 'max_train_images', 'resample', 'study_equal', 'mil'):
                assert not cfg.get(key), (name, fold, key)
            record_file(R/complete['checkpoint'], inputs, complete['checkpoint_sha256'])
            record_file(directory/'heldout.npz', inputs, complete['prediction_sha256'])
            pred = np.load(directory/'heldout.npz', allow_pickle=False)
            rows = np.asarray([idmap[str(study)] for study in pred['study_ids']])
            assert len(rows) == len(set(rows.tolist())) == int(np.sum(folds == fold))
            assert np.all(folds[rows] == fold)
            np.testing.assert_array_equal(pred['y'], y[rows])
            transformed = unweight(pred['probs'], fold_weights[fold])
            auc_audit = validate_member_scores(pred['y'], pred['probs'], transformed)
            h_members[name][rows] = pred['probs']
            corrected_h[name][rows] = transformed
            h_records.append(dict(member=name, fold=fold, checkpoint_sha256=complete['checkpoint_sha256'],
                                  config_sha256=complete['config_sha256'], prediction_sha256=complete['prediction_sha256'],
                                  checkpoint_rehashed_now=True, train_images=complete['train_images'],
                                  patient_overlap=0, member_auc_audit=auc_audit))
    assert all(np.isfinite(value).all() for value in h_members.values())
    h_baseline = fuse(h_members, table)
    np.testing.assert_array_equal(fuse_study_members(h_members, table).astype(np.float32), h_baseline)
    np.testing.assert_array_equal(h_baseline, meta['baseline'])
    # Corrected arrays were transformed once with their respective fold's w.
    # Never apply an additional pooled full-TRAIN correction here.
    h_candidate = fuse_study_members(corrected_h, table, pos_weights=None).astype(np.float32)
    save(OUT/'input_manifest.json', inputs)
    save(OUT/'legacy_source_audit.json', legacy_records)
    guard()
    full_report = evaluate(full_y, full_baseline, full_candidate, q_base['groups'])
    h_bs, h_cs = score(y, h_baseline, folds, groups), score(y, h_candidate, folds, groups)
    h_report = dict(baseline=h_bs, candidate=h_cs,
                    delta=h_cs['mean_fold_macro']-h_bs['mean_fold_macro'],
                    fold_deltas=[c['macro']-b['macro'] for c, b in zip(h_cs['folds'], h_bs['folds'])],
                    equal_patient_delta=h_cs['equal_patient_pooled_macro']-h_bs['equal_patient_pooled_macro'],
                    bootstrap=bootstrap(y, h_baseline, h_candidate, folds, groups, 500))
    guard()
    for path, digest in source_manifest.items():
        assert sha(R/path) == digest, path
    np.savez_compressed(OUT/'official_valid.npz', study_ids=full_ids, y=full_y,
                        groups=q_base['groups'], baseline=full_baseline, candidate=full_candidate)
    np.savez_compressed(OUT/'full_fusion_oof.npz', study_ids=ids, y=y, groups=groups,
                        fold=folds, baseline=h_baseline, candidate=h_candidate)
    result = dict(status='COMPLETE', recipe=RECIPE, full_report=full_report, oof_report=h_report,
                  full_original_N2_Q_reproduction_exact=True, H_original_fusion_reproduction_exact=True,
                  original_table_unchanged=True, full_member_auc_audits=full_member_audits,
                  H_member_audits=h_records, weight_definition='current official TRAIN image hard-label prior for production; each H TRAIN fold image hard-label prior for OOF',
                  legacy_actual_weight_equivalence_claimed=False, exact_study_posterior_recovery_claimed=False,
                  arithmetic='member transform and ensemble mean float64; only final fusion cast float32, fixed before evaluation',
                  source_manifest_sha256=sha(OUT/'source_manifest.json'), input_manifest_sha256=sha(OUT/'input_manifest.json'),
                  training_weight_manifest_sha256=sha(OUT/'defined_training_weights.json'),
                  no_training=True, no_forward=True, no_test_access=True, no_csv=True,
                  recommend_submission=False, requires_separate_deployment_validation=True,
                  job=os.environ['SLURM_JOB_ID'], minutes=(time.time()-started)/60,
                  caveat='A single predeclared study-score transform. Every individual member/fold AUC is unchanged; only ensemble ordering can change. Fold-specific transforms can alter pooled cross-fold member ordering, so invariance is asserted within each fold. Production legacy pos_weights are not all exactly recoverable; current TRAIN-derived weights define this experiment and are not a claim of undoing the exact old loss. Repeated OOF and official valid remain exploratory.')
    save(OUT/'summary.json', result)
    save(OUT/'FINISHED.json', dict(status='COMPLETE', summary_sha256=sha(OUT/'summary.json'),
                                  official_valid_sha256=sha(OUT/'official_valid.npz'),
                                  oof_sha256=sha(OUT/'full_fusion_oof.npz')))
    print('Q_FIXED_TRAIN_PRIOR_TRANSFORM_COMPLETE', json.dumps(dict(full=full_report, oof=h_report)), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        if CREATED_OUTPUT and not (OUT/'FINISHED.json').exists():
            save(OUT/'NOT_EVALUATED.json', dict(status='NOT_EVALUATED',
                                              reason='Input/source/invariance audit or computation did not complete; inspect failure log.',
                                              result_is_not_negative_gain_evidence=True))
        B.mkdir(exist_ok=True)
        (B/f'Q_UNWEIGHT_FAILURE_{os.environ.get("SLURM_JOB_ID", "unknown")}.txt').write_text(traceback.format_exc())
        raise
