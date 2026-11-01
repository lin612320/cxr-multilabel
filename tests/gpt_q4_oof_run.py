"""Conditional four-run Q4 confirmation: exact p0 fold0, then three fixed p.2 folds.

Never submits a job, resumes a run, initializes from full weights, or accesses test.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import yaml

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from gpt_h_evaluate import sha, score, bootstrap
from gpt_n_cached_audit import save, fuse
from gpt_q4_oof_policy import (OOF_CUTOFF, OOF_RECIPE, fold_config, expected_attempts,
                               require_positive_full, timing_admission, validate_review)

B = R / 'results/gpt_20261101_q'
FULL = B / 'head_dropout_full'
H = R / 'results/gpt_20261030_h'
OUT = B / 'head_dropout_oof'
TABLE_SHA = '7b8d66cb6bb9e477ae45a2d26d71f2f48e7b77d27bda5cb084789e7b1e8ff58a'
RUNS = [('identity_f0', 0, 0.), ('candidate_f0', 0, .2),
        ('candidate_f1', 1, .2), ('candidate_f2', 2, .2)]


def guard(reserve_minutes=0):
    assert time.time() + reserve_minutes * 60 < OOF_CUTOFF, 'Q4_OOF_1830_CUTOFF'


def deadline_alarm(*args):
    raise TimeoutError('Q4_OOF_1830_HARD_ALARM')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check_manifest(manifest):
    for path, digest in manifest.items():
        assert sha(R / path) == digest, path


def exact(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert np.array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))


def strong(report):
    values = [report['delta'], report['equal_patient_delta'], *report['fold_deltas'],
              *report['bootstrap']['mean_fold_macro_ci95']]
    return (np.isfinite(values).all() and report['delta'] >= .001 and
            len(report['fold_deltas']) == 3 and min(report['fold_deltas']) > 0 and
            report['equal_patient_delta'] >= 0 and report['bootstrap']['mean_fold_macro_ci95'][0] > 0)


def evaluate_complete(records, name, full_summary_sha, full_reports, manifest):
    guard()
    assert [r['run'] for r in records] == [x[0] for x in RUNS]
    assert records[0]['identity_heldout_exact_to_H'] is True
    meta_path = H / 'evaluation/full_fusion_oof.npz'
    meta = np.load(meta_path, allow_pickle=False)
    ids, y, groups, folds = [meta[k] for k in ('study_ids', 'y', 'groups', 'fold')]
    assert len(ids) == len(set(ids)) == 18513 and y.shape == (18513, 10)
    assert set(folds.tolist()) == {0, 1, 2}
    patients = {}
    for patient, fold in zip(groups, folds):
        assert patient not in patients or patients[patient] == int(fold)
        patients[patient] = int(fold)
    index = {s: i for i, s in enumerate(ids)}
    table_path = R / 'ops/perclass_w02.json'
    assert sha(table_path) == TABLE_SHA
    table = load(table_path)['per_class_members']
    names = sorted({n for row in table.values() for n in row})
    assert len(names) == 7 and name in names
    source_records = []

    def read_member(member, candidate=False):
        short = member.split('_')[0]
        p = np.full(y.shape, np.nan, np.float32)
        seen = np.zeros(len(ids), np.int64)
        for fold in range(3):
            guard()
            directory = (OUT / 'candidate' if candidate else H / 'baseline') / f'fold{fold}' / short
            record = load(directory / 'complete.json')
            assert record['member'] == member and record['fold'] == fold
            assert sha(directory / 'heldout.npz') == record['prediction_sha256']
            assert sha(R / record['path']) == record['config_sha256']
            assert load(directory / 'h_protocol.json')['patient_overlap'] == 0
            reference = load(H / f'baseline/fold{fold}/{short}/complete.json')
            for field in ('initial_state_sha256', 'order_sha256', 'train_images'):
                assert record[field] == reference[field]
            if candidate:
                assert record == records[fold + 1]
                assert sha(R / record['checkpoint']) == record['checkpoint_sha256']
                assert sha(directory / 'val_pred.npz') == record['raw_prediction_sha256']
            data = np.load(directory / 'heldout.npz', allow_pickle=False)
            assert len(data['study_ids']) == len(set(data['study_ids']))
            rows = np.asarray([index[s] for s in data['study_ids']])
            assert (folds[rows] == fold).all()
            np.testing.assert_array_equal(y[rows], data['y'])
            value = data['probs']
            assert value.dtype == np.float32 and value.shape == (len(rows), 10)
            assert np.isfinite(value).all() and ((value >= 0) & (value <= 1)).all()
            p[rows] = value; seen[rows] += 1
            source_records.append(dict(arm='candidate' if candidate else 'H', member=member, fold=fold,
                complete_sha256=sha(directory / 'complete.json'), prediction_sha256=record['prediction_sha256'],
                config_sha256=record['config_sha256'], checkpoint_sha256=record['checkpoint_sha256'],
                checkpoint_rehashed_now=candidate))
        assert (seen == 1).all() and np.isfinite(p).all()
        return p

    members = {n: read_member(n) for n in names}
    baseline = fuse(members, table)
    exact(baseline, meta['baseline'])
    replacement = read_member(name, True)
    candidate = fuse(dict(members, **{name: replacement}), table)
    old_score, new_score = score(y, baseline, folds, groups), score(y, candidate, folds, groups)
    report = dict(baseline=old_score, candidate=new_score,
        delta=new_score['mean_fold_macro'] - old_score['mean_fold_macro'],
        fold_deltas=[c['macro'] - b['macro'] for c, b in zip(new_score['folds'], old_score['folds'])],
        equal_patient_delta=new_score['equal_patient_pooled_macro'] - old_score['equal_patient_pooled_macro'],
        per_class_delta=(np.asarray(new_score['mean_fold_per_class']) - np.asarray(old_score['mean_fold_per_class'])).tolist(),
        bootstrap=bootstrap(y, baseline, candidate, folds, groups, 500))
    guard(); check_manifest(manifest)
    dest = OUT / 'evaluation'; dest.mkdir()
    np.savez_compressed(dest / 'full_fusion_oof.npz', study_ids=ids, y=y, groups=groups, fold=folds,
                        baseline=baseline, candidate=candidate, replacement=replacement)
    result = dict(status='COMPLETE', recipe=OOF_RECIPE, member=name, report=report,
        complete_runs=[r['run'] for r in records], complete_candidate_folds=[0, 1, 2],
        identity_fold0_heldout_exact_to_H=True, identity_full_threefold_retraining_performed=False,
        original_H_full_fusion_exact=True, original_H_initial_order_images_equal=True, patient_overlap=0,
        source_records=source_records, H_fusion_reference_sha256=sha(meta_path), table=table,
        full_summary_sha256=full_summary_sha, full_reports=full_reports,
        source_manifest_sha256=sha(OUT / 'source_manifest.json'),
        oof_strong_gate_passed=bool(strong(report)), recommend_submission=False,
        test_accessed=False, csv_created=False,
        caveat='Exploratory after repeated official-valid selection and repeated H-fold research. Only p0 fold0 is newly retrained and strictly matched to H. Folds1/2 control equivalence is supported by same source/operator/init/order audits, not newly retrained matched controls. H21 checkpoint digests are recorded provenance; new four checkpoints are reread. No online gain claim.')
    save(dest / 'summary.json', result)
    if strong(report):
        save(OUT / 'OOF_REVIEW_READY.json', dict(summary_sha256=sha(dest / 'summary.json'),
            full_summary_sha256=full_summary_sha, deployment_approval=False, new_full_training_required=False))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full-summary-sha', required=True)
    ap.add_argument('--review', type=Path, required=True)
    args = ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    assert torch.cuda.device_count() == 1 and int(os.environ.get('SLURM_CPUS_PER_TASK', '4')) <= 4
    torch.set_num_threads(4)
    assert not OUT.exists(), 'Preserve previous or partial evidence'
    assert sha(FULL / 'summary.json') == args.full_summary_sha
    full = load(FULL / 'summary.json'); require_positive_full(full)
    assert load(FULL / 'FINISHED.json') == dict(status='COMPLETE', summary_sha256=args.full_summary_sha, job=full['job'])
    assert not (B / f'Q4_FULL_FAILURE_{full["job"]}.txt').exists()
    review_path = args.review.resolve(); review_path.relative_to(B.resolve())
    review = load(review_path); validate_review(review, args.full_summary_sha, full)
    full_manifest = load(FULL / 'source_manifest.json')
    assert sha(FULL / 'source_manifest.json') == full['source_manifest_sha256']; check_manifest(full_manifest)
    trained = full['training']
    assert load(FULL / 'train/complete.json') == trained
    assert sha(R / trained['checkpoint']) == trained['checkpoint_sha256']
    assert sha(FULL / 'train/val_pred.npz') == trained['prediction_sha256']
    assert sha(R / 'tests/gpt_q4_configs/w02_full.json') == trained['config_sha256']
    name = trained['member']; assert name.startswith('w02_')
    schedules_path = R / 'results/gpt_20261031_n/runtime_audit/summary.json'
    schedules = load(schedules_path)['schedule_audit']
    folds = [next(x for x in schedules if x['member'] == name and x['fold'] == f) for f in range(3)]
    refs = [load(H / f'baseline/fold{f}/w02/complete.json') for f in range(3)]
    steps = [expected_attempts(folds[f], refs[f], f) for f in range(3)]
    smoke = load(FULL / 'smoke.json'); assert smoke['status'] == 'PASS'
    admission = timing_admission(time.time(), trained['minutes'], [r['minutes'] for r in refs], smoke['seconds_per_step'], steps)
    admission.update(full_summary_sha256=args.full_summary_sha, review_sha256=sha(review_path),
                     run_order=[x[0] for x in RUNS], full_reports=full['reports'],
                     full_checkpoint_sha256=trained['checkpoint_sha256'], full_checkpoint_used_for_initialization=False)
    if not admission['allowed']:
        save(B / f'Q4_OOF_NOT_STARTED_{os.environ["SLURM_JOB_ID"]}.json', admission)
        print('Q4_OOF_NOT_STARTED_TIME', json.dumps(admission), flush=True); return
    guard()
    if hasattr(signal, 'SIGALRM'):
        signal.signal(signal.SIGALRM, deadline_alarm)
        signal.setitimer(signal.ITIMER_REAL, max(.1, OOF_CUTOFF - time.time()))
    subprocess.run([sys.executable, 'tests/test_gpt_q4_oof_policy.py'], check=True)
    paths = list(full_manifest) + ['tests/gpt_q4_oof_train.py', 'tests/gpt_q4_oof_policy.py',
        'tests/test_gpt_q4_oof_policy.py', 'tests/gpt_q4_oof_run.py',
        'results/gpt_20261101_q/ROUND_Q4_OOF_PROTOCOL_CN.txt', str(review_path.relative_to(R))]
    paths += [f'tests/gpt_q4_oof_configs/{run}.json' for run, _, _ in RUNS]
    paths += [f'tests/gpt_h_configs/w02_f{f}_baseline.json' for f in range(3)]
    for path in paths:
        subprocess.run(['git', '-c', 'user.name=Codex', '-c', 'user.email=codex@openai.com',
                        'ls-files', '--error-unmatch', path], check=True, stdout=subprocess.DEVNULL)
    manifest = {p: sha(R / p) for p in sorted(set(paths))}
    OUT.mkdir(); save(OUT / 'source_manifest.json', manifest)
    save(OUT / 'admission.json', admission); save(OUT / 'APPROVED_REVIEW_COPY.json', review)
    save(OUT / 'historical_reference_manifest.json', dict(
        runtime_schedule_sha256=sha(schedules_path), H_fusion_sha256=sha(H / 'evaluation/full_fusion_oof.npz'),
        references={str(f): dict(complete_sha256=sha(H / f'baseline/fold{f}/w02/complete.json'),
            heldout_sha256=sha(H / f'baseline/fold{f}/w02/heldout.npz'), record=refs[f]) for f in range(3)}))
    records = []
    for ordinal, (run, fold, p) in enumerate(RUNS):
        guard()
        history_remaining = sum(refs[f]['minutes'] for _, f, _ in RUNS[ordinal:]) * 1.15
        measured_remaining = sum(steps[f] for _, f, _ in RUNS[ordinal:]) * smoke['seconds_per_step'] * 1.35 / 60 + len(RUNS[ordinal:]) * 2
        guard(max(history_remaining, measured_remaining) + 5)
        ref, schedule = refs[fold], folds[fold]
        original_path = R / f'tests/gpt_h_configs/w02_f{fold}_baseline.json'
        assert sha(original_path) == ref['config_sha256']
        path = R / f'tests/gpt_q4_oof_configs/{run}.json'
        cfg = load(path)
        assert cfg == yaml.safe_load(path.read_text()) == fold_config(load(original_path), fold, p)
        assert schedule['stop_epoch'] == 6 and schedule['images'] == ref['train_images']
        assert sha(H / f'baseline/fold{fold}/w02/heldout.npz') == ref['prediction_sha256']
        target = OUT / ('identity' if p == 0 else 'candidate') / f'fold{fold}' / 'w02'
        target.mkdir(parents=True)
        began = time.time(); print('Q4_OOF_START', run, flush=True)
        with (target / 'driver.log').open('w') as log:
            subprocess.run([sys.executable, '-u', 'tests/gpt_q4_oof_train.py', '--config', str(path), '--out', str(target),
                '--run-id', f'Q4_OOF_{run}', '--data-split', str(R / 'tests/gpt_oof3_20261029.json'),
                '--data-dir', str(Path.home() / 'projects/cxr-data/extracted'),
                '--cache-dir', str(Path.home() / 'projects/cxr-cache/v1_320')], stdout=log, stderr=subprocess.STDOUT,
                check=True, timeout=max(1, OOF_CUTOFF - time.time()))
        guard()
        raw = np.load(target / 'val_pred.npz', allow_pickle=False)
        assert int(raw['best_epoch']) == 6
        ids, si = raw['study_ids'], raw['img_sidx']
        probs = np.zeros((len(ids), 10), np.float64)
        np.add.at(probs, si, raw['img_probs'].astype(np.float64))
        counts = np.bincount(si, minlength=len(ids)); assert (counts > 0).all()
        heldout = dict(study_ids=ids, y=raw['labels'], probs=(probs / counts[:, None]).astype(np.float32))
        np.savez_compressed(target / 'heldout.npz', **heldout)
        proto, setup = load(target / 'h_protocol.json'), load(target / 'q_setup.json')
        opt, mask = load(target / 'q_optimizer_audit.json'), load(target / 'q4_mask_audit.json')
        ck = target / 'epoch_06.pth'
        rec = dict(run=run, member=name, short='w02', fold=fold, dropout=p, recipe=OOF_RECIPE,
            checkpoint=str(ck.relative_to(R)), checkpoint_sha256=sha(ck), path=str(path.relative_to(R)),
            config_sha256=sha(path), prediction_sha256=sha(target / 'heldout.npz'),
            raw_prediction_sha256=sha(target / 'val_pred.npz'),
            initial_state_sha256=(target / 'h_initial_sha.txt').read_text(),
            order_sha256=(target / 'h_order_sha.txt').read_text(), train_images=proto['train_images'],
            patient_overlap=proto['patient_overlap'], protocol=proto, setup=setup,
            optimizer_audit=opt, mask_audit=mask, loss_audit=load(target / 'q_loss_audit.json'),
            full_summary_sha256=args.full_summary_sha, minutes=(time.time()-began)/60,
            gpu=torch.cuda.get_device_name(), job=os.environ['SLURM_JOB_ID'])
        for field in ('initial_state_sha256','order_sha256','train_images'):
            assert rec[field] == ref[field], (run, field)
        assert rec['patient_overlap'] == 0 and setup['original_H_initial_state_matched']
        assert setup['setup_state_rng_unchanged'] and setup['all_original_parameters_trainable']
        assert opt['attempted_batches'] == opt['successful_optimizer_calls'] + opt['amp_skipped_calls'] == steps[fold]
        assert mask['training_calls'] == steps[fold] and mask['hook_closed']
        assert mask['setup_global_cpu_rng_unchanged'] and mask['setup_global_cuda_rng_unchanged']
        assert mask['all_original_parameters_trainable'] and mask['no_new_parameters_or_state_dict_buffers']
        if p == 0:
            assert mask['mask_draw_calls'] == 0 and mask['first_finite_mask_sha256'] is None
            historical = np.load(H / 'baseline/fold0/w02/heldout.npz', allow_pickle=False)
            for field in ('study_ids','y','probs'):
                exact(heldout[field], historical[field])
            rec['identity_heldout_exact_to_H'] = True
        else:
            assert records and records[0]['identity_heldout_exact_to_H']
            assert mask['mask_draw_calls'] == steps[fold] and mask['first_finite_mask_sha256'] is not None
        check_manifest(manifest)
        save(target / 'complete.json', rec); records.append(rec)
        print('Q4_OOF_RUN_COMPLETE', run, rec['minutes'], flush=True)
    save(OUT / 'all_complete.json', records)
    for rec in records:
        assert sha(R / rec['checkpoint']) == rec['checkpoint_sha256']
    result = evaluate_complete(records, name, args.full_summary_sha, full['reports'], manifest)
    guard(); check_manifest(manifest)
    save(OUT / 'FINISHED.json', dict(status='COMPLETE', job=os.environ['SLURM_JOB_ID'],
        summary_sha256=sha(OUT / 'evaluation/summary.json'), full_summary_sha256=args.full_summary_sha))
    print('Q4_COMPLETE_THREEFOLD_FUSION', json.dumps(result['report']), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        B.mkdir(exist_ok=True)
        (B / f'Q4_OOF_FAILURE_{os.environ.get("SLURM_JOB_ID", "unknown")}.txt').write_text(traceback.format_exc())
        raise
