"""Opt-in threefold confirmation of one positive, completed Round Q full recipe.

This file never submits a job and never resumes/overwrites a partial run.
"""
import argparse
import json
import os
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
from gpt_h_evaluate import sha
from gpt_n_cached_audit import save
from gpt_q_oof_policy import (ALLOWED, OOF_CUTOFF, STOPS, fold_config,
                              require_positive_full, timing_admission, validate_review)

B = R/'results/gpt_20261101_q'
FULL = B/'full_screen'
REF = R/'results/gpt_20261030_h'
P1 = R/'results/gpt_20261101_p/manifold'
P1_SHA = '68803fae2d6b33753fa20991acd34557f1bfbedd54ea5688de939db12dead0a3'


def check_manifest(manifest):
    for path, digest in manifest.items():
        assert sha(R/path) == digest, path


def guard():
    assert time.time() < OOF_CUTOFF, 'Q_OOF_1830_COMPUTE_CUTOFF'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', choices=('w02', 'g04'), required=True)
    ap.add_argument('--variant', choices=('prior_ls', 'lion'), required=True)
    ap.add_argument('--full-summary-sha', required=True)
    ap.add_argument('--review', type=Path, required=True)
    args = ap.parse_args()
    assert (args.member, args.variant) in ALLOWED
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available(), 'Slurm GPU only'
    torch.set_num_threads(4)
    assert sha(FULL/'summary.json') == args.full_summary_sha
    summary = json.load(open(FULL/'summary.json'))
    key = require_positive_full(summary, args.member, args.variant)
    finished = json.load(open(FULL/'FINISHED.json'))
    assert finished['status'] == 'COMPLETE' and finished['summary_sha256'] == args.full_summary_sha
    review_path = args.review.resolve()
    review_path.relative_to(B.resolve())
    review = json.load(open(review_path))
    validate_review(review, args.member, args.variant, args.full_summary_sha)
    full_manifest = json.load(open(FULL/'source_manifest.json'))
    assert sha(FULL/'source_manifest.json') == summary['source_manifest_sha256']
    check_manifest(full_manifest)
    assert sha(P1/'evaluation/summary.json') == P1_SHA
    assert json.load(open(P1/'FINISHED.json'))['status'] == 'COMPLETE'
    check_manifest(json.load(open(P1/'source_manifest.json')))

    full_evidence = {}
    for arm in (args.member + '_control', key):
        rec = summary['training'][arm]
        assert sha(R/rec['checkpoint']) == rec['checkpoint_sha256']
        assert sha(R/f'tests/gpt_q_configs/{arm}.json') == rec['config_sha256']
        assert sha(FULL/arm/'val_pred.npz') == rec['prediction_sha256']
        assert json.load(open(FULL/arm/'complete.json')) == rec
        assert rec['protocol']['official_valid_patient_overlap'] == 0
        oa = rec['optimizer_audit']
        assert oa['successful_optimizer_calls'] + oa['amp_skipped_calls'] == oa['attempted_batches']
        full_evidence[arm] = dict(checkpoint_sha256=rec['checkpoint_sha256'],
                                 config_sha256=rec['config_sha256'],
                                 prediction_sha256=rec['prediction_sha256'],
                                 heldout_official_sha256=sha(FULL/arm/'heldout_official.npz'))
    for item in ('initial_sha256', 'order_sha256'):
        assert summary['training'][key][item] == summary['training'][args.member+'_control'][item]

    schedules = json.load(open(R/'results/gpt_20261031_n/runtime_audit/summary.json'))['schedule_audit']
    name = summary['training'][key]['member']
    folds = [next(x for x in schedules if x['member'] == name and x['fold'] == f) for f in range(3)]
    refs = [json.load(open(REF/f'baseline/fold{f}/{args.member}/complete.json')) for f in range(3)]
    smoke = json.load(open(FULL/'smoke.json'))
    assert smoke['status'] == 'PASS' and smoke['timing'][key]['status'] == 'PASS'
    admission = timing_admission(time.time(), summary['training'][key]['minutes'],
                                 [sum(f['actual_batches_per_epoch']) for f in folds],
                                 smoke['timing'][key]['seconds_per_step'], [r['minutes'] for r in refs])
    admission.update(full_summary_sha256=args.full_summary_sha, member=args.member, variant=args.variant,
                     review_sha256=sha(review_path), full_evidence=full_evidence,
                     full_comparisons={suffix: summary['reports'][key+suffix]
                                       for suffix in ('_vs_original', '_vs_control')})
    out = B/('oof_'+key)
    assert not out.exists(), 'Refuse to overwrite or resume any OOF evidence'
    if not admission['allowed']:
        save(B/f'Q_OOF_NOT_STARTED_{key}_{os.environ["SLURM_JOB_ID"]}.json', admission)
        print('Q_OOF_NOT_STARTED_TIME', key, json.dumps(admission), flush=True)
        return
    guard()
    subprocess.run([sys.executable, 'tests/test_gpt_q_oof_policy.py'], check=True)
    out.mkdir()
    save(out/'admission.json', admission)
    save(out/'APPROVED_REVIEW_COPY.json', review)
    own = ['gpt_q_oof_policy.py', 'gpt_q_oof_run.py', 'gpt_q_oof_evaluate.py', 'test_gpt_q_oof_policy.py']
    paths = list(full_manifest) + ['tests/'+p for p in own]
    paths += [f'tests/gpt_q_oof_configs/{key}_f{f}.json' for f in range(3)]
    paths += [f'tests/gpt_h_configs/{args.member}_f{f}_baseline.json' for f in range(3)]
    paths += ['results/gpt_20261101_q/Q_OOF_PREPARATION_CN.txt', str(review_path.relative_to(R))]
    for path in paths:
        subprocess.run(['git', '-c', 'user.name=Codex', '-c', 'user.email=codex@openai.com',
                        'ls-files', '--error-unmatch', path], check=True, stdout=subprocess.DEVNULL)
    manifest = {p: sha(R/p) for p in sorted(set(paths))}
    save(out/'source_manifest.json', manifest)
    records = []
    for fold, ref, schedule in zip(range(3), refs, folds):
        guard()
        remaining_steps = sum(sum(x['actual_batches_per_epoch']) for x in folds[fold:])
        remaining_minutes = remaining_steps * smoke['timing'][key]['seconds_per_step'] * 1.35/60 + 3*(3-fold) + 5
        assert time.time() + remaining_minutes*60 < OOF_CUTOFF, 'Insufficient time to complete all remaining folds'
        path = R/f'tests/gpt_q_oof_configs/{key}_f{fold}.json'
        original_path = R/f'tests/gpt_h_configs/{args.member}_f{fold}_baseline.json'
        assert sha(original_path) == ref['config_sha256']
        original = json.load(open(original_path))
        cfg = json.load(open(path))
        assert cfg == yaml.safe_load(path.read_text()) == fold_config(original, args.member, args.variant, fold)
        assert schedule['stop_epoch'] == STOPS[args.member] and schedule['images'] == ref['train_images']
        assert json.load(open(REF/f'baseline/fold{fold}/{args.member}/h_protocol.json'))['patient_overlap'] == 0
        target = out/f'fold{fold}'/args.member
        target.mkdir(parents=True)
        start = time.time()
        print('Q_OOF_START', key, fold, flush=True)
        with (target/'driver.log').open('w') as log:
            subprocess.run([sys.executable, '-u', 'tests/gpt_q_train.py', '--config', str(path), '--out', str(target),
                            '--run-id', f'Q_{key}_OOF_f{fold}', '--data-split', str(R/'tests/gpt_oof3_20261029.json'),
                            '--data-dir', str(Path.home()/'projects/cxr-data/extracted'),
                            '--cache-dir', str(Path.home()/'projects/cxr-cache/v1_320')],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        guard()
        prediction = np.load(target/'val_pred.npz')
        assert int(prediction['best_epoch']) == STOPS[args.member]
        ids = prediction['study_ids']; index = prediction['img_sidx']
        probs = np.zeros((len(ids), 10), np.float64)
        np.add.at(probs, index, prediction['img_probs'].astype(np.float64))
        counts = np.bincount(index, minlength=len(ids)); assert (counts > 0).all()
        # Production table uses image-mean per study even when g04 native selection used max.
        np.savez_compressed(target/'heldout.npz', study_ids=ids, y=prediction['labels'],
                            probs=(probs/counts[:, None]).astype(np.float32))
        protocol = json.load(open(target/'h_protocol.json'))
        setup = json.load(open(target/'q_setup.json'))
        opt_audit = json.load(open(target/'q_optimizer_audit.json'))
        checkpoint = target/('epoch_%02d.pth' % STOPS[args.member])
        rec = dict(member=name, short=args.member, variant=args.variant, fold=fold,
                   checkpoint=str(checkpoint.relative_to(R)), checkpoint_sha256=sha(checkpoint),
                   prediction_sha256=sha(target/'heldout.npz'), raw_prediction_sha256=sha(target/'val_pred.npz'),
                   path=str(path.relative_to(R)), config_sha256=sha(path),
                   initial_state_sha256=(target/'h_initial_sha.txt').read_text(),
                   order_sha256=(target/'h_order_sha.txt').read_text(), train_images=protocol['train_images'],
                   patient_overlap=protocol['patient_overlap'], protocol=protocol, setup=setup,
                   optimizer_audit=opt_audit, loss_audit=json.load(open(target/'q_loss_audit.json')),
                   full_summary_sha256=args.full_summary_sha, minutes=(time.time()-start)/60,
                   gpu=torch.cuda.get_device_name(), job=os.environ['SLURM_JOB_ID'])
        for item in ('initial_state_sha256', 'order_sha256', 'train_images'):
            assert rec[item] == ref[item], (fold, item)
        assert rec['patient_overlap'] == 0 and setup['original_H_initial_state_matched']
        assert setup['setup_state_rng_unchanged'] and setup['all_original_parameters_trainable']
        assert opt_audit['attempted_batches'] == sum(schedule['actual_batches_per_epoch'])
        assert opt_audit['successful_optimizer_calls'] + opt_audit['amp_skipped_calls'] == opt_audit['attempted_batches']
        check_manifest(manifest)
        save(target/'complete.json', rec); records.append(rec)
        print('Q_OOF_COMPLETE', key, fold, rec['minutes'], flush=True)
    save(out/'all_complete.json', records)
    guard()
    subprocess.run([sys.executable, '-u', 'tests/gpt_q_oof_evaluate.py', '--member', args.member,
                    '--variant', args.variant, '--full-summary-sha', args.full_summary_sha], check=True)
    guard(); check_manifest(manifest)
    save(out/'FINISHED.json', dict(status='COMPLETE', job=os.environ['SLURM_JOB_ID'],
                                 summary_sha256=sha(out/'evaluation/summary.json'),
                                 full_summary_sha256=args.full_summary_sha))


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        B.mkdir(exist_ok=True)
        (B/f'Q_OOF_FAILURE_{os.environ.get("SLURM_JOB_ID", "unknown")}.txt').write_text(traceback.format_exc())
        raise
