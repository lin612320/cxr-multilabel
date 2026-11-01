"""Complete, fixed seven-member patient OOF fusion for a declared Q member."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from gpt_h_evaluate import bootstrap, score, sha
from gpt_n_cached_audit import fuse, save
from gpt_q_oof_policy import ALLOWED, OOF_CUTOFF, oof_gate, require_positive_full, validate_review

R = Path(__file__).resolve().parents[1]
B = R/'results/gpt_20261101_q'
H = R/'results/gpt_20261030_h'
P1 = R/'results/gpt_20261101_p/manifold'
P1_SHA = '68803fae2d6b33753fa20991acd34557f1bfbedd54ea5688de939db12dead0a3'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', choices=('w02', 'g04'), required=True)
    ap.add_argument('--variant', choices=('prior_ls', 'lion'), required=True)
    ap.add_argument('--full-summary-sha', required=True)
    args = ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'Evaluation/bootstrap remains in Slurm'
    assert time.time() < OOF_CUTOFF and (args.member, args.variant) in ALLOWED
    assert sha(B/'full_screen/summary.json') == args.full_summary_sha
    full = json.load(open(B/'full_screen/summary.json'))
    key = require_positive_full(full, args.member, args.variant)
    out = B/('oof_'+key)
    review = json.load(open(out/'APPROVED_REVIEW_COPY.json'))
    validate_review(review, args.member, args.variant, args.full_summary_sha)
    admission = json.load(open(out/'admission.json'))
    assert admission['full_summary_sha256'] == args.full_summary_sha and admission['allowed']
    for path, digest in json.load(open(out/'source_manifest.json')).items():
        assert sha(R/path) == digest, path
    completed = json.load(open(out/'all_complete.json'))
    assert len(completed) == 3 and [x['fold'] for x in completed] == [0, 1, 2]
    assert all(x['full_summary_sha256'] == args.full_summary_sha and x['short'] == args.member and
               x['variant'] == args.variant for x in completed)
    assert sha(P1/'evaluation/summary.json') == P1_SHA
    assert json.load(open(P1/'FINISHED.json'))['status'] == 'COMPLETE'

    meta = np.load(H/'evaluation/full_fusion_oof.npz')
    ids, y, groups, folds = [meta[x] for x in ('study_ids', 'y', 'groups', 'fold')]
    assert len(ids) == len(set(ids)) == 18513 and y.shape == (18513, 10)
    assert set(folds.tolist()) == {0, 1, 2}
    patient_folds = {}
    for patient, fold in zip(groups, folds):
        assert patient not in patient_folds or patient_folds[patient] == int(fold), 'Patient spans held-out folds'
        patient_folds[patient] = int(fold)
    index = {study: i for i, study in enumerate(ids)}
    table = json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
    names = sorted({name for row in table.values() for name in row}); assert len(names) == 7
    source_records = []

    def read(root, name, arm):
        short = name.split('_')[0]
        probs = np.full(y.shape, np.nan, np.float32)
        seen = np.zeros(len(ids), int)
        for fold in range(3):
            directory = root/f'fold{fold}'/short
            record = json.load(open(directory/'complete.json'))
            assert record['fold'] == fold and record['member'] == name
            assert sha(directory/'heldout.npz') == record['prediction_sha256']
            config_path = (R/record['path'] if 'path' in record else
                           R/f'tests/gpt_p_configs/identity_f{fold}.json')
            assert sha(config_path) == record['config_sha256']
            protocol = json.load(open(directory/'h_protocol.json'))
            assert protocol['patient_overlap'] == 0
            if arm == 'candidate':
                assert record == completed[fold]
                assert sha(R/record['checkpoint']) == record['checkpoint_sha256']
                assert sha(directory/'val_pred.npz') == record['raw_prediction_sha256']
            reference = json.load(open(H/f'baseline/fold{fold}/{short}/complete.json'))
            for field in ('initial_state_sha256', 'order_sha256', 'train_images'):
                assert record[field] == reference[field], (arm, fold, field)
            data = np.load(directory/'heldout.npz')
            assert len(data['study_ids']) == len(set(data['study_ids']))
            rows = np.asarray([index[study] for study in data['study_ids']])
            assert (folds[rows] == fold).all()
            np.testing.assert_array_equal(y[rows], data['y'])
            assert data['probs'].shape == (len(rows), 10)
            assert np.isfinite(data['probs']).all() and ((data['probs'] >= 0) & (data['probs'] <= 1)).all()
            probs[rows] = data['probs']; seen[rows] += 1
            source_records.append(dict(arm=arm, member=name, fold=fold,
                                       complete_sha256=sha(directory/'complete.json'),
                                       prediction_sha256=record['prediction_sha256'],
                                       config_sha256=record['config_sha256'],
                                       checkpoint_sha256=record['checkpoint_sha256'],
                                       checkpoint_rehashed_now=arm == 'candidate'))
        assert (seen == 1).all() and np.isfinite(probs).all()
        return probs

    members = {name: read(H/'baseline', name, 'H_baseline') for name in names}
    baseline = fuse(members, table)
    np.testing.assert_array_equal(baseline, meta['baseline'])
    # P1's independently verified identity arm exists for k04 only, not w02/g04.
    identity_name = next(name for name in names if name.startswith('k04_'))
    identity = read(P1/'identity', identity_name, 'P1_k04_identity')
    np.testing.assert_array_equal(identity, members[identity_name])
    identity_fusion = fuse(dict(members, **{identity_name: identity}), table)
    np.testing.assert_array_equal(identity_fusion, baseline)
    member_name = next(name for name in names if name.startswith(args.member+'_'))
    replacement = read(out, member_name, 'candidate')
    candidate = fuse(dict(members, **{member_name: replacement}), table)
    base_score = score(y, baseline, folds, groups)
    candidate_score = score(y, candidate, folds, groups)
    report = dict(baseline=base_score, candidate=candidate_score,
                  delta=candidate_score['mean_fold_macro']-base_score['mean_fold_macro'],
                  fold_deltas=[c['macro']-b['macro'] for c, b in zip(candidate_score['folds'], base_score['folds'])],
                  equal_patient_delta=candidate_score['equal_patient_pooled_macro']-base_score['equal_patient_pooled_macro'],
                  per_class_delta=(np.asarray(candidate_score['mean_fold_per_class'])-
                                   np.asarray(base_score['mean_fold_per_class'])).tolist(),
                  bootstrap=bootstrap(y, baseline, candidate, folds, groups, 500))
    assert time.time() < OOF_CUTOFF
    evaluation = out/'evaluation'; evaluation.mkdir()
    result = dict(status='COMPLETE', member=member_name, short=args.member, variant=args.variant,
                  report=report, sources=source_records, full_baseline_exact=True,
                  p1_identity_member_exact=True, p1_identity_member=identity_name,
                  p1_identity_full_fusion_exact=True, original_H_initial_order_images_equal=True,
                  complete_folds=[0, 1, 2], patient_overlap=0, table=table,
                  full_summary_sha256=args.full_summary_sha, full_comparisons=admission['full_comparisons'],
                  oof_strong_gate_passed=bool(oof_gate(report)), recommend_submission=False,
                  requires_separate_deployment_validation=True,
                  source_manifest_sha256=sha(out/'source_manifest.json'),
                  caveat='Confirmation follows selection on repeated official valid; H folds were also reused historically. This is exploratory consistency evidence, not a new untouched holdout or online gain. No OOF matched-control retraining: historical H controls and exact native/factory smoke are reused. Old H/P1 checkpoint hashes are recorded provenance; only new Q checkpoints were re-read here.')
    np.savez_compressed(evaluation/'full_fusion_oof.npz', study_ids=ids, y=y, groups=groups, fold=folds,
                        baseline=baseline, candidate=candidate, replacement=replacement)
    save(evaluation/'summary.json', result)
    if oof_gate(report):
        save(out/'OOF_REVIEW_READY.json', dict(summary_sha256=sha(evaluation/'summary.json'),
                                            full_summary_sha256=args.full_summary_sha,
                                            deploy_approval=False, new_full_training_required=False))
    print('Q_COMPLETE_THREEFOLD_FUSION', key, json.dumps({field: report[field] for field in
          ('delta', 'fold_deltas', 'equal_patient_delta', 'bootstrap')}), flush=True)


if __name__ == '__main__':
    main()
