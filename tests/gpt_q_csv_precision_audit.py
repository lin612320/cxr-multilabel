"""Read-only numerical audit of the already-fixed six-decimal CSV format.

Stdlib + NumPy only; no image/test/model access, parameter fitting, rounding
sweep, prediction rewriting or changes to any deployment file. Run via Slurm.
"""
import argparse
import hashlib
import json
import os
import re
import signal
import time
from datetime import datetime
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
Q = R / 'results/gpt_20261101_q'
CUTOFF = datetime.fromisoformat('2026-11-01T19:35:00+08:00').timestamp()


def guard(*_):
    assert time.time() < CUTOFF, 'Q_CSV_PRECISION_1935_GUARD'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def probabilities(value):
    p = np.asarray(value, dtype=np.float64)
    assert p.ndim == 2 and p.shape[1] == 10 and len(p) > 0
    assert np.isfinite(p).all() and ((p >= 0.) & (p <= 1.)).all()
    return p


def csv_six_decimal_roundtrip(value):
    """The real CSV writer's format(v,'.6f'), parsed back as decimal numbers."""
    p = probabilities(value)
    return np.fromiter((float(format(v, '.6f')) for v in p.flat),
                       dtype=np.float64, count=p.size).reshape(p.shape)


class WeightedAUC:
    """Tie-aware weighted positive/negative pair probability, NumPy only.

    This is the same rank-sufficient-statistic approach used by the H evaluator;
    tests below compare against independently enumerated positive-negative pairs.
    """
    def __init__(self, y, p):
        p = probabilities(p)
        y = np.asarray(y)
        assert y.shape == p.shape and np.isin(y, (0, 1)).all()
        self.n = len(p)
        self.columns = []
        for c in range(10):
            order = np.argsort(p[:, c], kind='stable')
            ordered = p[order, c]
            starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
            self.columns.append((order, y[order, c].astype(np.float64), starts))

    def __call__(self, weights):
        weights = np.asarray(weights, dtype=np.float64)
        assert weights.shape == (self.n,) and np.isfinite(weights).all() and (weights >= 0).all()
        result = []
        for order, y, starts in self.columns:
            w = weights[order]
            pos = np.add.reduceat(w*y, starts)
            neg = np.add.reduceat(w*(1-y), starts)
            denominator = pos.sum()*neg.sum()
            result.append(float(np.dot(pos, np.cumsum(neg)-.5*neg)/denominator)
                          if denominator > 0 else float('nan'))
        return np.asarray(result)


def paired_report(y, baseline, candidate, groups, replicates=1000, check_guard=None):
    groups = np.asarray(groups)
    assert groups.shape == (len(y),)
    unique, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    eq = 1./counts[inverse]
    ones = np.ones(len(y), dtype=np.float64)
    a, z = WeightedAUC(y, baseline), WeightedAUC(y, candidate)
    b, c, be, ce = a(ones), z(ones), a(eq), z(eq)
    assert all(np.isfinite(v).all() for v in (b, c, be, ce))
    rng = np.random.default_rng(20261031)
    draws, equal_draws = [], []
    for iteration in range(replicates):
        if check_guard and iteration % 25 == 0:
            check_guard()
        weights = np.bincount(rng.integers(len(unique), size=len(unique)),
                              minlength=len(unique))[inverse]
        delta = z(weights)-a(weights)
        equal_delta = z(weights*eq)-a(weights*eq)
        if np.isfinite(delta).all() and np.isfinite(equal_delta).all():
            draws.append(delta)
            equal_draws.append(equal_delta)
    draws = np.asarray(draws)
    equal_draws = np.asarray(equal_draws)
    assert len(draws) >= .95*replicates
    return dict(baseline_macro=float(b.mean()), candidate_macro=float(c.mean()),
                delta=float((c-b).mean()), baseline_per_class=b.tolist(),
                candidate_per_class=c.tolist(), per_class_delta=(c-b).tolist(),
                baseline_equal_patient_macro=float(be.mean()),
                candidate_equal_patient_macro=float(ce.mean()),
                equal_patient_delta=float((ce-be).mean()),
                bootstrap=dict(requested=replicates, valid=len(draws), seed=20261031,
                               unit='paired patient clusters',
                               macro_ci95=np.quantile(draws.mean(1), [.025, .975]).tolist(),
                               equal_patient_macro_ci95=np.quantile(equal_draws.mean(1), [.025, .975]).tolist(),
                               per_class_ci95=np.quantile(draws, [.025, .975], axis=0).T.tolist()))


def tie_audit(y, before, after):
    before, after = probabilities(before), probabilities(after)
    y = np.asarray(y)
    assert before.shape == after.shape == y.shape and np.isin(y, (0, 1)).all()
    output = []
    for c in range(10):
        order = np.argsort(before[:, c], kind='stable')
        assert (np.diff(after[order, c]) >= 0).all(), 'Serialization must not invert an ordering'
        rows = []
        for value in (before[:, c], after[:, c]):
            _, inverse, counts = np.unique(value, return_inverse=True, return_counts=True)
            positive = np.bincount(inverse, weights=y[:, c], minlength=len(counts)).astype(np.int64)
            rows.append(dict(unique_scores=len(counts),
                             tied_unordered_pairs=int(np.sum(counts*(counts-1)//2)),
                             positive_negative_tied_pairs=int(np.sum(positive*(counts-positive)))))
        b, a = rows
        assert a['tied_unordered_pairs'] >= b['tied_unordered_pairs']
        assert a['positive_negative_tied_pairs'] >= b['positive_negative_tied_pairs']
        output.append(dict(class_id=c+1, before=b, after=a,
                           added_tied_pairs=a['tied_unordered_pairs']-b['tied_unordered_pairs'],
                           added_positive_negative_tied_pairs=a['positive_negative_tied_pairs']-b['positive_negative_tied_pairs'],
                           changed_scores=int(np.sum(before[:, c] != after[:, c])),
                           max_abs_change=float(np.max(np.abs(before[:, c]-after[:, c])))))
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deployment-root', '--deploy-root', dest='deployment_root',
                    default='results/gpt_20261101_q/deploy_v1')
    args = ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'Numerical/bootstrap audit must run under Slurm'
    assert int(os.environ.get('SLURM_CPUS_PER_TASK', '4')) <= 4
    guard()
    signal.signal(signal.SIGALRM, guard)
    signal.alarm(max(1, int(CUTOFF-time.time())+1))
    root = Path(args.deployment_root)
    root = (R/root).resolve() if not root.is_absolute() else root.resolve()
    assert root.is_relative_to(Q.resolve()) and root != Q.resolve()
    plan_path = root/'frozen_plan.json'
    prepared_path = root/'PREPARED.json'
    validation_path = root/'evaluation/VALIDATION_COMPLETE.json'
    output_path = root/'precision_audit.json'
    assert not output_path.exists(), 'Refuse precision-audit overwrite'
    assert all(p.is_file() for p in (plan_path, prepared_path, validation_path)), 'Raw valid is not complete; keep this audit prepared only'
    plan, validation = load(plan_path), load(validation_path)
    deployment_prepared = load(prepared_path)
    assert deployment_prepared['frozen_plan_sha256'] == sha(plan_path)
    assert validation['prepared_sha256'] == sha(prepared_path)
    assert validation['plan_sha256'] == deployment_prepared['plan_sha256']
    assert validation['baseline_member_predictions_exact'] is True
    planned_slugs = [row['slug'] for row in plan['candidates']]
    assert len(planned_slugs) == len(set(planned_slugs))
    assert isinstance(validation['candidates'], dict) and validation['candidates']
    assert set(validation['candidates']) <= set(planned_slugs)
    slugs = [slug for slug in planned_slugs if slug in validation['candidates']]
    assert slugs
    assert all(re.fullmatch(r'[A-Za-z0-9_-]+', slug) for slug in slugs)
    inputs = {}
    paths = [Path(__file__), Path(__file__).with_name('test_gpt_q_csv_precision_audit.py'),
             plan_path, prepared_path, validation_path]
    for slug in slugs:
        for name in ('raw_valid.npz', 'raw_validation.json'):
            path = root/slug/name
            assert path.is_file(), 'Raw valid is not complete; do not produce partial preparation as results'
            paths.append(path)
    for path in paths:
        inputs[str(path.relative_to(R))] = sha(path)

    prepared = {}
    alignment = None
    for slug in slugs:
        guard()
        path = root/slug/'raw_valid.npz'
        with np.load(path, allow_pickle=False) as data:
            required = {'study_ids', 'original', 'packed_original', 'candidate', 'y', 'groups'}
            assert required <= set(data.files)
            arrays = {key: np.array(data[key], copy=True) for key in required}
        y, groups, ids = [arrays[k] for k in ('y', 'groups', 'study_ids')]
        assert y.shape == (859, 10) and np.isin(y, (0, 1)).all()
        assert groups.shape == ids.shape == (859,) and len(set(ids.tolist())) == 859
        assert len(set(groups.tolist())) == 228
        if alignment is None:
            alignment = arrays
        else:
            for key in ('study_ids', 'y', 'groups', 'original', 'packed_original'):
                np.testing.assert_array_equal(arrays[key], alignment[key])
        scores = {key: probabilities(arrays[key]) for key in ('original', 'packed_original', 'candidate')}
        rounded = {key: csv_six_decimal_roundtrip(value) for key, value in scores.items()}
        raw_report = load(root/slug/'raw_validation.json')
        assert validation['candidates'][slug] == raw_report
        raw_auc = {key: WeightedAUC(y, value)(np.ones(len(y))) for key, value in scores.items()}
        for comparison, base in (('against_original_raw', 'original'),
                                 ('against_matched_packed_original', 'packed_original')):
            expected = raw_report[comparison]
            assert abs(float(raw_auc[base].mean())-expected['baseline_macro']) < 2e-12
            assert abs(float(raw_auc['candidate'].mean())-expected['candidate_macro']) < 2e-12
            assert abs(float((raw_auc['candidate']-raw_auc[base]).mean())-expected['delta']) < 2e-12
        vs_original = paired_report(y, rounded['original'], rounded['candidate'], groups, check_guard=guard)
        vs_packed = paired_report(y, rounded['packed_original'], rounded['candidate'], groups, check_guard=guard)
        rounding_impact = paired_report(y, scores['candidate'], rounded['candidate'], groups, check_guard=guard)
        prepared[slug] = dict(
            status='COMPLETE_NUMERICAL_SERIALIZATION_AUDIT', candidate=slug,
            fixed_format="format(v, '.6f') -> float", precision_sweep=False,
            candidate_csv_vs_original_csv=vs_original,
            candidate_csv_vs_packed_original_csv=vs_packed,
            candidate_rounding_vs_unrounded_candidate=rounding_impact,
            original_raw_comparison=raw_report['against_original_raw'],
            matched_packed_raw_comparison=raw_report['against_matched_packed_original'],
            change_in_candidate_vs_original_delta=float(vs_original['delta']-raw_report['against_original_raw']['delta']),
            change_in_candidate_vs_packed_delta=float(vs_packed['delta']-raw_report['against_matched_packed_original']['delta']),
            per_class_ties={key: tie_audit(y, scores[key], rounded[key]) for key in scores},
            source_and_input_sha256=inputs, raw_npz_sha256=inputs[str(path.relative_to(R))],
            original_baseline_key='original', original_and_packed_baselines_identical_between_candidates=len(slugs) > 1,
            studies=859, patients=228, job=os.environ['SLURM_JOB_ID'],
            audited_at=datetime.now().astimezone().isoformat(), no_test_access=True, no_image_access=True,
            raw_predictions_modified=False, submission_format_modified=False, csv_created=False,
            recommend_submission=False,
            caveat='This audits the existing fixed six-decimal serialization only. It does not produce new predictions or improve a model. Repeated official-valid results and paired patient intervals do not prove an online gain.')
    guard()
    for path in paths:
        assert sha(path) == inputs[str(path.relative_to(R))], 'Source/input changed during audit'
    result = dict(status='COMPLETE_NUMERICAL_SERIALIZATION_AUDIT',
                  candidates=prepared, evaluated_slugs=slugs,
                  planned_but_not_validated_slugs=[slug for slug in planned_slugs if slug not in slugs],
                  frozen_plan_sha256=sha(plan_path), validation_complete_sha256=sha(validation_path),
                  source_and_input_sha256=inputs, job=os.environ['SLURM_JOB_ID'],
                  no_test_access=True, no_image_access=True, csv_created=False,
                  raw_predictions_modified=False, submission_format_modified=False,
                  recommend_submission=False)
    with output_path.open('x', encoding='utf8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    for slug, report in prepared.items():
        print('Q_CSV_PRECISION_AUDIT', slug, json.dumps(dict(
            vs_original_delta=report['candidate_csv_vs_original_csv']['delta'],
            vs_original_patient_ci95=report['candidate_csv_vs_original_csv']['bootstrap']['macro_ci95'],
            vs_packed_delta=report['candidate_csv_vs_packed_original_csv']['delta'],
            candidate_rounding_delta=report['candidate_rounding_vs_unrounded_candidate']['delta'])), flush=True)


if __name__ == '__main__':
    main()
