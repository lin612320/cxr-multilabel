"""Review full-data replacements through the unchanged deployment pipeline.

This script never creates a test CSV. A completed validation is evidence for a
separate submission decision, not permission to recommend a candidate.
"""
import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / 'submit/code'))
from utils import Inferencer, PER_CLASS_MEMBERS, agg_study_mean, fuse_per_class, index_images
from predict import build_study_table
from src.dataset import load_label_map
from gpt_h_evaluate import WeightedAUC
from gpt_l_train import DEADLINE

PROTECTED = {
    'submit/code/utils.py': '3d376f2e05760d8f79dc2e654ae82dcf2e41acd949adcb02fba18b66e218ae82',
    'submit/code/predict.py': 'b6da8924dad1b8a7c54726fa2536ac66b3a472e7cf585f0e74d0e1ab4724a78c',
    'ops/perclass_w02.json': '7b8d66cb6bb9e477ae45a2d26d71f2f48e7b77d27bda5cb084789e7b1e8ff58a',
}


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def guard():
    assert time.time() < DEADLINE, 'Round L compute deadline reached'


def checked_probabilities(p, n):
    assert p.shape == (n, 10) and np.isfinite(p).all()
    assert np.min(p) >= 0 and np.max(p) <= 1


def evaluate(y, baseline, candidate, groups):
    counts = Counter(groups)
    eq = np.array([1 / counts[g] for g in groups])
    base = roc_auc_score(y, baseline, average=None)
    cand = roc_auc_score(y, candidate, average=None)
    equal_base = roc_auc_score(y, baseline, average=None, sample_weight=eq)
    equal_cand = roc_auc_score(y, candidate, average=None, sample_weight=eq)
    a, b = WeightedAUC(y, baseline), WeightedAUC(y, candidate)
    np.testing.assert_allclose(a(eq), equal_base, atol=2e-12, rtol=0)
    np.testing.assert_allclose(b(eq), equal_cand, atol=2e-12, rtol=0)
    patients, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(20261031)
    draws = []
    for _ in range(1000):
        w = np.bincount(rng.integers(len(patients), size=len(patients)), minlength=len(patients))[inv]
        delta = b(w) - a(w)
        # Some rare-class resamples can contain no positives; report count.
        if np.isfinite(delta).all():
            draws.append(delta)
    draws = np.array(draws)
    assert len(draws) >= 950
    return dict(baseline_macro=float(base.mean()), candidate_macro=float(cand.mean()),
                delta=float((cand-base).mean()), baseline_per_class=base.tolist(),
                candidate_per_class=cand.tolist(), per_class_delta=(cand-base).tolist(),
                equal_patient_delta=float((equal_cand-equal_base).mean()),
                bootstrap=dict(requested=1000, valid=len(draws), unit='paired patient clusters',
                    macro_ci95=np.quantile(draws.mean(1), [.025, .975]).tolist(),
                    per_class_ci95=np.quantile(draws, [.025, .975], axis=0).T.tolist()),
                caveat='Repeated official valid is exploratory; not an independent or online gain estimate')


def forward(model_dir, table, paths, sidx, n_studies, out):
    guard()
    infer = Inferencer(model_dir, per_class=table, fp16=True).load()
    # Call the actual deployment preprocessing and forward implementation.
    image_predictions = {}
    for name, info in infer.models.items():
        chunks = []
        for start in range(0, len(paths), 32):
            guard()
            chunks.append(infer._forward(paths[start:start+32], info['size'], info['net']))
        image_predictions[name] = np.concatenate(chunks)
        checked_probabilities(image_predictions[name], len(paths))
    member_predictions = {name: agg_study_mean(p, sidx, n_studies) for name, p in image_predictions.items()}
    fusion = fuse_per_class(member_predictions, infer.per_class)
    checked_probabilities(fusion, n_studies)
    np.savez_compressed(out, fusion=fusion, **member_predictions)
    # End-to-end batch=1, including raw image decode, preprocessing and fusion.
    timings = []
    for i, path in enumerate(paths[:40]):
        guard()
        torch.cuda.synchronize()
        start = time.perf_counter()
        one = infer.predict_one_all(path)
        p = fuse_per_class({k: v[None, :] for k, v in one.items()}, table)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-start)*1000
        checked_probabilities(p, 1)
        if i >= 8:
            timings.append(elapsed)
    latency = dict(device=torch.cuda.get_device_name(), batch_size=1, warmup=8, measured=len(timings),
                   mean_ms=float(np.mean(timings)), median_ms=float(np.median(timings)),
                   p95_ms=float(np.quantile(timings, .95)), t4_limit_verified=False)
    del infer
    gc.collect()
    torch.cuda.empty_cache()
    return fusion, latency


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--production', required=True)
    args = ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(4)
    guard()
    production = Path(args.production).resolve()
    assert production.parent == (R/'results/gpt_20261031_l/production').resolve()
    trained_path = production/'TRAINING_COMPLETE.json'
    trained = json.loads(trained_path.read_text())
    assert trained and all(r['train_images'] == 30344 for r in trained)
    for p, expected in PROTECTED.items():
        assert sha(R/p) == expected, p
    table = json.loads((R/'ops/perclass_w02.json').read_text())['per_class_members']
    assert table == PER_CLASS_MEMBERS
    names = sorted({m for v in table.values() for m in v})
    assert len(names) == 7
    replacements = {r['short']: r for r in trained}
    assert len(replacements) == len(trained) and set(replacements) <= {'w02', 'k04'}
    out = production/'validation'
    out.mkdir()  # Never overwrite partial results.
    deploy = out/'deployment'
    (deploy/'model').mkdir(parents=True)
    (deploy/'code').mkdir()
    (out/'STARTED.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'],
        training_manifest_sha256=sha(trained_path), time=time.time()), indent=2))
    provenance = []
    for name in names:
        short = name.split('_')[0]
        if short in replacements:
            rec = replacements[short]
            source = R/rec['checkpoint']
            assert sha(source) == rec['checkpoint_sha256']
        else:
            source = R/'submit/model'/f'{name}.pth'
        ckpt = torch.load(source, map_location='cpu', weights_only=False)
        state = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
                 for k, v in ckpt['model'].items() if not k.startswith('proj.')}
        name_of_model = ckpt.get('model_name') or ckpt.get('config', {}).get('model')
        assert name_of_model
        target = deploy/'model'/f'{name}.pth'
        torch.save(dict(model=state, model_name=name_of_model, epoch=ckpt.get('epoch'),
                        size=ckpt.get('size') or ckpt.get('config', {}).get('size', 320)), target)
        provenance.append(dict(member=name, source=str(source.relative_to(R)), source_sha256=sha(source),
                               exported_sha256=sha(target), bytes=target.stat().st_size))
        del state, ckpt
    shutil.copy2(R/'submit/model/norm_stats.json', deploy/'model/norm_stats.json')
    for name in ('model.py', 'utils.py', 'predict.py', 'cost.py'):
        shutil.copy2(R/'submit/code'/name, deploy/'code'/name)
    # ops wraps the table; deployment load_per_class_json expects the flat table.
    (deploy/'per_class.json').write_text(json.dumps(table, indent=2))
    model_bytes = sum(p.stat().st_size for p in (deploy/'model').iterdir())
    data = Path.home()/'projects/cxr-data/extracted/cxr_first'
    ids, groups, study_paths, missing = build_study_table(data/'valid.csv', index_images(data/'valid'))
    assert not missing and len(ids) == 859 and len(set(ids)) == 859
    labels = load_label_map(data/'valid.csv')
    assert set(ids) == set(labels), 'All-negative studies must be retained'
    y = np.stack([labels[s] for s in ids])
    paths = [p for ps in study_paths for p in ps]
    sidx = np.repeat(np.arange(len(ids)), [len(ps) for ps in study_paths])
    assert len(paths) == len(sidx) and len(paths) > len(ids)
    baseline, baseline_latency = forward(R/'submit/model', table, paths, sidx, len(ids), out/'baseline.npz')
    candidate, candidate_latency = forward(deploy/'model', table, paths, sidx, len(ids), out/'candidate.npz')
    report = evaluate(y, baseline, candidate, np.array(groups))
    report.update(studies=len(ids), images=len(paths), patients=len(set(groups)),
                  model_bytes=model_bytes, decimal_MB=model_bytes/1e6, MiB=model_bytes/1024**2,
                  fits_500000000_bytes=model_bytes <= 500000000,
                  baseline_latency=baseline_latency, candidate_latency=candidate_latency,
                  inference_dtype='FP16 models/autocast, FP32 sigmoid, FP64 study and class means',
                  source_files={p: sha(R/p) for p in PROTECTED}, provenance=provenance,
                  training_manifest_sha256=sha(trained_path), job=os.environ['SLURM_JOB_ID'],
                  status='HOLD_FOR_EXPLICIT_REVIEW_NO_TEST_CSV_CREATED')
    np.savez_compressed(out/'paired_full_fusion.npz', study_ids=np.array(ids), groups=np.array(groups),
                        y=y, baseline=baseline, candidate=candidate)
    (out/'summary.json').write_text(json.dumps(report, indent=2))
    print('L_PRODUCTION_FULL_FUSION_VALIDATION', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
