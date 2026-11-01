"""Reviewed P4 full30344 transfer versus original seven and existing O1 control; no CSV."""
import gc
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
from gpt_p4_full_train import R, H
from gpt_p4_full_policy import (DEADLINE, O1_SUMMARY_SHA, full_config,
                                 check_review, production_gate)
from gpt_o_policy import full_config as o1_config
import gpt_n_runtime_audit as runtime
from gpt_n_cached_audit import save, fuse
from gpt_h_evaluate import sha
from gpt_m_valid_metrics import evaluate
from src.dataset import CXRCache, CXRDataset, load_label_map
from src.train import build_model, _load_ckpt, study_labels_from

runtime.DEADLINE = H.DEADLINE = DEADLINE
B = R/'results/gpt_20261101_p'
O1_ROOT = R/'results/gpt_20261101_o'
OUT = B/'adaptive_clipping_full'
N = R/'results/gpt_20261031_n'
M = R/'results/gpt_20261031_m'
REF = R/'results/gpt_20261030_h'
ORIGINAL = R/'experiments/batch_20261024_b/configs/k04_convnext_s_320_e25_s42_full.yaml'


def verify_manifest(path):
    manifest = json.load(open(path))
    for p, digest in manifest.items():assert sha(R/p) == digest, p
    return manifest


def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(4); H.guard()
    assert json.load(open(O1_ROOT/'REGRESSION_PASS.json'))['status'] == 'PASS'
    prior = B/'adaptive_clipping/evaluation/summary.json'
    evidence = json.load(open(prior))
    check_review(evidence, sha(prior), json.load(open(B/'adaptive_clipping/PRODUCTION_REVIEW.json')))
    finished = json.load(open(B/'adaptive_clipping/FINISHED.json'))
    assert finished['status'] == 'COMPLETE' and finished['summary_sha256'] == sha(prior)
    rows = json.load(open(B/'adaptive_clipping/all_complete.json'))
    assert len(rows) == 3 and [r['fold'] for r in rows] == [0, 1, 2]
    for row in rows:
        f = row['fold']; ref = json.load(open(REF/f'baseline/fold{f}/k04/complete.json'))
        d = B/f'adaptive_clipping/fold{f}/k04'
        assert sha(R/row['checkpoint']) == row['checkpoint_sha256']
        assert sha(d/'heldout.npz') == row['prediction_sha256']
        assert sha(R/f'tests/gpt_p4_configs/k04_f{f}.json') == row['config_sha256']
        for key in ['initial_state_sha256', 'order_sha256', 'train_images']:
            assert row[key] == ref[key], (f, key)
        assert row['patient_overlap'] == 0
        assert row['setup']['setup_state_rng_unchanged'] and row['setup']['all_original_parameters_trainable']
        audit = row['training_audit']
        assert audit['attempted_batches'] == [625,637,633][f]*7
        assert audit['successful_optimizer_calls']+audit['amp_skips'] == audit['attempted_batches']
        assert audit['clipped_unit_visits'] > 0 and audit['new_linear_head_excluded']
    oof_manifest = verify_manifest(B/'adaptive_clipping/source_manifest.json')

    # O1 is an already completed matched full-data BCE comparator, not an initializer.
    o1 = O1_ROOT/'spectral_full'; original = yaml.safe_load(ORIGINAL.read_text())
    assert sha(o1/'summary.json') == O1_SUMMARY_SHA
    assert json.load(open(o1/'FINISHED.json'))['summary_sha256'] == O1_SUMMARY_SHA
    o1_manifest = verify_manifest(o1/'source_manifest.json')
    control = json.load(open(o1/'control/complete.json'))
    control_cfg = R/'tests/gpt_o_configs/control.json'
    assert json.load(open(control_cfg)) == yaml.safe_load(control_cfg.read_text()) == o1_config(original, 0.0)
    assert sha(control_cfg) == control['config_sha256']
    assert sha(R/control['checkpoint']) == control['checkpoint_sha256']
    assert control['protocol']['train_images'] == 30344
    assert control['protocol']['official_valid_patient_overlap'] == 0
    assert control['optimizer_audit']['attempted_batches'] == 6636
    assert control['loss_audit']['coefficient'] == 0
    assert control['loss_audit']['control_returns_original_loss'] is True
    assert control['loss_audit']['first_penalty'] == 0
    o1_predictions_sha = sha(o1/'full_fusion_valid.npz')
    needed = max(30, max(row['minutes'] for row in rows)*1.6*1.1+15)
    assert time.time()+needed*60 < DEADLINE, ('Insufficient full/validation/deployment reserve', needed)
    subprocess.run([sys.executable, 'tests/test_gpt_p4_full_policy.py'], check=True)
    OUT.mkdir()  # Never overwrite or implicitly resume any partial attempt.
    paths = ['src/train.py', 'src/dataset.py', 'tests/gpt_h_train.py', 'tests/gpt_n4_train.py',
             'tests/gpt_o_train.py', 'tests/gpt_o_policy.py', 'tests/gpt_p4_agc.py', 'tests/gpt_p4_policy.py',
             'tests/gpt_p4_train.py', 'tests/gpt_p4_full_policy.py', 'tests/gpt_p4_full_train.py',
             'tests/gpt_p4_full_run.py', 'tests/test_gpt_p4_full_policy.py',
             'tests/gpt_p4_full_configs/k04_full.json', 'tests/gpt_n_runtime_audit.py',
             'tests/gpt_n_cached_audit.py', 'tests/gpt_h_evaluate.py', 'tests/gpt_m_valid_metrics.py',
             'ops/perclass_w02.json', 'tests/gpt_oof3_20261029.json', str(ORIGINAL.relative_to(R))]
    for p in paths:
        subprocess.run(['git', 'ls-files', '--error-unmatch', p], check=True, stdout=subprocess.DEVNULL)
    manifest = {p:sha(R/p) for p in paths}; save(OUT/'source_manifest.json', manifest)
    save(OUT/'input_evidence.json', dict(oof_summary_sha256=sha(prior),
        oof_source_manifest_sha256=sha(B/'adaptive_clipping/source_manifest.json'),
        o1_summary_sha256=O1_SUMMARY_SHA, o1_control_checkpoint_sha256=control['checkpoint_sha256'],
        o1_prediction_sha256=o1_predictions_sha, production_needed_minutes=needed))
    cfgpath = R/'tests/gpt_p4_full_configs/k04_full.json'; cfg = json.load(open(cfgpath))
    assert cfg == yaml.safe_load(cfgpath.read_text()) == full_config(original)
    d = OUT/'adaptive_clipping'; d.mkdir(); start = time.time()
    print('P4_FULL_START', flush=True)
    with (d/'driver.log').open('w') as log:
        subprocess.run([sys.executable, '-u', 'tests/gpt_p4_full_train.py', '--config', str(cfgpath),
                        '--out', str(d), '--run-id', 'P4_full_adaptive_clipping', '--data-split',
                        str(R/'tests/gpt_oof3_20261029.json'), '--data-dir',
                        str(Path.home()/'projects/cxr-data/extracted'), '--cache-dir',
                        str(Path.home()/'projects/cxr-cache/v1_320')],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    proto = json.load(open(d/'h_protocol.json')); audit = json.load(open(d/'p4_training_audit.json'))
    assert proto['train_images'] == 30344 and proto['official_valid_patient_overlap'] == 0
    setup = json.load(open(d/'p4_setup.json'))
    assert audit['attempted_batches'] == 6636
    assert audit['successful_optimizer_calls']+audit['amp_skips'] == 6636
    assert audit['clipped_unit_visits'] > 0 and audit['new_linear_head_excluded']
    assert setup['setup_state_rng_unchanged'] and setup['all_original_parameters_trainable']
    ckpath = d/'epoch_07.pth'; assert ckpath.exists()
    rec = dict(checkpoint=str(ckpath.relative_to(R)), checkpoint_sha256=sha(ckpath),
               checkpoint_file_bytes=ckpath.stat().st_size, config_sha256=sha(cfgpath),
               initial_sha256=(d/'h_initial_sha.txt').read_text(),
               order_sha256=(d/'h_order_sha.txt').read_text(), protocol=proto,
               gc_setup=setup,
               optimizer_audit=audit, minutes=(time.time()-start)/60)
    for key in ['initial_sha256', 'order_sha256']:assert rec[key] == control[key], key
    save(d/'complete.json', rec)
    for p, digest in manifest.items():assert sha(R/p) == digest, p
    verify_manifest(B/'adaptive_clipping/source_manifest.json'); verify_manifest(o1/'source_manifest.json')
    print('P4_FULL_TRAIN_COMPLETE', rec['minutes'], flush=True)

    table = json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
    names = sorted({n for v in table.values() for n in v}); assert len(names) == 7
    target = next(n for n in names if n.startswith('k04_'))
    legacy = json.load(open(M/'legacy_audit/summary.json'))['models']
    norm = json.load(open(M/'deploy/seven_global_int8/model/candidate.json'))['norm']
    cache = CXRCache(Path.home()/'projects/cxr-cache/v1_320')
    labels = load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv')
    ds = CXRDataset(cache, 'valid', labels, None, False, norm['mean'], norm['std'])
    assert len(ds) == 1422 and len(ds.study_list) == 859
    ids = np.asarray(ds.study_list); y = study_labels_from(ds)
    raw = np.load(M/'deploy/raw_valid_resume_predictions.npz')
    np.testing.assert_array_equal(ids, raw['study_ids']); np.testing.assert_array_equal(y, raw['y'])
    groups = raw['groups']; old = np.load(N/'runtime_audit/full_fp32_cache32.npz')
    o1pred = np.load(o1/'full_fusion_valid.npz')
    for a in [old, o1pred]:
        np.testing.assert_array_equal(ids, a['study_ids']); np.testing.assert_array_equal(y, a['y'])
    np.testing.assert_array_equal(groups, o1pred['groups'])
    members = {}; replacements = {}; sources = []; reproduction = {}; records = {'control':control, 'adaptive_clipping':rec}
    for name in names+['control', 'adaptive_clipping']:
        H.guard(); replacement = name in records
        p = R/records[name]['checkpoint'] if replacement else R/legacy[name]['source']
        expected = records[name]['checkpoint_sha256'] if replacement else legacy[name]['source_sha256']
        assert sha(p) == expected
        checkpoint = torch.load(p, map_location='cpu', weights_only=False)
        if replacement:assert checkpoint['config'] == (cfg if name == 'adaptive_clipping' else json.load(open(control_cfg)))
        tensor_bytes = sum(t.numel()*t.element_size() for t in checkpoint['model'].values() if torch.is_tensor(t))
        net = build_model(checkpoint['config']['model'], 10, False, size=320)
        _load_ckpt(net, checkpoint['model']); net.cuda().eval(); del checkpoint
        # GC operates only on gradients; inference architecture and state layout are unchanged.
        probs = runtime.predict(net, ds, 32)
        if replacement:
            replacements[name] = probs
            if name == 'control':
                reproduction['o1_control'] = float(np.abs(probs-o1pred['replacement_control']).max())
                np.testing.assert_array_equal(probs, o1pred['replacement_control'])
        else:
            members[name] = probs; reproduction[name] = float(np.abs(probs-old[name]).max())
            np.testing.assert_array_equal(probs, old[name])
        sources.append(dict(member=name, checkpoint=str(p.relative_to(R)), sha256=expected,
                            source_checkpoint_bytes=p.stat().st_size, state_tensor_bytes=tensor_bytes))
        del net; gc.collect(); torch.cuda.empty_cache(); print('P4_VALID_MEMBER_COMPLETE', name, flush=True)
    base = fuse(members, table)
    fused = {a:fuse(dict(members, **{target:p}), table) for a,p in replacements.items()}
    np.testing.assert_array_equal(base, o1pred['baseline'])
    np.testing.assert_array_equal(fused['control'], o1pred['control'])
    assert sha(o1/'full_fusion_valid.npz') == o1_predictions_sha
    reports = {'adaptive_clipping_vs_original':evaluate(y, base, fused['adaptive_clipping'], groups),
               'control_vs_original':evaluate(y, base, fused['control'], groups),
               'adaptive_clipping_vs_control':evaluate(y, fused['control'], fused['adaptive_clipping'], groups)}
    exact = all(v == 0 for v in reproduction.values())
    eligible = production_gate(reports['adaptive_clipping_vs_original'], reports['adaptive_clipping_vs_control'], exact)
    for p, digest in manifest.items():assert sha(R/p) == digest, p
    result = dict(reports=reports, training=rec, existing_O1_control=control, sources=sources,
        source_manifest_verified=True, initialization_and_order_matched=True,
        original_N2_and_O1_control_reproduced_exactly=exact, reproduction_max_abs_diff=reproduction,
        common_norm=norm, batch_size=32, gpu=torch.cuda.get_device_name(),
        prior_summary_sha256=sha(prior), o1_summary_sha256=O1_SUMMARY_SHA,
        deployment_review_eligible=eligible, no_test_access=True, no_test_csv=True,
        recommend_submission=False, deployed_total_bytes=None, raw_deployment_reproduction='NOT_RUN',
        T4_latency='NOT_MEASURED',
        caveat='Repeated OOF and official valid are exploratory. Checkpoint/tensor bytes are not deployed package size. Raw deployment, actual <=500MB files and latency risk still require review.')
    np.savez_compressed(OUT/'full_fusion_valid.npz', study_ids=ids, y=y, groups=groups,
                        baseline=base, control=fused['control'], adaptive_clipping=fused['adaptive_clipping'],
                        replacement_control=replacements['control'],
                        replacement_adaptive_clipping=replacements['adaptive_clipping'], **members)
    save(OUT/'summary.json', result)
    save(OUT/'FINISHED.json', dict(status='COMPLETE', summary_sha256=sha(OUT/'summary.json'),
                                 job=os.environ['SLURM_JOB_ID']))
    if eligible:save(OUT/'DEPLOYMENT_REVIEW_READY.json', dict(summary_sha256=sha(OUT/'summary.json'), approval=False))
    print('P4_FULL_FUSION_RESULT', json.dumps({k:{a:r[a] for a in ['delta','equal_patient_delta']}
                                             for k,r in reports.items()}), flush=True)


if __name__ == '__main__':
    try:main()
    except BaseException:
        (B/f'P4_FULL_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc()); raise
