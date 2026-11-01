"""One predeclared w02 head-dropout full-data trial against locked Q control."""
import gc
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import yaml

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
import gpt_q_full_run as F
from gpt_n_cached_audit import save, fuse
from gpt_h_evaluate import sha
from gpt_m_valid_metrics import evaluate
from src.dataset import CXRCache, CXRDataset, load_label_map
from src.train import study_labels_from

B = R / 'results/gpt_20261101_q'
OUT = B / 'head_dropout_full'
OLD = B / 'full_screen'
RECIPE = 'w02_classifier_input_dropout_p0.2_epoch6'
FULL_SHA = '20925edfcb0ea524b3789f17c3b35456c0a4d8da92214d9411a66f99aa50ca9b'
DEADLINE = datetime.fromisoformat('2026-11-01T18:15:00+08:00').timestamp()
CFG = R / 'tests/gpt_q4_configs/w02_full.json'


def guard(minutes=0):
    assert time.time() + minutes * 60 < DEADLINE, 'Q4 fixed full-data cutoff; preserve deployment window'


def check_sources(manifest):
    for p, digest in manifest.items():
        assert sha(R / p) == digest, p


def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    F.guard = guard
    F.runtime.DEADLINE = DEADLINE
    guard(20)
    assert not OUT.exists(), 'Preserve previous/partial run'
    OUT.mkdir()
    started = time.time()
    assert sha(OLD / 'summary.json') == FULL_SHA
    full = json.loads((OLD / 'summary.json').read_text())
    finished = json.loads((OLD / 'FINISHED.json').read_text())
    assert finished['status'] == full['status'] == 'COMPLETE'
    assert finished['summary_sha256'] == FULL_SHA
    assert full['original_N2_reproduction_exact'] and full['initialization_and_order_matched']
    assert not list(B.glob('Q_FULL_FAILURE_125623*'))
    old_manifest = json.loads((OLD / 'source_manifest.json').read_text())
    assert sha(OLD / 'source_manifest.json') == full['source_manifest_sha256']
    check_sources(old_manifest)
    control = full['training']['w02_control']
    assert json.loads((OLD / 'w02_control/complete.json').read_text()) == control
    assert sha(R / control['checkpoint']) == control['checkpoint_sha256']
    assert sha(OLD / 'w02_control/val_pred.npz') == control['prediction_sha256']
    cfg = json.loads(CFG.read_text())
    native = json.loads((R / 'tests/gpt_q_configs/w02_control.json').read_text())
    expected = dict(native, q_deadline='2026-11-01T18:15:00+08:00',
                    q4_recipe=RECIPE, q4_dropout=.2, q4_private_seed=20261101)
    assert cfg == expected == yaml.safe_load(CFG.read_text())
    sources = dict(old_manifest)
    for p in ['tests/gpt_q4_mechanism.py', 'tests/gpt_q4_train.py',
              'tests/gpt_q4_smoke.py', 'tests/gpt_q4_policy.py',
              'tests/test_gpt_q4_mechanism.py', 'tests/test_gpt_q4_policy.py',
              'tests/gpt_q4_full_run.py',
              str(CFG.relative_to(R)), 'results/gpt_20261101_q/ROUND_Q4_PROTOCOL_CN.txt']:
        sources[p] = sha(R / p)
        subprocess.run(['git', '-c', 'user.name=Codex', '-c', 'user.email=codex@openai.com',
                        'ls-files', '--error-unmatch', p], check=True, stdout=subprocess.DEVNULL)
    save(OUT / 'source_manifest.json', sources)
    save(OUT / 'control_reference.json', dict(summary_sha256=FULL_SHA, record=control,
         heldout_sha256=sha(OLD / 'w02_control/heldout_official.npz')))
    subprocess.run([sys.executable, 'tests/test_gpt_q4_policy.py'], check=True)
    subprocess.run([sys.executable, 'tests/test_gpt_q4_mechanism.py'], check=True)
    subprocess.run([sys.executable, 'tests/gpt_q4_smoke.py', '--out', str(OUT / 'smoke.json')], check=True)
    smoke = json.loads((OUT / 'smoke.json').read_text())
    assert smoke['status'] == 'PASS'
    seconds = float(smoke['seconds_per_step'])
    assert 0 < seconds < 5
    estimate = max(control['minutes'] * 1.35, seconds * 5777 * 1.35 / 60 + 3) + 7
    save(OUT / 'timing_admission.json', dict(seconds_per_step=seconds,
         estimated_total_remaining_minutes=estimate, deployment_reserve_minutes=45,
         checked=datetime.now().astimezone().isoformat(), cutoff_epoch=DEADLINE))
    guard(estimate)
    table = json.loads((R / 'ops/perclass_w02.json').read_text())['per_class_members']
    names = sorted({n for row in table.values() for n in row})
    assert len(names) == 7
    target = control['member']
    cache = CXRCache(Path.home() / 'projects/cxr-cache/v1_320')
    ds = CXRDataset(cache, 'valid', load_label_map(Path.home() / 'projects/cxr-data/extracted/cxr_first/valid.csv'),
                    None, False, .492905, .293502)
    assert len(ds) == 1422 and len(ds.study_list) == 859
    ids = np.asarray(ds.study_list)
    y = study_labels_from(ds)
    previous = np.load(OLD / 'full_fusion_valid.npz')
    np.testing.assert_array_equal(ids, previous['study_ids'])
    np.testing.assert_array_equal(y, previous['y'])
    groups = previous['groups']
    members = {}
    for src in full['baseline_sources']:
        guard()
        n = src['member']
        members[n] = F.predict_checkpoint(R / src['checkpoint'], src['sha256'], ds)
        np.testing.assert_array_equal(members[n], previous[n])
    assert set(members) == set(names)
    baseline = fuse(members, table)
    np.testing.assert_array_equal(baseline, previous['baseline'])
    cp = F.predict_checkpoint(R / control['checkpoint'], control['checkpoint_sha256'], ds)
    np.testing.assert_array_equal(cp, previous['replacement_w02_control'])
    cf = fuse(dict(members, **{target: cp}), table)
    np.testing.assert_array_equal(cf, previous['w02_control'])
    guard(max(control['minutes'] * 1.35, seconds * 5777 * 1.35 / 60 + 3) + 3)
    train = OUT / 'train'
    train.mkdir()
    began = time.time()
    with (train / 'driver.log').open('w') as log:
        subprocess.run([sys.executable, '-u', 'tests/gpt_q4_train.py', '--config', str(CFG),
                        '--out', str(train), '--run-id', 'Q4_w02_head_dropout',
                        '--data-split', str(R / 'tests/gpt_oof3_20261029.json'),
                        '--data-dir', str(Path.home() / 'projects/cxr-data/extracted'),
                        '--cache-dir', str(Path.home() / 'projects/cxr-cache/v1_320')],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    proto = json.loads((train / 'h_protocol.json').read_text())
    assert proto['train_images'] == 30344 and proto['official_valid_patient_overlap'] == 0
    initial = (train / 'h_initial_sha.txt').read_text()
    order = (train / 'h_order_sha.txt').read_text()
    assert initial == control['initial_sha256'] and order == control['order_sha256']
    opt = json.loads((train / 'q_optimizer_audit.json').read_text())
    assert opt['attempted_batches'] == 5777
    assert opt['successful_optimizer_calls'] + opt['amp_skipped_calls'] == 5777
    mask = json.loads((train / 'q4_mask_audit.json').read_text())
    assert mask['training_calls'] == 5777
    loss_audit = json.loads((train / 'q_loss_audit.json').read_text())
    assert loss_audit == control['loss_audit'], 'Hard labels, native BCE and auto pos_weight changed'
    assert mask['mask_draw_calls'] == 5777 and mask['hook_closed']
    assert mask['setup_global_cpu_rng_unchanged'] and mask['setup_global_cuda_rng_unchanged']
    ck = train / 'epoch_06.pth'
    record = dict(recipe=RECIPE, member=target, checkpoint=str(ck.relative_to(R)),
                  checkpoint_sha256=sha(ck), config_sha256=sha(CFG),
                  prediction_sha256=sha(train / 'val_pred.npz'),
                  initial_sha256=initial, order_sha256=order, protocol=proto,
                  optimizer_audit=opt, mask_audit=mask, loss_audit=loss_audit, minutes=(time.time()-began)/60,
                  job=os.environ['SLURM_JOB_ID'])
    save(train / 'complete.json', record)
    guard()
    pred = F.predict_checkpoint(ck, record['checkpoint_sha256'], ds)
    fusion = fuse(dict(members, **{target: pred}), table)
    reports = dict(candidate_vs_original=evaluate(y, baseline, fusion, groups),
                   candidate_vs_control=evaluate(y, cf, fusion, groups))
    a, b = reports['candidate_vs_original'], reports['candidate_vs_control']
    positive = a['delta'] > 0 and b['delta'] > 0 and a['equal_patient_delta'] >= 0 and b['equal_patient_delta'] >= 0
    strong = positive and a['delta'] >= .001 and a['bootstrap']['macro_ci95'][0] > 0 and b['bootstrap']['macro_ci95'][0] > 0
    grade = 'STRONG_FULL_EXPLORATORY' if strong else ('POSITIVE_FULL_EXPLORATORY' if positive else 'WEAK_OR_NEGATIVE_EXPLORATORY')
    check_sources(sources)
    np.savez_compressed(OUT / 'full_fusion_valid.npz', study_ids=ids, y=y, groups=groups,
                        baseline=baseline, control=cf, candidate=fusion, replacement=pred, **members)
    result = dict(status='COMPLETE', recipe=RECIPE, reports=reports, evidence_grade=grade,
                  eligible_for_oof_review=positive, training=record,
                  original_and_control_reproduced_exact=True, initialization_and_order_matched=True,
                  source_manifest_sha256=sha(OUT / 'source_manifest.json'),
                  control_summary_sha256=FULL_SHA, no_test_access=True, no_csv=True,
                  job=os.environ['SLURM_JOB_ID'], minutes=(time.time()-started)/60,
                  caveat='Fixed head dropout; repeated official valid exploratory. No claim of proven online gain; successful AMP updates can differ.')
    save(OUT / 'summary.json', result)
    save(OUT / 'FINISHED.json', dict(status='COMPLETE', summary_sha256=sha(OUT / 'summary.json'), job=os.environ['SLURM_JOB_ID']))
    print('Q4_FULL_COMPLETE', grade, json.dumps(reports), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        B.mkdir(exist_ok=True)
        (B / f'Q4_FULL_FAILURE_{os.environ.get("SLURM_JOB_ID", "unknown")}.txt').write_text(traceback.format_exc())
        raise
