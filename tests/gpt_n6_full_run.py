"""Gated full30344 N6 training and same-job full ensemble valid comparison.

No test access, CSV, deployment approval or submission recommendation is produced.
"""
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
from gpt_n6_train import R, DEADLINE, H as Adapter
from gpt_n6_full_policy import check_evidence, full_config
from gpt_n_runtime_audit import predict
from gpt_n_cached_audit import save, fuse
from gpt_h_evaluate import sha
from gpt_m_valid_metrics import evaluate
from src.dataset import CXRCache, CXRDataset, load_label_map
from src.train import build_model, _load_ckpt, study_labels_from

B = R/'results/gpt_20261031_n'
E = B/'lookahead'
OUT = B/'lookahead_full_production'
M = R/'results/gpt_20261031_m'
ORIGINAL = R/'experiments/batch_20261024_b/configs/k04_convnext_s_320_e25_s42_full.yaml'
CONFIG = R/'tests/gpt_n6_full_configs/k04_full.json'


def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(4); Adapter.guard()
    review_path = E/'PRODUCTION_REVIEW.json'
    review = json.load(open(review_path))
    summary_path = E/'evaluation/summary.json'
    summary = json.load(open(summary_path))
    check_evidence(review, summary, sha(summary_path),
                   json.load(open(E/'FINISHED.json'))['summary_sha256'])
    for p, digest in json.load(open(E/'source_manifest.json')).items():
        assert sha(R/p) == digest, p
    for f in range(3):
        d = E/f'models/fold{f}/k04'; rec = json.load(open(d/'complete.json'))
        assert sha(R/rec['checkpoint']) == rec['checkpoint_sha256']
        assert sha(d/'heldout.npz') == rec['prediction_sha256']
        assert json.load(open(d/'h_protocol.json'))['patient_overlap'] == 0
    need = max(json.load(open(E/f'models/fold{f}/k04/complete.json'))['minutes']
               for f in range(3)) * 1.6 * 1.2
    assert time.time()+(need+20)*60 < DEADLINE, 'Insufficient train and validation reserve'
    original = yaml.safe_load(ORIGINAL.read_text())
    cfg = json.load(open(CONFIG))
    assert cfg == yaml.safe_load(CONFIG.read_text()) == full_config(original)
    tracked = str(CONFIG.relative_to(R))
    assert subprocess.check_output(['git','ls-files','--error-unmatch',tracked],
                                   text=True).strip() == tracked
    subprocess.run([sys.executable, 'tests/test_gpt_n6_full_policy.py'], check=True)
    subprocess.run([sys.executable, 'tests/test_gpt_n6_protocol.py'], check=True)
    OUT.mkdir()  # Fail instead of overwriting any partial production.
    save(OUT/'STARTED.json', dict(job=os.environ['SLURM_JOB_ID'], at=time.time(),
                                 review_sha256=sha(review_path),
                                 oof_summary_sha256=sha(summary_path)))
    code_paths = ['src/train.py','tests/gpt_h_train.py','tests/gpt_n6_train.py',
                  'tests/gpt_n6_full_policy.py','tests/gpt_n6_full_train.py',
                  'tests/gpt_n6_full_run.py','tests/gpt_n_runtime_audit.py',
                  'tests/gpt_m_valid_metrics.py','ops/perclass_w02.json',tracked]
    save(OUT/'source_manifest.json', {p:sha(R/p) for p in code_paths})
    trained = OUT/'k04'; trained.mkdir()
    with (trained/'driver.log').open('w') as log:
        subprocess.run([sys.executable,'-u','tests/gpt_n6_full_train.py',
                        '--config',str(CONFIG),'--out',str(trained),
                        '--run-id','N6_full_k04','--data-dir',
                        str(Path.home()/'projects/cxr-data/extracted'),
                        '--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320')],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    data_report = json.load(open(trained/'h_protocol.json'))
    assert data_report['train_images'] == 30344 and data_report['fixed_stop_epoch'] == 7
    integrity = json.load(open(trained/'n6_training_integrity.json'))
    assert integrity['slow_equals_model'] and integrity['successful_optimizer_calls']>0
    assert integrity['amp_skipped_calls']>=0
    ckpt = trained/'epoch_07.pth'; assert ckpt.exists()
    rec = dict(checkpoint=str(ckpt.relative_to(R)), checkpoint_sha256=sha(ckpt),
               config_sha256=sha(CONFIG), original_config_sha256=sha(ORIGINAL),
               initial_sha256=(trained/'h_initial_sha.txt').read_text(),
               order_sha256=(trained/'h_order_sha.txt').read_text(),
               data_protocol=data_report, integrity=integrity,
               status='TRAINED_PENDING_FULL_FUSION_VALIDATION')
    save(trained/'complete.json', rec)
    Adapter.guard()
    table = json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
    names = sorted({n for row in table.values() for n in row})
    target = next(n for n in names if n.startswith('k04_'))
    audit = json.load(open(M/'legacy_audit/summary.json'))['models']
    norm = json.load(open(M/'deploy/seven_global_int8/model/candidate.json'))['norm']
    cache = CXRCache(Path.home()/'projects/cxr-cache/v1_320')
    labels = load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv')
    ds = CXRDataset(cache,'valid',labels,None,False,norm['mean'],norm['std'])
    assert len(ds)==1422 and len(ds.study_list)==859
    ids = np.asarray(ds.study_list); y = study_labels_from(ds)
    raw = np.load(M/'deploy/raw_valid_resume_predictions.npz')
    np.testing.assert_array_equal(ids,raw['study_ids'])
    np.testing.assert_array_equal(y,raw['y']); groups=raw['groups']
    old = np.load(B/'runtime_audit/full_fp32_cache32.npz')
    np.testing.assert_array_equal(ids,old['study_ids'])
    members = {}; sources=[]; reproduction={}; tensor_bytes={}
    candidate_member = None
    for n in names+[target+'__N6']:
        Adapter.guard(); is_new = n.endswith('__N6')
        p = ckpt if is_new else R/audit[n]['source']
        expected = rec['checkpoint_sha256'] if is_new else audit[n]['source_sha256']
        assert sha(p)==expected
        ck=torch.load(p,map_location='cpu',weights_only=False)
        net=build_model(ck['config']['model'],10,False,size=320)
        _load_ckpt(net,ck['model']); net.cuda().eval(); del ck
        tensor_bytes[n]=sum(t.numel()*t.element_size() for t in net.state_dict().values())
        probs=predict(net,ds,32)
        if is_new: candidate_member=probs
        else:
            members[n]=probs
            reproduction[n]=float(np.abs(probs-old[n]).max())
        sources.append(dict(member=n,checkpoint=str(p.relative_to(R)),sha256=expected))
        del net; gc.collect(); torch.cuda.empty_cache()
        print('N6_FULL_VALID_MEMBER_DONE',n,flush=True)
    assert candidate_member is not None
    base=fuse(members,table); modified=dict(members);modified[target]=candidate_member
    candidate=fuse(modified,table); report=evaluate(y,base,candidate,groups)
    result=dict(report=report, sources=sources, training=rec,
                common_norm=norm, batch_size=32, gpu=torch.cuda.get_device_name(),
                prior_N2_member_max_abs_diff=reproduction,
                checkpoint_file_bytes=ckpt.stat().st_size,
                fp32_state_tensor_bytes=tensor_bytes,
                oof_summary_sha256=sha(summary_path),job=os.environ['SLURM_JOB_ID'],
                requires_raw_deployment_size_latency_review=True,
                no_test_access=True,no_test_csv=True,recommend_submission=False,
                caveat='Official valid is repeatedly used; cache FP32 verification is not deployment approval.')
    np.savez_compressed(OUT/'full_fusion_valid.npz',study_ids=ids,y=y,groups=groups,
                        baseline=base,candidate=candidate,candidate_k04=candidate_member,
                        **members)
    save(OUT/'summary.json',result)
    save(OUT/'FINISHED.json',dict(summary_sha256=sha(OUT/'summary.json')))
    print('N6_FULL_FUSION_VALID',report,flush=True)


if __name__=='__main__':
    try: main()
    except BaseException:
        (B/f'N6_FULL_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc())
        raise
