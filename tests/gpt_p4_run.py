"""Single fixed AGC threefold experiment with audited exact existing control."""
import json,os,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import yaml
from gpt_p4_train import R,H
from gpt_p4_policy import DEADLINE,fold_config
from gpt_h_evaluate import sha
from gpt_n_cached_audit import save

B=R/'results/gpt_20261101_p';OUT=B/'adaptive_clipping';REF=R/'results/gpt_20261030_h'
P1_SHA='68803fae2d6b33753fa20991acd34557f1bfbedd54ea5688de939db12dead0a3'


def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4);H.guard()
    assert sha(B/'manifold/evaluation/summary.json')==P1_SHA
    assert json.load(open(B/'manifold/FINISHED.json'))['status']=='COMPLETE'
    assert json.load(open(B/'P1_FINAL_REVIEW.json'))['decision']=='HOLD'
    previous=B/'self_challenge/evaluation/summary.json'
    assert json.load(open(B/'self_challenge/FINISHED.json'))['status']=='COMPLETE'
    previous_review=json.load(open(B/'P3_FINAL_REVIEW.json'))
    assert previous_review['decision']=='HOLD' and previous_review['summary_sha256']==sha(previous)
    assert not json.load(open(previous))['review_ready']
    for name,digest in json.load(open(B/'self_challenge/source_manifest.json')).items():assert sha(R/name)==digest,name
    for name,digest in json.load(open(B/'manifold/source_manifest.json')).items():assert sha(R/name)==digest,name
    history=[json.load(open(B/f'manifold/identity/fold{f}/k04/complete.json'))['minutes'] for f in range(3)]
    reserve=30
    if time.time()+(sum(history)*1.2+reserve)*60>=DEADLINE:
        save(B/'P4_NOT_STARTED_TIME.json',dict(estimate=sum(history)*1.2,reserve=reserve));return
    subprocess.run([sys.executable,'tests/test_gpt_p4_protocol.py'],check=True)
    OUT.mkdir()
    paths=['src/train.py','src/dataset.py','tests/gpt_h_train.py','tests/gpt_n4_train.py',
           'tests/gpt_o_train.py','tests/gpt_o_policy.py','tests/gpt_h_evaluate.py','tests/gpt_n_cached_audit.py',
           'tests/gpt_p4_agc.py','tests/gpt_p4_policy.py','tests/gpt_p4_train.py','tests/gpt_p4_smoke.py',
           'tests/gpt_p4_run.py','tests/gpt_p4_evaluate.py','tests/test_gpt_p4_protocol.py',
           'ops/perclass_w02.json','tests/gpt_oof3_20261029.json','results/gpt_20261101_p/ROUND_P4_PROTOCOL_CN.txt']
    paths += [f'tests/gpt_p4_configs/k04_f{f}.json' for f in range(3)]
    for p in paths:subprocess.run(['git','ls-files','--error-unmatch',p],check=True,stdout=subprocess.DEVNULL)
    manifest={p:sha(R/p) for p in paths};save(OUT/'source_manifest.json',manifest)
    subprocess.run([sys.executable,'tests/gpt_p4_smoke.py'],check=True)
    smoke=json.load(open(OUT/'batch32_smoke.json'))
    estimate=max(sum(history)*1.2,sum([625,637,633])*7*smoke['seconds_per_step']/60+9)
    if time.time()+(estimate+reserve)*60>=DEADLINE:
        save(OUT/'FINISHED.json',dict(status='NOT_TRAINED_MEASURED_TIME',estimated_minutes=estimate,reserve=reserve));return
    records=[]
    for f in range(3):
        H.guard();p=R/f'tests/gpt_p4_configs/k04_f{f}.json';cfg=json.load(open(p))
        original=json.load(open(R/f'tests/gpt_h_configs/k04_f{f}_baseline.json'))
        assert cfg==yaml.safe_load(p.read_text())==fold_config(original)
        control=json.load(open(B/f'manifold/identity/fold{f}/k04/complete.json'))
        ref=json.load(open(REF/f'baseline/fold{f}/k04/complete.json'))
        for k in ['initial_state_sha256','order_sha256','train_images']:assert control[k]==ref[k]
        assert control['patient_overlap']==0
        d=OUT/f'fold{f}/k04';d.mkdir(parents=True);start=time.time();print('P4_START',f,flush=True)
        with (d/'driver.log').open('w') as log:
            subprocess.run([sys.executable,'-u','tests/gpt_p4_train.py','--config',str(p),'--out',str(d),
                '--run-id',f'P4_AGC_k04_f{f}','--data-split',str(R/'tests/gpt_oof3_20261029.json'),
                '--data-dir',str(Path.home()/'projects/cxr-data/extracted'),
                '--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320')],stdout=log,stderr=subprocess.STDOUT,check=True)
        a=np.load(d/'val_pred.npz');assert int(a['best_epoch'])==7;ids=a['study_ids'];idx=a['img_sidx']
        probs=np.zeros((len(ids),10),np.float64);np.add.at(probs,idx,a['img_probs'].astype(np.float64))
        counts=np.bincount(idx,minlength=len(ids));assert(counts>0).all()
        np.savez_compressed(d/'heldout.npz',study_ids=ids,y=a['labels'],probs=(probs/counts[:,None]).astype(np.float32))
        protocol=json.load(open(d/'h_protocol.json'))
        rec=dict(member=ref['member'],short='k04',fold=f,checkpoint=str((d/'epoch_07.pth').relative_to(R)),
            checkpoint_sha256=sha(d/'epoch_07.pth'),prediction_sha256=sha(d/'heldout.npz'),config_sha256=sha(p),
            initial_state_sha256=(d/'h_initial_sha.txt').read_text(),order_sha256=(d/'h_order_sha.txt').read_text(),
            train_images=protocol['train_images'],patient_overlap=protocol['patient_overlap'],
            setup=json.load(open(d/'p4_setup.json')),training_audit=json.load(open(d/'p4_training_audit.json')),
            minutes=(time.time()-start)/60,gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID'])
        for k in ['initial_state_sha256','order_sha256','train_images']:assert rec[k]==ref[k],(f,k)
        assert rec['patient_overlap']==0 and rec['setup']['setup_state_rng_unchanged']
        audit=rec['training_audit'];assert audit['attempted_batches']==[625,637,633][f]*7
        assert audit['successful_optimizer_calls']+audit['amp_skips']==audit['attempted_batches']
        assert audit['clipped_unit_visits']>0 and audit['new_linear_head_excluded']
        for name,digest in manifest.items():assert sha(R/name)==digest,name
        save(d/'complete.json',rec);records.append(rec);print('P4_COMPLETE',f,rec['minutes'],flush=True)
    save(OUT/'all_complete.json',records)
    subprocess.run([sys.executable,'-u','tests/gpt_p4_evaluate.py'],check=True)
    save(OUT/'FINISHED.json',dict(status='COMPLETE',job=os.environ['SLURM_JOB_ID'],summary_sha256=sha(OUT/'evaluation/summary.json')))


if __name__=='__main__':
    try:main()
    except BaseException:
        (B/f'P4_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc());raise
