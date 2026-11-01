"""Conditional O5 after all O4 evidence; never displace a production-priority O4 result."""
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
from gpt_o5_train import R,H
from gpt_o5_policy import DEADLINE,fold_config
from gpt_h_evaluate import sha
from gpt_n_cached_audit import save

B=R/'results/gpt_20261101_o';OUT=B/'depth_off';REF=R/'results/gpt_20261030_h'


def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(4);H.guard()
    prior=B/'pcgrad/evaluation/summary.json'
    finished=json.load(open(B/'pcgrad/FINISHED.json'))
    assert finished['status']=='COMPLETE' and finished['summary_sha256']==sha(prior)
    if json.load(open(prior))['review_ready']:
        save(B/'O5_DEFERRED_O4_PRIORITY.json',dict(reason='Complete O4 evidence requires production review first'));return
    history=[json.load(open(REF/f'baseline/fold{f}/k04/complete.json'))['minutes'] for f in range(3)]
    reserve=25
    if time.time()+(sum(history)*1.15+reserve)*60>=DEADLINE:
        save(B/'O5_NOT_STARTED_TIME.json',dict(estimated_minutes=sum(history)*1.15,reserve=reserve));return
    subprocess.run([sys.executable,'tests/test_gpt_o5_protocol.py'],check=True)
    OUT.mkdir()
    paths=['src/train.py','src/dataset.py','tests/gpt_h_train.py','tests/gpt_n4_train.py',
           'tests/gpt_o_train.py','tests/gpt_o_policy.py','tests/gpt_h_evaluate.py',
           'tests/gpt_n_cached_audit.py','tests/gpt_o5_depth.py','tests/gpt_o5_policy.py',
           'tests/gpt_o5_train.py','tests/gpt_o5_smoke.py','tests/gpt_o5_run.py',
           'tests/gpt_o5_evaluate.py','tests/test_gpt_o5_protocol.py','ops/perclass_w02.json',
           'tests/gpt_oof3_20261029.json','results/gpt_20261101_o/ROUND_O5_PROTOCOL_CN.txt']
    paths += [f'tests/gpt_o5_configs/k04_f{f}.json' for f in range(3)]
    for p in paths:subprocess.run(['git','ls-files','--error-unmatch',p],check=True,stdout=subprocess.DEVNULL)
    manifest={p:sha(R/p) for p in paths};save(OUT/'source_manifest.json',manifest)
    subprocess.run([sys.executable,'tests/gpt_o5_smoke.py'],check=True)
    smoke=json.load(open(OUT/'batch32_smoke.json'))
    estimate=max(sum(history)*1.15,sum([625,637,633])*7*smoke['seconds_per_step']/60+9)
    if time.time()+(estimate+reserve)*60>=DEADLINE:
        save(OUT/'FINISHED.json',dict(status='NOT_TRAINED_MEASURED_TIME',estimated_minutes=estimate,reserve=reserve));return
    records=[]
    for f in range(3):
        H.guard();p=R/f'tests/gpt_o5_configs/k04_f{f}.json';cfg=json.load(open(p))
        original=json.load(open(R/f'tests/gpt_h_configs/k04_f{f}_baseline.json'))
        assert cfg==yaml.safe_load(p.read_text())==fold_config(original)
        d=OUT/f'fold{f}/k04';d.mkdir(parents=True);start=time.time();print('O5_START',f,flush=True)
        with (d/'driver.log').open('w') as log:
            subprocess.run([sys.executable,'-u','tests/gpt_o5_train.py','--config',str(p),'--out',str(d),
                '--run-id',f'O5_depthoff_k04_f{f}','--data-split',str(R/'tests/gpt_oof3_20261029.json'),
                '--data-dir',str(Path.home()/'projects/cxr-data/extracted'),
                '--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320')],stdout=log,stderr=subprocess.STDOUT,check=True)
        a=np.load(d/'val_pred.npz');assert int(a['best_epoch'])==7;ids=a['study_ids'];idx=a['img_sidx']
        probs=np.zeros((len(ids),10),np.float64);np.add.at(probs,idx,a['img_probs'].astype(np.float64))
        counts=np.bincount(idx,minlength=len(ids));assert(counts>0).all()
        np.savez_compressed(d/'heldout.npz',study_ids=ids,y=a['labels'],probs=(probs/counts[:,None]).astype(np.float32))
        ref=json.load(open(REF/f'baseline/fold{f}/k04/complete.json'));protocol=json.load(open(d/'h_protocol.json'))
        rec=dict(member=ref['member'],short='k04',fold=f,checkpoint=str((d/'epoch_07.pth').relative_to(R)),
            checkpoint_sha256=sha(d/'epoch_07.pth'),prediction_sha256=sha(d/'heldout.npz'),config_sha256=sha(p),
            initial_state_sha256=(d/'h_initial_sha.txt').read_text(),order_sha256=(d/'h_order_sha.txt').read_text(),
            train_images=protocol['train_images'],patient_overlap=protocol['patient_overlap'],
            depth_audit=json.load(open(d/'o5_depth_protocol.json')),
            optimizer_audit=json.load(open(d/'o5_optimizer_audit.json')),
            minutes=(time.time()-start)/60,gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID'])
        for k in ['initial_state_sha256','order_sha256','train_images']:assert rec[k]==ref[k],(f,k)
        assert rec['patient_overlap']==0
        assert rec['optimizer_audit']['attempted_batches']==[625,637,633][f]*7
        for name,digest in manifest.items():assert sha(R/name)==digest,name
        save(d/'complete.json',rec);records.append(rec);print('O5_COMPLETE',f,rec['minutes'],flush=True)
    save(OUT/'all_complete.json',records)
    subprocess.run([sys.executable,'-u','tests/gpt_o5_evaluate.py'],check=True)
    save(OUT/'FINISHED.json',dict(status='COMPLETE',job=os.environ['SLURM_JOB_ID'],summary_sha256=sha(OUT/'evaluation/summary.json')))


if __name__=='__main__':
    try:main()
    except BaseException:
        (B/f'O5_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc());raise
