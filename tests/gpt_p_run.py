"""Fixed hidden-state Mixup versus identity hook, with full-production reserve."""
import json,os,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import yaml
from gpt_p_train import R,H
from gpt_p_mix import RECIPE
from gpt_p_policy import DEADLINE
from gpt_h_evaluate import sha
from gpt_n_cached_audit import save

B=R/'results/gpt_20261101_p';OUT=B/'manifold';REF=R/'results/gpt_20261030_h'


def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4);H.guard()
    # Initial conservative admission, followed by measured actual batch32 time.
    history=[json.load(open(REF/f'baseline/fold{f}/k04/complete.json'))['minutes'] for f in range(3)]
    if time.time()+(sum(history)*2*1.25+40)*60>=DEADLINE:
        save(B/'P_NOT_STARTED_TIME.json',dict(initial_estimate=sum(history)*2*1.25,reserve=40));return
    subprocess.run([sys.executable,'tests/test_gpt_p_protocol.py'],check=True)
    OUT.mkdir()
    paths=['src/train.py','src/dataset.py','tests/gpt_h_train.py','tests/gpt_n4_train.py',
           'tests/gpt_h_evaluate.py','tests/gpt_n_cached_audit.py','tests/gpt_o_policy.py','tests/gpt_o_train.py','tests/gpt_p_policy.py',
           'tests/gpt_p_mix.py','tests/gpt_p_train.py','tests/gpt_p_run.py','tests/gpt_p_evaluate.py',
           'tests/gpt_p_smoke.py','tests/test_gpt_p_protocol.py','ops/perclass_w02.json','tests/gpt_oof3_20261029.json','results/gpt_20261101_p/ROUND_P1_PROTOCOL_CN.txt']
    paths += [f'tests/gpt_p_configs/{a}_f{f}.json' for a in ['identity','manifold'] for f in range(3)]
    for p in paths:subprocess.run(['git','ls-files','--error-unmatch',p],check=True,stdout=subprocess.DEVNULL)
    manifest={p:sha(R/p) for p in paths};save(OUT/'source_manifest.json',manifest)
    subprocess.run([sys.executable,'tests/gpt_p_smoke.py'],check=True)
    smoke=json.load(open(OUT/'batch32_smoke.json'))
    # Whole-fold history includes loading, validation and checkpoint saving.
    nominal=sum([625,637,633])*7
    estimate=max(sum(history)*2*1.25,nominal*sum(smoke['seconds_per_step'].values())/60+12)
    if time.time()+(estimate+40)*60>=DEADLINE:
        save(OUT/'FINISHED.json',dict(status='NOT_TRAINED_MEASURED_TIME',estimated_minutes=estimate,reserve=40));return
    records=[]
    for arm,project in [('identity',False),('manifold',True)]:
        for f in range(3):
            H.guard();p=R/f'tests/gpt_p_configs/{arm}_f{f}.json';cfg=json.load(open(p))
            base=json.load(open(R/f'tests/gpt_h_configs/k04_f{f}_baseline.json'))
            assert cfg==yaml.safe_load(p.read_text())==dict(base,p_recipe=RECIPE,p_mix=project)
            d=OUT/f'{arm}/fold{f}/k04';d.mkdir(parents=True);start=time.time();print('P_START',arm,f,flush=True)
            with (d/'driver.log').open('w') as log:
                subprocess.run([sys.executable,'-u','tests/gpt_p_train.py','--config',str(p),'--out',str(d),
                    '--run-id',f'P_{arm}_k04_f{f}','--data-split',str(R/'tests/gpt_oof3_20261029.json'),
                    '--data-dir',str(Path.home()/'projects/cxr-data/extracted'),
                    '--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320')],stdout=log,stderr=subprocess.STDOUT,check=True)
            a=np.load(d/'val_pred.npz');assert int(a['best_epoch'])==7;ids=a['study_ids'];idx=a['img_sidx']
            probs=np.zeros((len(ids),10),np.float64);np.add.at(probs,idx,a['img_probs'].astype(np.float64));counts=np.bincount(idx,minlength=len(ids));assert(counts>0).all()
            np.savez_compressed(d/'heldout.npz',study_ids=ids,y=a['labels'],probs=(probs/counts[:,None]).astype(np.float32))
            ref=json.load(open(REF/f'baseline/fold{f}/k04/complete.json'));protocol=json.load(open(d/'h_protocol.json'))
            rec=dict(member=ref['member'],short='k04',fold=f,arm=arm,checkpoint=str((d/'epoch_07.pth').relative_to(R)),
                checkpoint_sha256=sha(d/'epoch_07.pth'),prediction_sha256=sha(d/'heldout.npz'),config_sha256=sha(p),
                initial_state_sha256=(d/'h_initial_sha.txt').read_text(),order_sha256=(d/'h_order_sha.txt').read_text(),
                train_images=protocol['train_images'],patient_overlap=protocol['patient_overlap'],
                training_audit=json.load(open(d/'p_training_audit.json')),minutes=(time.time()-start)/60,
                gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID'])
            for k in ['initial_state_sha256','order_sha256','train_images']:assert rec[k]==ref[k],(arm,f,k)
            assert rec['patient_overlap']==0
            assert rec['training_audit']['attempted_batches']==[625,637,633][f]*7
            if arm=='manifold':
                prior=json.load(open(OUT/f'identity/fold{f}/k04/complete.json'))
                assert rec['training_audit']['private_rng_event_sha256']==prior['training_audit']['private_rng_event_sha256']
            for name,digest in manifest.items():assert sha(R/name)==digest,name
            save(d/'complete.json',rec);records.append(rec);print('P_COMPLETE',arm,f,rec['minutes'],flush=True)
    save(OUT/'paired_complete.json',records)
    subprocess.run([sys.executable,'-u','tests/gpt_p_evaluate.py'],check=True)
    save(OUT/'FINISHED.json',dict(status='COMPLETE',job=os.environ['SLURM_JOB_ID'],summary_sha256=sha(OUT/'evaluation/summary.json')))

if __name__=='__main__':
    try:main()
    except BaseException:
        (B/f'P_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc());raise
