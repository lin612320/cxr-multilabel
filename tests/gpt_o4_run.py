"""Fixed paired grouped PCGrad, admitted only after O3 and with production reserve."""
import json,os,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import yaml
from gpt_o4_train import R,H
from gpt_o4_pcgrad import RECIPE
from gpt_o_policy import DEADLINE
from gpt_h_evaluate import sha
from gpt_n_cached_audit import save

B=R/'results/gpt_20261101_o';OUT=B/'pcgrad';REF=R/'results/gpt_20261030_h'


def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4);H.guard()
    p=B/'budget_full/summary.json';assert json.load(open(B/'budget_full/FINISHED.json'))['summary_sha256']==sha(p)
    if json.load(open(p))['deployment_review_eligible']:
        save(B/'O4_DEFERRED_O3_PRIORITY.json',dict(reason='Review O3 complete production candidate first'));return
    # Initial conservative admission, followed by measured actual batch32 time.
    history=[json.load(open(REF/f'baseline/fold{f}/k04/complete.json'))['minutes'] for f in range(3)]
    if time.time()+(sum(history)*2*1.55+40)*60>=DEADLINE:
        save(B/'O4_NOT_STARTED_TIME.json',dict(initial_estimate=sum(history)*2*1.55,reserve=40));return
    subprocess.run([sys.executable,'tests/test_gpt_o4_protocol.py'],check=True)
    OUT.mkdir()
    paths=['src/train.py','src/dataset.py','tests/gpt_h_train.py','tests/gpt_n4_train.py',
           'tests/gpt_h_evaluate.py','tests/gpt_n_cached_audit.py','tests/gpt_o_policy.py','tests/gpt_o_train.py',
           'tests/gpt_o4_pcgrad.py','tests/gpt_o4_train.py','tests/gpt_o4_run.py','tests/gpt_o4_evaluate.py',
           'tests/gpt_o4_smoke.py','tests/test_gpt_o4_protocol.py','ops/perclass_w02.json','tests/gpt_oof3_20261029.json']
    paths += [f'tests/gpt_o4_configs/{a}_f{f}.json' for a in ['split_bce','pcgrad'] for f in range(3)]
    for p in paths:subprocess.run(['git','ls-files','--error-unmatch',p],check=True,stdout=subprocess.DEVNULL)
    manifest={p:sha(R/p) for p in paths};save(OUT/'source_manifest.json',manifest)
    subprocess.run([sys.executable,'tests/gpt_o4_smoke.py'],check=True)
    smoke=json.load(open(OUT/'batch32_smoke.json'))
    # Whole-fold historical includes loading, validation, saving; add measured excess backprop.
    nominal=sum([625,637,633])*7
    estimate=max(sum(history)*2*1.55,nominal*sum(smoke['seconds_per_step'].values())/60+12)
    if time.time()+(estimate+40)*60>=DEADLINE:
        save(OUT/'FINISHED.json',dict(status='NOT_TRAINED_MEASURED_TIME',estimated_minutes=estimate,reserve=40));return
    records=[]
    for arm,project in [('split_bce',False),('pcgrad',True)]:
        for f in range(3):
            H.guard();p=R/f'tests/gpt_o4_configs/{arm}_f{f}.json';cfg=json.load(open(p))
            base=json.load(open(R/f'tests/gpt_h_configs/k04_f{f}_baseline.json'))
            assert cfg==yaml.safe_load(p.read_text())==dict(base,o4_recipe=RECIPE,o4_project=project)
            d=OUT/f'{arm}/fold{f}/k04';d.mkdir(parents=True);start=time.time();print('O4_START',arm,f,flush=True)
            with (d/'driver.log').open('w') as log:
                subprocess.run([sys.executable,'-u','tests/gpt_o4_train.py','--config',str(p),'--out',str(d),
                    '--run-id',f'O4_{arm}_k04_f{f}','--data-split',str(R/'tests/gpt_oof3_20261029.json'),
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
                gradient_audit=json.load(open(d/'o4_gradient_audit.json')),minutes=(time.time()-start)/60,
                gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID'])
            for k in ['initial_state_sha256','order_sha256','train_images']:assert rec[k]==ref[k],(arm,f,k)
            assert rec['patient_overlap']==0
            for name,digest in manifest.items():assert sha(R/name)==digest,name
            save(d/'complete.json',rec);records.append(rec);print('O4_COMPLETE',arm,f,rec['minutes'],flush=True)
    save(OUT/'paired_complete.json',records)
    subprocess.run([sys.executable,'-u','tests/gpt_o4_evaluate.py'],check=True)
    save(OUT/'FINISHED.json',dict(status='COMPLETE',job=os.environ['SLURM_JOB_ID'],summary_sha256=sha(OUT/'evaluation/summary.json')))

if __name__=='__main__':
    try:main()
    except BaseException:
        (B/f'O4_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc());raise
