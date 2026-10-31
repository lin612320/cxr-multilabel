"""Run only after MixStyle is complete and does not merit production priority."""
import os,sys,json,time,subprocess
from pathlib import Path
import numpy as np
import torch
from gpt_l2_train import R,DEADLINE
from gpt_h_run import digest

O=R/'results/gpt_20261031_l/l2';H=R/'results/gpt_20261030_h'

def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4)
    O.mkdir(exist_ok=True)
    first=json.load(open(O.parent/'evaluation/summary.json'))
    assert set(first['candidates'])=={'baseline','mixstyle_replace_w02','mixstyle_replace_k04','mixstyle_cumulative_w02_k04'}
    if first['promising_for_full_training']:
        (O/'DEFERRED_FOR_MIXSTYLE_PRODUCTION.json').write_text(json.dumps(first['promising_for_full_training']))
        print('L2_DEFERRED_PRODUCTION_PRIORITY',flush=True);return
    # Almost doubled training cost; validation is still single-pass.
    # Leave 40 compute minutes for production/review, then 40 for packaging.
    baseline_minutes=sum(json.load(open(H/f'baseline/fold{f}/k04/complete.json'))['minutes'] for f in range(3))
    need=baseline_minutes*2*1.9*60+180
    if time.time()+need+40*60>DEADLINE:
        (O/'NOT_STARTED_TIME_BUDGET.json').write_text(json.dumps(dict(estimated_seconds=need,now=time.time(),deadline=DEADLINE)))
        print('L2_NOT_STARTED_TIME_BUDGET',flush=True);return
    subprocess.run([sys.executable,'tests/test_gpt_l2_protocol.py'],check=True)
    subprocess.run([sys.executable,'tests/gpt_l2_smoke.py'],check=True)
    prot=json.load(open(R/'tests/gpt_h_configs/protocol.json'))
    rows=[r for r in prot['members'] if r['short']=='k04' and r['arm']=='baseline'];assert len(rows)==3
    for arm,alpha in [('paired_bce',0.),('rdrop',1.)]:
        completed=[]
        for row in rows:
            assert time.time()<DEADLINE
            f=row['fold'];path=R/f'tests/gpt_l2_configs/{arm}_f{f}.json';cfg=json.load(open(path))
            original=json.load(open(R/row['path']));assert cfg.pop('l2_alpha')==alpha and cfg==original
            out=O/arm/f'fold{f}'/'k04';out.mkdir(parents=True,exist_ok=True);done=out/'complete.json'
            if done.exists():
                rec=json.load(open(done));assert rec['config_sha256']==digest(path) and rec['prediction_sha256']==digest(out/'heldout.npz');completed.append(rec);continue
            assert not (out/'driver.log').exists(),'Preserve partial runs; audit recovery separately'
            start=time.time();print('L2_START',arm,f,flush=True)
            with (out/'driver.log').open('w') as log:
                subprocess.run([sys.executable,'-u','tests/gpt_l2_train.py','--config',str(path),'--out',str(out),
                    '--run-id',f'L2_{arm}_{f}','--data-split',str(R/'tests/gpt_oof3_20261029.json'),
                    '--data-dir',str(Path.home()/'projects/cxr-data/extracted'),'--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320')],
                    stdout=log,stderr=subprocess.STDOUT,check=True)
            d=np.load(out/'val_pred.npz');assert int(d['best_epoch'])==row['production_epoch']
            ids=d['study_ids'];p=np.zeros((len(ids),10),np.float64);ind=d['img_sidx'];np.add.at(p,ind,d['img_probs'].astype(np.float64));n=np.bincount(ind,minlength=len(ids));assert (n>0).all()
            np.savez_compressed(out/'heldout.npz',study_ids=ids,y=d['labels'],probs=(p/n[:,None]).astype(np.float32))
            ckpt=out/f"epoch_{row['production_epoch']:02d}.pth"
            rec=dict(member=row['member'],short='k04',fold=f,arm=arm,alpha=alpha,config_sha256=digest(path),
                checkpoint=str(ckpt.relative_to(R)),checkpoint_sha256=digest(ckpt),prediction_sha256=digest(out/'heldout.npz'),
                initial_state_sha256=(out/'h_initial_sha.txt').read_text(),order_sha256=(out/'h_order_sha.txt').read_text(),
                train_images=json.load(open(out/'h_protocol.json'))['train_images'],minutes=(time.time()-start)/60,
                gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID'])
            base=json.load(open(H/f'baseline/fold{f}/k04/complete.json'))
            for k in ('initial_state_sha256','order_sha256','train_images'):assert rec[k]==base[k],(arm,f,k)
            assert all(json.load(open(out/'l2_training_integrity.json')).values())
            done.write_text(json.dumps(rec,indent=2));completed.append(rec);print('L2_COMPLETE',json.dumps(rec),flush=True)
        (O/f'{arm}_complete.json').write_text(json.dumps(completed,indent=2))
        subprocess.run([sys.executable,'-u','tests/gpt_l2_evaluate.py'],check=True)
    (O/'FINISHED.json').write_text(json.dumps(dict(at=time.time(),job=os.environ['SLURM_JOB_ID'])))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        O.mkdir(exist_ok=True)
        (O/('FAILURE_'+str(os.environ.get('SLURM_JOB_ID'))+'.json')).write_text(json.dumps(dict(error=repr(exc),time=time.time()),indent=2))
        raise
