"""Serial, resumable only from verified completed models; never overwrite partial runs."""
import os,sys,json,time,subprocess
from pathlib import Path
import numpy as np
import torch
from gpt_j_train import R,DEADLINE
from gpt_h_run import digest
O=R/'results/gpt_20261031_j';H=R/'results/gpt_20261030_h'

def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4)
    subprocess.run([sys.executable,'tests/test_gpt_j_protocol.py'],check=True)
    prot=json.load(open(R/'tests/gpt_h_configs/protocol.json'));events=[]
    for short in ['w02','i05']:
        rows=[r for r in prot['members'] if r['short']==short and r['arm']=='baseline'];assert len(rows)==3
        needed=sum(json.load(open(H/f'baseline/fold{f}/{short}/complete.json'))['minutes'] for f in range(3))*60*1.25+180
        if time.time()+needed>DEADLINE:
            events.append(dict(member=short,status='NOT_STARTED_TIME_BUDGET'));break
        complete=[]
        for row in rows:
            f=row['fold'];path=R/f'tests/gpt_j_configs/{short}_f{f}.json';cfg=json.load(open(path))
            old=json.load(open(R/row['path']));assert cfg.pop('j_robust')=={'q':.7,'alpha':.5} and cfg==old
            out=O/'robust'/f'fold{f}'/short;out.mkdir(parents=True,exist_ok=True);done=out/'complete.json'
            if done.exists():
                rec=json.load(open(done));assert digest(path)==rec['config_sha256'] and digest(out/'heldout.npz')==rec['prediction_sha256'];complete.append(rec);continue
            assert not (out/'driver.log').exists(),'Partial run: audit before recovery'
            start=time.time();print('J_START',short,f,flush=True)
            with (out/'driver.log').open('w') as log:
                subprocess.run([sys.executable,'-u','tests/gpt_j_train.py','--config',str(path),'--out',str(out),'--run-id',f'J_{short}_{f}','--data-split',str(R/'tests/gpt_oof3_20261029.json'),'--data-dir',str(Path.home()/'projects/cxr-data/extracted'),'--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320')],stdout=log,stderr=subprocess.STDOUT,check=True)
            d=np.load(out/'val_pred.npz');assert int(d['best_epoch'])==row['production_epoch']
            ids=d['study_ids'];s=np.zeros((len(ids),10),np.float64);idx=d['img_sidx'];np.add.at(s,idx,d['img_probs'].astype(np.float64));cnt=np.bincount(idx,minlength=len(ids));assert (cnt>0).all()
            np.savez_compressed(out/'heldout.npz',study_ids=ids,y=d['labels'],probs=(s/cnt[:,None]).astype(np.float32))
            ckpt=out/f"epoch_{row['production_epoch']:02d}.pth";rec=dict(member=row['member'],short=short,fold=f,arm='robust',config_sha256=digest(path),checkpoint=str(ckpt.relative_to(R)),checkpoint_sha256=digest(ckpt),prediction_sha256=digest(out/'heldout.npz'),initial_state_sha256=(out/'h_initial_sha.txt').read_text(),order_sha256=(out/'h_order_sha.txt').read_text(),train_images=json.load(open(out/'h_protocol.json'))['train_images'],minutes=(time.time()-start)/60,job=os.environ['SLURM_JOB_ID'])
            baseline=json.load(open(H/f'baseline/fold{f}/{short}/complete.json'))
            for k in ['initial_state_sha256','order_sha256','train_images']:assert rec[k]==baseline[k],(short,f,k)
            assert all(json.load(open(out/'j_training_integrity.json')).values())
            done.write_text(json.dumps(rec,indent=2));complete.append(rec);print('J_COMPLETE',json.dumps(rec),flush=True)
        (O/f'{short}_complete.json').write_text(json.dumps(complete,indent=2))
        subprocess.run([sys.executable,'-u','tests/gpt_j_evaluate.py'],check=True)
        events.append(dict(member=short,status='COMPLETE'));(O/'events.json').write_text(json.dumps(events,indent=2))
        if (O/'FULL_TRAINING_REVIEW_READY.json').exists():break
    (O/'events.json').write_text(json.dumps(events,indent=2));print('J_FINISHED',events,flush=True)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        (O/('FAILURE_'+str(os.environ.get('SLURM_JOB_ID'))+'.json')).write_text(json.dumps(dict(error=repr(exc),time=time.time()),indent=2))
        raise
