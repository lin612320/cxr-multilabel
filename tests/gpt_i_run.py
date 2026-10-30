"""Serial, resumable only from verified completed models; never overwrite partial runs."""
import os,sys,json,time,subprocess
from pathlib import Path
import numpy as np
import torch
from gpt_i_train import R,DEADLINE
from gpt_h_run import digest
O=R/'results/gpt_20261030_i';H=R/'results/gpt_20261030_h'

def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4)
    subprocess.run([sys.executable,'tests/test_gpt_i_protocol.py'],check=True)
    prot=json.load(open(R/'tests/gpt_h_configs/protocol.json'));events=[]
    for short in ['i05','w02']:
        rows=[r for r in prot['members'] if r['short']==short and r['arm']=='baseline'];assert len(rows)==3
        needed=sum(json.load(open(H/f'baseline/fold{f}/{short}/complete.json'))['minutes'] for f in range(3))*60*1.25+180
        if time.time()+needed>DEADLINE:
            events.append(dict(member=short,status='NOT_STARTED_TIME_BUDGET'));break
        complete=[]
        for row in rows:
            f=row['fold'];path=R/f'tests/gpt_i_configs/{short}_f{f}.json';cfg=json.load(open(path))
            old=json.load(open(R/row['path']));assert cfg.pop('i_probe_epochs')==1 and cfg==old
            out=O/'probe1'/f'fold{f}'/short;out.mkdir(parents=True,exist_ok=True);done=out/'complete.json'
            if done.exists():
                rec=json.load(open(done));assert digest(path)==rec['config_sha256'] and digest(out/'heldout.npz')==rec['prediction_sha256'];complete.append(rec);continue
            assert not (out/'driver.log').exists(),'Partial run: audit before recovery'
            start=time.time();print('I_START',short,f,flush=True)
            with (out/'driver.log').open('w') as log:
                subprocess.run([sys.executable,'-u','tests/gpt_i_train.py','--config',str(path),'--out',str(out),'--run-id',f'I_{short}_{f}','--data-split',str(R/'tests/gpt_oof3_20261029.json'),'--data-dir',str(Path.home()/'projects/cxr-data/extracted'),'--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320')],stdout=log,stderr=subprocess.STDOUT,check=True)
            d=np.load(out/'val_pred.npz');assert int(d['best_epoch'])==row['production_epoch']
            ids=d['study_ids'];s=np.zeros((len(ids),10),np.float64);idx=d['img_sidx'];np.add.at(s,idx,d['img_probs'].astype(np.float64));cnt=np.bincount(idx,minlength=len(ids));assert (cnt>0).all()
            np.savez_compressed(out/'heldout.npz',study_ids=ids,y=d['labels'],probs=(s/cnt[:,None]).astype(np.float32))
            ckpt=out/f"epoch_{row['production_epoch']:02d}.pth";rec=dict(member=row['member'],short=short,fold=f,arm='probe1',config_sha256=digest(path),checkpoint=str(ckpt.relative_to(R)),checkpoint_sha256=digest(ckpt),prediction_sha256=digest(out/'heldout.npz'),initial_state_sha256=(out/'h_initial_sha.txt').read_text(),order_sha256=(out/'h_order_sha.txt').read_text(),train_images=json.load(open(out/'h_protocol.json'))['train_images'],minutes=(time.time()-start)/60,job=os.environ['SLURM_JOB_ID'])
            baseline=json.load(open(H/f'baseline/fold{f}/{short}/complete.json'))
            for k in ['initial_state_sha256','order_sha256','train_images']:assert rec[k]==baseline[k],(short,f,k)
            assert json.load(open(out/'probe_integrity.json'))['backbone_including_buffers_unchanged']
            assert json.load(open(out/'unfreeze_integrity.json'))['backbone_changed_after_unfreezing']
            done.write_text(json.dumps(rec,indent=2));complete.append(rec);print('I_COMPLETE',json.dumps(rec),flush=True)
        (O/f'{short}_complete.json').write_text(json.dumps(complete,indent=2))
        subprocess.run([sys.executable,'-u','tests/gpt_i_evaluate.py'],check=True)
        events.append(dict(member=short,status='COMPLETE'));(O/'events.json').write_text(json.dumps(events,indent=2))
        if (O/'FULL_TRAINING_REVIEW_READY.json').exists():break
    (O/'events.json').write_text(json.dumps(events,indent=2));print('I_FINISHED',events,flush=True)
if __name__=='__main__':main()
