"""Fixed Lookahead optimizer, original loss and H endpoints."""
import json,os,sys,time,subprocess,traceback
from pathlib import Path
import numpy as np
import torch
from gpt_n6_train import R,DEADLINE,H as Adapter
from gpt_h_evaluate import sha
from gpt_n_cached_audit import save
O=R/'results/gpt_20261031_n/lookahead';H=R/'results/gpt_20261030_h'

def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4);Adapter.guard();O.mkdir()
    n=json.load(open(O.parent/'N5_FINAL_REVIEW.json'));assert n['decision']=='HOLD' and not n['production_approved']
    prior=O.parent/'anchor'; ps=json.load(open(prior/'evaluation/summary.json'))
    assert ps['completed_members']==['k04'] and not ps['review_ready']
    assert n['summary_sha256']==sha(prior/'evaluation/summary.json')==json.load(open(prior/'FINISHED.json'))['summary_sha256']
    subprocess.run([sys.executable,'tests/test_gpt_n6_protocol.py'],check=True)
    subprocess.run([sys.executable,'tests/gpt_n6_smoke.py'],check=True)
    protocol=json.load(open(R/'tests/gpt_h_configs/protocol.json'))
    save(O/'source_manifest.json',{p:sha(R/p) for p in ['src/train.py','tests/gpt_h_train.py','tests/gpt_n6_train.py','tests/gpt_n6_run.py','tests/gpt_n6_evaluate.py','tests/test_gpt_n6_protocol.py','tests/gpt_n6_smoke.py','ops/perclass_w02.json','tests/gpt_oof3_20261029.json']})
    for short in ['k04']:
        rows=[r for r in protocol['members'] if r['short']==short and r['arm']=='baseline'];assert len(rows)==3
        estimated=sum(json.load(open(H/f'baseline/fold{f}/{short}/complete.json'))['minutes'] for f in range(3))*1.2
        if time.time()+(estimated+5)*60>DEADLINE:
            save(O/f'{short}_NOT_STARTED_TIME_BUDGET.json',dict(estimated_minutes=estimated,reserve_minutes=5));break
        done=[]
        for row in rows:
            Adapter.guard();f=row['fold'];path=R/f'tests/gpt_n6_configs/{short}_f{f}.json';cfg=json.load(open(path));base=json.load(open(R/row['path']));assert cfg==dict(base,n6_k=5,n6_alpha=.5)
            out=O/f'models/fold{f}/{short}';out.mkdir(parents=True);start=time.time();print('N6_START',short,f,flush=True)
            with (out/'driver.log').open('w') as log:
                subprocess.run([sys.executable,'-u','tests/gpt_n6_train.py','--config',str(path),'--out',str(out),'--run-id',f'N6_{short}_{f}','--data-split',str(R/'tests/gpt_oof3_20261029.json'),'--data-dir',str(Path.home()/'projects/cxr-data/extracted'),'--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320')],stdout=log,stderr=subprocess.STDOUT,check=True)
            d=np.load(out/'val_pred.npz');assert int(d['best_epoch'])==row['production_epoch'];ids=d['study_ids'];p=np.zeros((len(ids),10),np.float64);idx=d['img_sidx'];np.add.at(p,idx,d['img_probs'].astype(np.float64));cnt=np.bincount(idx,minlength=len(ids));assert (cnt>0).all()
            np.savez_compressed(out/'heldout.npz',study_ids=ids,y=d['labels'],probs=(p/cnt[:,None]).astype(np.float32));ck=out/f"epoch_{row['production_epoch']:02d}.pth"
            rec=dict(member=row['member'],short=short,fold=f,checkpoint=str(ck.relative_to(R)),checkpoint_sha256=sha(ck),prediction_sha256=sha(out/'heldout.npz'),config_sha256=sha(path),initial_state_sha256=(out/'h_initial_sha.txt').read_text(),order_sha256=(out/'h_order_sha.txt').read_text(),train_images=json.load(open(out/'h_protocol.json'))['train_images'],minutes=(time.time()-start)/60,gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID'])
            baseline=json.load(open(H/f'baseline/fold{f}/{short}/complete.json'))
            for key in ['initial_state_sha256','order_sha256','train_images']:assert rec[key]==baseline[key],(short,f,key)
            assert json.load(open(out/'h_protocol.json'))['patient_overlap']==0
            integrity=json.load(open(out/'n6_training_integrity.json'));assert integrity['slow_equals_model'] and integrity['successful_optimizer_calls']>0
            save(out/'complete.json',rec);done.append(rec);print('N6_COMPLETE',short,f,rec['minutes'],flush=True)
        save(O/f'{short}_complete.json',done);subprocess.run([sys.executable,'-u','tests/gpt_n6_evaluate.py'],check=True)
        if (O/'FULL_TRAINING_REVIEW_READY.json').exists():print('N6_STOP_FOR_PRODUCTION_REVIEW',flush=True);break
    save(O/'FINISHED.json',dict(job=os.environ['SLURM_JOB_ID'],at=time.time(),summary_sha256=sha(O/'evaluation/summary.json') if (O/'evaluation/summary.json').exists() else None))

if __name__=='__main__':
    try:main()
    except BaseException:
        O.parent.mkdir(exist_ok=True);(O.parent/f'N6_FAILURE_{os.environ.get("SLURM_JOB_ID")}.txt').write_text(traceback.format_exc());raise
