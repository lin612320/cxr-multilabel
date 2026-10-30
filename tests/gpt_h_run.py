"""One serial Slurm worker. Full baseline first; only complete 3-fold arms are compared."""
import argparse, os, sys, json, subprocess, hashlib, time
from pathlib import Path
import numpy as np
import torch
from gpt_h_train import R, guard

def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['baseline','weighted'],required=True)
    ap.add_argument('--fold',type=int)
    ap.add_argument('--member')
    a=ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(4); guard()
    subprocess.run([sys.executable,'tests/test_gpt_h_protocol.py'],cwd=R,check=True)
    protocol=json.load(open(R/'tests/gpt_h_configs/protocol.json'))
    O=R/'results/gpt_20261030_h'
    if a.phase=='weighted':
        assert a.member in protocol['weighted_priority']
        for f in range(3):
            assert (O/f'baseline_fold{f}_complete.json').exists(), 'Full baseline must finish first'
        rows=[r for r in protocol['members'] if r['arm']=='patient05' and r['short']==a.member]
        assert len(rows)==3
    else:
        assert a.fold in (0,1,2)
        ssl_complete=O/f'ssl/fold{a.fold}/complete.json'
        if not ssl_complete.exists():
            subprocess.run([sys.executable,'-u','tests/gpt_h_ssl.py','--fold',str(a.fold)],cwd=R,check=True)
        assert json.load(open(ssl_complete))['epochs']==100
        rows=[r for r in protocol['members'] if r['arm']=='baseline' and r['fold']==a.fold]
        assert len(rows)==7
    completed=[]
    for r in rows:
        guard()
        cfgpath=R/r['path'];cfg=json.load(open(cfgpath))
        assert digest(cfgpath)==r['config_sha256']
        out=O/r['arm']/f"fold{r['fold']}"/r['short'];out.mkdir(parents=True,exist_ok=True)
        done=out/'complete.json'
        if done.exists():
            old=json.load(open(done));assert old['config_sha256']==r['config_sha256']
            assert digest(out/'heldout.npz')==old['prediction_sha256']
            completed.append(old);continue
        assert not (out/'train.log').exists(), 'Partial training requires explicit recovery audit'
        if cfg.get('init_from'):
            init=R/cfg['init_from']; proof=json.load(open(init.parent/'complete.json'))
            assert digest(init)==proof['sha256'] and proof['epochs']==100
        print('H_START',r,flush=True); start=time.time()
        with (out/'driver.log').open('w') as log:
            subprocess.run([sys.executable,'-u','tests/gpt_h_train.py','--config',str(cfgpath),
                '--out',str(out),'--run-id',f"H_{r['short']}_f{r['fold']}_{r['arm']}",
                '--data-split',str(R/'tests/gpt_oof3_20261029.json'),
                '--data-dir',str(Path.home()/'projects/cxr-data/extracted'),
                '--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320')],
                cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True)
        d=np.load(out/'val_pred.npz')
        assert int(d['best_epoch'])==r['production_epoch']
        ids=d['study_ids'];sums=np.zeros((len(ids),10),np.float64)
        ix=d['img_sidx'];np.add.at(sums,ix,d['img_probs'].astype(np.float64))
        cnt=np.bincount(ix,minlength=len(ids));assert (cnt>0).all()
        pred=(sums/cnt[:,None]).astype(np.float32)
        assert pred.shape==(len(ids),10) and np.isfinite(pred).all()
        np.savez_compressed(out/'heldout.npz',study_ids=ids,probs=pred,y=d['labels'])
        ckpt=out/f"epoch_{r['production_epoch']:02d}.pth"
        rec=dict(r,checkpoint=str(ckpt.relative_to(R)),checkpoint_sha256=digest(ckpt),
                 prediction_sha256=digest(out/'heldout.npz'),minutes=(time.time()-start)/60,
                 initial_state_sha256=(out/'h_initial_sha.txt').read_text(),
                 order_sha256=(out/'h_order_sha.txt').read_text(),
                 train_images=json.load(open(out/'h_protocol.json'))['train_images'],
                 gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID'])
        if r['arm']=='patient05':
            baseline=json.load(open(O/'baseline'/f"fold{r['fold']}"/r['short']/'complete.json'))
            for k in ('initial_state_sha256','order_sha256','train_images'):
                assert rec[k]==baseline[k],(k,rec[k],baseline[k])
        done.write_text(json.dumps(rec,indent=2));completed.append(rec)
        print('H_MEMBER_COMPLETE',json.dumps(rec),flush=True)
    name=f"baseline_fold{a.fold}_complete.json" if a.phase=='baseline' else f"patient05_{a.member}_complete.json"
    (O/name).write_text(json.dumps(completed,indent=2));print('H_PHASE_COMPLETE',name,flush=True)

if __name__=='__main__':main()
