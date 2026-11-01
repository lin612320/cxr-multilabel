"""One preregistered input-domain intervention, admitted after O1 and a pixel audit."""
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
from gpt_o2_train import R, H
from gpt_o2_window import RECIPE, bounds, window, wrap_cache
from gpt_o_policy import DEADLINE
from gpt_h_evaluate import sha
from gpt_n_cached_audit import save
from src.dataset import CXRCache, CXRDataset, load_label_map
from src.train import build_model

B = R/'results/gpt_20261101_o'
OUT = B/'window'
REF = R/'results/gpt_20261030_h'


def audit_pixels(cache):
    reports = {}
    for split in ['train','valid']:
        rows=[]
        for i in cache.by_split[split]:
            H.guard();a=cache.image(i);lo,hi,fallback=bounds(a)
            rows.append((lo,hi,hi-lo,int(fallback)))
        ar=np.asarray(rows);assert len(ar)=={'train':30344,'valid':1422}[split]
        reports[split]=dict(images=len(ar),fallback_fraction=float(ar[:,3].mean()),
            width_quantiles=np.quantile(ar[:,2],[0,.1,.25,.5,.75,.9,1]).tolist(),
            strong_window_fraction=float(((ar[:,2]<=212)&(ar[:,3]==0)).mean()))
    reports['admitted']=reports['train']['strong_window_fraction']>=.25
    reports['test_images_read']=0
    save(OUT/'pixel_audit.json',reports)
    return reports


def smoke(cache):
    from torch.utils.data import DataLoader
    cfg=json.load(open(R/'tests/gpt_o2_configs/k04_f0.json'))
    labels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/train.csv')
    ds=CXRDataset(wrap_cache(cache),'train',labels,None,False,cfg['norm_mean'],cfg['norm_std'])
    batch=next(iter(DataLoader(ds,batch_size=32,num_workers=0,shuffle=False)))
    net=build_model('convnext_small',10,False,size=320).cuda().train()
    opt=torch.optim.AdamW(net.parameters(),lr=.0001);scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    torch.cuda.reset_peak_memory_stats()
    with torch.amp.autocast('cuda',dtype=torch.float16):
        z=net(batch['image'].cuda().repeat(1,3,1,1))
        loss=torch.nn.functional.binary_cross_entropy_with_logits(z.float(),batch['label'].cuda())
    scaler.scale(loss).backward();scaler.unscale_(opt)
    assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    save(OUT/'batch32_smoke.json',dict(status='PASS',loss=float(loss.detach()),
         finite_gradients=True,smoke_scale=1024,peak_bytes=torch.cuda.max_memory_allocated(),input_recipe=RECIPE))
    del net,opt,scaler,batch;gc.collect();torch.cuda.empty_cache()


def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(4);H.guard()
    o1=B/'spectral_full';assert json.load(open(o1/'FINISHED.json'))['summary_sha256']==sha(o1/'summary.json')
    if json.load(open(o1/'summary.json'))['deployment_review_eligible']:
        save(B/'O2_DEFERRED_O1_PRIORITY.json',dict(reason='O1 deployment review first'));return
    estimated=sum(json.load(open(REF/f'baseline/fold{f}/k04/complete.json'))['minutes'] for f in range(3))*1.3
    if time.time()+(estimated+45)*60>=DEADLINE:
        save(B/'O2_DEFERRED_TIME.json',dict(estimated_threefold_minutes=estimated,reserve=45));return
    subprocess.run([sys.executable,'tests/test_gpt_o2_protocol.py'],check=True)
    OUT.mkdir()
    files=['src/train.py','src/dataset.py','tests/gpt_h_train.py','tests/gpt_o_policy.py',
           'tests/gpt_o2_window.py','tests/gpt_o2_train.py','tests/gpt_o2_run.py',
           'tests/gpt_o2_evaluate.py','tests/test_gpt_o2_protocol.py',
           'ops/perclass_w02.json','tests/gpt_oof3_20261029.json']+[f'tests/gpt_o2_configs/k04_f{f}.json' for f in range(3)]
    manifest={p:sha(R/p) for p in files}
    for p in files:subprocess.run(['git','ls-files','--error-unmatch',p],check=True,stdout=subprocess.DEVNULL)
    save(OUT/'source_manifest.json',manifest)
    cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320')
    if not audit_pixels(cache)['admitted']:
        save(OUT/'FINISHED.json',dict(status='NOT_TRAINED_PIXEL_GATE',no_candidate=True));return
    smoke(cache);records=[]
    for f in range(3):
        H.guard();p=R/f'tests/gpt_o2_configs/k04_f{f}.json';cfg=json.load(open(p))
        base=json.load(open(R/f'tests/gpt_h_configs/k04_f{f}_baseline.json'))
        assert cfg==yaml.safe_load(p.read_text())==dict(base,o2_window=RECIPE)
        out=OUT/f'models/fold{f}/k04';out.mkdir(parents=True);start=time.time()
        with (out/'driver.log').open('w') as log:
            subprocess.run([sys.executable,'-u','tests/gpt_o2_train.py','--config',str(p),'--out',str(out),
                '--run-id',f'O2_k04_f{f}','--data-split',str(R/'tests/gpt_oof3_20261029.json'),
                '--data-dir',str(Path.home()/'projects/cxr-data/extracted'),
                '--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320')],stdout=log,stderr=subprocess.STDOUT,check=True)
        d=np.load(out/'val_pred.npz');assert int(d['best_epoch'])==7
        ids=d['study_ids'];probs=np.zeros((len(ids),10),np.float64);idx=d['img_sidx']
        np.add.at(probs,idx,d['img_probs'].astype(np.float64));cnt=np.bincount(idx,minlength=len(ids));assert (cnt>0).all()
        np.savez_compressed(out/'heldout.npz',study_ids=ids,y=d['labels'],probs=(probs/cnt[:,None]).astype(np.float32))
        ref=json.load(open(REF/f'baseline/fold{f}/k04/complete.json'))
        rec=dict(member=ref['member'],short='k04',fold=f,checkpoint=str((out/'epoch_07.pth').relative_to(R)),
            checkpoint_sha256=sha(out/'epoch_07.pth'),prediction_sha256=sha(out/'heldout.npz'),
            config_sha256=sha(p),initial_state_sha256=(out/'h_initial_sha.txt').read_text(),
            order_sha256=(out/'h_order_sha.txt').read_text(),train_images=json.load(open(out/'h_protocol.json'))['train_images'],
            minutes=(time.time()-start)/60,gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID'])
        for k in ['initial_state_sha256','order_sha256','train_images']:assert rec[k]==ref[k],(f,k)
        assert json.load(open(out/'h_protocol.json'))['patient_overlap']==0
        assert all(json.load(open(out/'o2_training_integrity.json')).values())
        assert json.load(open(out/'o2_input_audit.json'))['recipe']==RECIPE
        for name,digest in manifest.items():assert sha(R/name)==digest,name
        save(out/'complete.json',rec);records.append(rec)
        print('O2_FOLD_COMPLETE',f,rec['minutes'],flush=True)
    save(OUT/'k04_complete.json',records)
    subprocess.run([sys.executable,'-u','tests/gpt_o2_evaluate.py'],check=True)
    save(OUT/'FINISHED.json',dict(job=os.environ['SLURM_JOB_ID'],summary_sha256=sha(OUT/'evaluation/summary.json')))


if __name__=='__main__':
    try:main()
    except BaseException:
        (B/f'O2_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc());raise
