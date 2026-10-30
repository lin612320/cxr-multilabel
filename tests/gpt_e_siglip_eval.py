"""Production FP16 reevaluation of fixed SigLIP2, no test input."""
import os,json,gc,sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R)); O=R/'results/gpt_20261030_e'
from gpt_e_siglip_portable import SiglipClassifier as DinoClassifier
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import study_labels_from
from datetime import datetime
import time,hashlib
DEADLINE=datetime.fromisoformat('2026-10-30T11:40:00+08:00').timestamp()
def guard():
    if time.time()>=DEADLINE: raise RuntimeError('COMPUTE_DEADLINE_REACHED')
@torch.no_grad()
def main():
    assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available(); torch.set_num_threads(4); data=Path.home()/'projects/cxr-data/extracted/cxr_first'; cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); splits=json.load(open(R/'tests/gpt_oof3_20261029.json'))['folds']; reports=[]
    for arm in ['siglip']:
        source=O/'siglip'
        for stage,f in [('oof',0),('oof',1),('oof',2),('full',0)]:
            guard(); dest=O/'production'/arm/stage/('fold'+str(f)); dest.mkdir(parents=True,exist_ok=True); ckpath=source/stage/('fold'+str(f))/'final.pth'; ck=torch.load(ckpath,map_location='cpu',weights_only=False); net=DinoClassifier(); net.load_state_dict(ck['model'],strict=True)
            for m in net.modules():
                if isinstance(m,(torch.nn.Linear,torch.nn.Conv2d)): m.half()
            if stage=='full': torch.save(dict(model=net.state_dict(),kind='dino',config=ck['config'],train_images=ck['train_images']),dest/'model.pth')
            net.cuda().eval()
            if stage=='oof' and f==0:
                from gpt_e_siglip import SiglipClassifier as Reference
                ref=Reference(False).cuda().eval(); ref.load_state_dict(ck['model'],strict=True); x=torch.rand(4,1,320,320,device='cuda')
                with torch.autocast('cuda',dtype=torch.float16): err=float((ref(x).float()-net(x).float()).abs().max())
                assert err<.01,err; (O/'siglip_portable_gpu.json').write_text(json.dumps(dict(strict_load=True,fp16_logit_max=err,job=os.environ['SLURM_JOB_ID']))); del ref; gc.collect(); torch.cuda.empty_cache()
            vs='train' if stage=='oof' else 'valid'; ids=splits[f]['val_studies'] if stage=='oof' else None; ds=CXRDataset(cache,vs,load_label_map(data/(vs+'.csv')),ids,False,0.,1.); sums=np.zeros((len(ds.study_list),10)); counts=np.zeros(len(ds.study_list),int)
            for b in DataLoader(ds,batch_size=32,shuffle=False,num_workers=2,pin_memory=True):
                guard()
                with torch.autocast('cuda',dtype=torch.float16): p=net(b['image'].cuda()).float().sigmoid().cpu().numpy()
                ix=b['study_idx'].numpy(); np.add.at(sums,ix,p); np.add.at(counts,ix,1)
            assert (counts>0).all() and counts.sum()==len(ds); p=(sums/counts[:,None]).astype(np.float32); y=study_labels_from(ds); np.savez_compressed(dest/'predictions.npz',study_ids=np.asarray(ds.study_list),y=y,probs=p); orig=np.load(source/stage/('fold'+str(f))/'predictions.npz'); assert np.array_equal(orig['study_ids'],ds.study_list); row=dict(arm=arm,stage=stage,fold=f,macro=float(roc_auc_score(y,p)),per_class=roc_auc_score(y,p,average=None).tolist(),bf16_max_delta=float(abs(p-orig['probs']).max()),training_checkpoint_sha256=hashlib.sha256(ckpath.read_bytes()).hexdigest(),train_images=ck['train_images'],job=os.environ['SLURM_JOB_ID'],precision='FP16 autocast / FP32 sigmoid / study mean float64 then float32'); (dest/'summary.json').write_text(json.dumps(row,indent=2)); reports.append(row); print('PRODUCTION_REEVALUATED',json.dumps(row),flush=True); del net,ck,ds; gc.collect(); torch.cuda.empty_cache()
    (O/'production/siglip_summary.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__': main()
