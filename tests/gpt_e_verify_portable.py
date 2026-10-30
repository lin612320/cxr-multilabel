"""Verify standalone DINO state/logits, compact weights, FP16 validation and A100 latency."""
import os,sys,json,time,gc
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from gpt_e_dino import DinoClassifier as Reference,CXRCache,CXRDataset,load_label_map,study_labels_from,guard,sha,O
from gpt_e_dino_portable import DinoClassifier as Portable
@torch.no_grad()
def main():
    assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available(); torch.set_num_threads(4); guard()
    dest=O/'deployment_check'; dest.mkdir(exist_ok=True); ck=torch.load(O/'dino/full/fold0/final.pth',map_location='cpu',weights_only=False); ref=Reference(False).cuda().eval(); port=Portable().cuda().eval(); ref.load_state_dict(ck['model'],strict=True); port.load_state_dict(ck['model'],strict=True)
    cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); data=Path.home()/'projects/cxr-data/extracted/cxr_first'; ds=CXRDataset(cache,'valid',load_label_map(data/'valid.csv'),None,False,0.,1.); x=torch.stack([ds[i]['image'] for i in range(8)]).cuda(); a=ref(x); b=port(x); fp32=float((a-b).abs().max()); assert fp32<1e-4,fp32
    with torch.autocast('cuda',dtype=torch.float16): a=ref(x); b=port(x)
    fp16=float((a-b).abs().max()); assert fp16<.01,fp16
    for m in port.modules():
        if isinstance(m,(torch.nn.Linear,torch.nn.Conv2d)): m.half()
    with torch.autocast('cuda',dtype=torch.float16): c=port(x)
    compact_delta=float((a.float().sigmoid()-c.float().sigmoid()).abs().max()); assert compact_delta<.005,compact_delta
    path=dest/'dino_mixed.pth'; torch.save(dict(model={k:v.cpu() for k,v in port.state_dict().items()},kind='dino',train_images=30344,config=ck['config']),path); del ref,ck; gc.collect(); torch.cuda.empty_cache()
    sums=np.zeros((len(ds.study_list),10)); counts=np.zeros(len(ds.study_list),int)
    for batch in DataLoader(ds,batch_size=32,shuffle=False,num_workers=2,pin_memory=True):
        guard()
        with torch.autocast('cuda',dtype=torch.float16): p=port(batch['image'].cuda()).float().sigmoid().cpu().numpy()
        ii=batch['study_idx'].numpy(); np.add.at(sums,ii,p); np.add.at(counts,ii,1)
    assert counts.sum()==len(ds) and (counts>0).all(); p=(sums/counts[:,None]).astype(np.float32); y=study_labels_from(ds); np.savez_compressed(dest/'valid_fp16.npz',study_ids=np.asarray(ds.study_list),y=y,probs=p); trainpred=np.load(O/'dino/full/fold0/predictions.npz'); assert np.array_equal(trainpred['study_ids'],ds.study_list)
    times=[]
    for i in range(60):
        torch.cuda.synchronize(); t=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.float16): port(x[:1]).float().sigmoid()
        torch.cuda.synchronize()
        if i>=10: times.append((time.perf_counter()-t)*1000)
    out=dict(job=os.environ['SLURM_JOB_ID'],device=torch.cuda.get_device_name(),strict_load=True,reference_logit_max_fp32=fp32,reference_logit_max_fp16=fp16,compact_probability_delta=compact_delta,checkpoint_bytes=path.stat().st_size,sha256=sha(path),production_precision='FP16 autocast with FP32 sigmoid; Linear/Conv FP16, other parameters FP32',valid_macro=float(roc_auc_score(y,p)),valid_per_class=roc_auc_score(y,p,average=None).tolist(),bf16_training_prediction_max_delta=float(abs(p-trainpred['probs']).max()),batch1_A100_median_ms=float(np.median(times)),batch1_A100_p95_ms=float(np.quantile(times,.95)),T4_measured=False)
    (dest/'verification.json').write_text(json.dumps(out,indent=2)); print('PORTABLE_PASS',json.dumps(out),flush=True)
if __name__=='__main__': main()
