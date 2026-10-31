"""Fixed 320-trained checkpoints at native 320/384; full patient-isolated fusion."""
import gc, hashlib, json, os, sys, time, traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch.utils.data import DataLoader
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R))
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model,_load_ckpt,study_labels_from
from gpt_h_evaluate import score,bootstrap,sha
O=R/'results/gpt_20261031_m';H=R/'results/gpt_20261030_h'
DEADLINE=datetime.fromisoformat('2026-10-31T19:25:00+08:00').timestamp()

def guard():
    assert time.time()<DEADLINE,'Round M compute guard reached'

def fuse(ms,table):
    assert set(table)=={f'c{c+1}' for c in range(10)}
    return np.stack([np.mean([ms[n][:,c] for n in table[f'c{c+1}']],axis=0,dtype=np.float64) for c in range(10)],axis=1).astype(np.float32)

def aggregate(p,ix,n):
    assert np.isfinite(p).all() and p.shape[1]==10 and p.min()>=0 and p.max()<=1
    sums=np.zeros((n,10),np.float64);np.add.at(sums,ix,p.astype(np.float64))
    count=np.bincount(ix,minlength=n);assert (count>0).all()
    return (sums/count[:,None]).astype(np.float32)

def predict(model,ds,bs):
    loader=DataLoader(ds,batch_size=bs,shuffle=False,num_workers=3,pin_memory=True)
    chunks=[];indices=[]
    with torch.no_grad():
        for b in loader:
            guard();x=b['image'].cuda(non_blocking=True).repeat(1,3,1,1)
            with torch.amp.autocast('cuda',dtype=torch.float16):logits=model(x)
            chunks.append(torch.sigmoid(logits).float().cpu().numpy());indices.append(b['study_idx'].numpy())
    return aggregate(np.concatenate(chunks),np.concatenate(indices),len(ds.study_list))

def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(4);guard()
    out=O/'resolution';out.mkdir()  # Partial attempts are never overwritten.
    start=time.time();sources=[]
    prot=json.load(open(R/'tests/gpt_h_configs/protocol.json'));table=prot['table']
    assert table==json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
    assert sha(R/'src/train.py')=='62df035432d29ceaf32088f69525eb66abfe382d9c4651f15c105469f41aca29'
    cache={s:CXRCache(Path.home()/f'projects/cxr-cache/v1_{s}') for s in (320,384)}
    for s in (320,384):
        assert cache[s].size==s and len(cache[s])==33984
        assert cache[s].meta['n_errors']==0
    for key in ('crop_cap_frac','dark_threshold','resize','entries_by_split'):
        assert cache[320].meta[key]==cache[384].meta[key]
    def entry_signature(c):return [(e['split'],e['study'],e.get('dicom'),e['i']) for e in c.entries]
    assert entry_signature(cache[320])==entry_signature(cache[384])
    labels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/train.csv')
    meta=np.load(H/'evaluation/full_fusion_oof.npz');ids=meta['study_ids'];y=meta['y'];fold=meta['fold'];groups=meta['groups']
    assert len(ids)==18513
    ix={s:i for i,s in enumerate(ids)}
    names=sorted({n for v in table.values() for n in v});assert len(names)==7
    historical={n:np.full(y.shape,np.nan,np.float32) for n in names}
    new={s:{n:np.full(y.shape,np.nan,np.float32) for n in names} for s in (320,384)}
    for f in range(3):
        for name in names:
            guard();short=name.split('_')[0];d=H/f'baseline/fold{f}'/short
            rec=json.load(open(d/'complete.json'));cfg=json.load(open(R/rec['path']))
            assert sha(R/rec['path'])==rec['config_sha256']
            assert sha(R/rec['checkpoint'])==rec['checkpoint_sha256']
            assert sha(d/'heldout.npz')==rec['prediction_sha256']
            hproto=json.load(open(d/'h_protocol.json'));assert hproto['patient_overlap']==0
            orig=np.load(d/'heldout.npz');ind=np.array([ix[s] for s in orig['study_ids']])
            assert (fold[ind]==f).all() and np.array_equal(y[ind],orig['y'])
            historical[name][ind]=orig['probs']
            st=torch.load(R/rec['checkpoint'],map_location='cpu',weights_only=False)
            assert st['epoch']==rec['production_epoch'] and int(st['size'])==320
            model=build_model(cfg['model'],10,False,size=320);_load_ckpt(model,st['model']);model.cuda().eval()
            del st
            row=dict(member=name,fold=f,checkpoint_sha256=rec['checkpoint_sha256'],source_record=rec,patient_overlap=0)
            t=time.time()
            for size in (320,384):
                ds=CXRDataset(cache[size],'train',labels,orig['study_ids'],False,cfg['norm_mean'],cfg['norm_std'])
                assert np.array_equal(np.array(ds.study_list),orig['study_ids'])
                assert np.array_equal(study_labels_from(ds),orig['y'])
                p=predict(model,ds,int(cfg['batch_size']));new[size][name][ind]=p
                target=out/f'fold{f}'/short;target.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(target/f'heldout_{size}.npz',study_ids=orig['study_ids'],y=orig['y'],probs=p)
                row[f'prediction_{size}_sha256']=sha(target/f'heldout_{size}.npz')
                if size==320:
                    row['max_abs_320_vs_h']=float(np.abs(p-orig['probs']).max())
                    assert row['max_abs_320_vs_h']<=1e-5,row
            row['seconds']=time.time()-t
            (target/'complete.json').write_text(json.dumps(row,indent=2));sources.append(row)
            print('MEMBER_INFERENCE_COMPLETE',f,short,row['seconds'],row['max_abs_320_vs_h'],flush=True)
            del model;gc.collect();torch.cuda.empty_cache()
    assert all(np.isfinite(p).all() for ms in [historical,*new.values()] for p in ms.values())
    base=fuse(historical,table);np.testing.assert_array_equal(base,meta['baseline'])
    cand={'baseline_recomputed320':fuse(new[320],table),'resolution384':fuse(new[384],table)}
    cand['equal320_384']=fuse({n:(new[320][n]+new[384][n])*0.5 for n in names},table)
    b=score(y,base,fold,groups);reports={};ready=[]
    assert abs(score(y,cand['baseline_recomputed320'],fold,groups)['mean_fold_macro']-b['mean_fold_macro'])<=1e-6
    for name,p in cand.items():
        v=score(y,p,fold,groups);v['mean_fold_delta']=v['mean_fold_macro']-b['mean_fold_macro']
        v['fold_deltas']=[x['macro']-z['macro'] for x,z in zip(v['folds'],b['folds'])]
        v['equal_patient_pooled_delta']=v['equal_patient_pooled_macro']-b['equal_patient_pooled_macro']
        v['bootstrap']=bootstrap(y,base,p,fold,groups,500)
        v['mean_fold_per_class_delta']=(np.array(v['mean_fold_per_class'])-np.array(b['mean_fold_per_class'])).tolist()
        if name!='baseline_recomputed320' and v['mean_fold_delta']>=.001 and min(v['fold_deltas'])>0 and v['bootstrap']['mean_fold_macro_ci95'][0]>0 and v['equal_patient_pooled_delta']>=0:ready.append(name)
        reports[name]=v;print('FULL_FUSION_RESULT',name,json.dumps(v),flush=True)
    result=dict(baseline=b,candidates=reports,review_ready=ready,sources=sources,baseline_exact_match=True,
        job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),elapsed_seconds=time.time()-start,
        code_sha256=sha(Path(__file__)),caveat='Exploratory reused OOF. No online inference. No test CSV generated.')
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(out/'full_fusion_oof.npz',study_ids=ids,y=y,fold=fold,groups=groups,baseline=base,**cand)
    (out/'FINISHED.json').write_text(json.dumps(dict(at=time.time(),summary_sha256=sha(out/'summary.json'))))
    if ready:(O/'PRODUCTION_INFERENCE_REVIEW_READY.json').write_text(json.dumps(dict(candidates=ready,summary_sha256=sha(out/'summary.json'))))

if __name__=='__main__':
    try:main()
    except BaseException:
        (O/f'FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc());raise
