"""Audit four already-existing forced swaps; never changes or ranks by single model."""
import csv,gc,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.train import build_model,_load_ckpt
from src.dataset import load_label_map
from gpt_h_evaluate import sha
O=R/'results/gpt_20261031_m/legacy_audit'
SPECS=[('1_k01toc02','k01','c02'),('2_g04toi04','g04','i04'),('3_g04toc02','g04','c02'),('4_k04tov02','k04','v02')]

def main():
    assert os.environ.get('SLURM_JOB_ID');torch.set_num_threads(4);O.mkdir()
    zpath=R/'results/batch_20261125_a/_probs_all/valid_all20.npz';z=np.load(zpath,allow_pickle=False)
    ids=z['study_ids'].astype(str);assert len(ids)==859
    table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
    names={n.split('_')[0]:n for n in sorted(k[:-7] for k in z.files if k.endswith('__probs'))}
    need={n for v in table.values() for n in v}|{names[s] for s in ('c02','i04','v02')}
    label_map=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv')
    y=np.stack([label_map[s] for s in ids])
    probs={n:z[n+'__probs'].astype(np.float64) for n in need}
    def fusion(t):return np.stack([np.mean([probs[n][:,c] for n in t[f'c{c+1}']],axis=0) for c in range(10)],axis=1)
    baseline=fusion(table);ba=roc_auc_score(y,baseline,average=None);assert abs(ba.mean()-.821252588854024)<1e-12
    model_dir=O/'compact_pool';model_dir.mkdir();records={}
    for n in sorted(need):
        source=R/'submit/model'/f'{n}.pth'
        if not source.exists():
            found=list((R/'results').glob(f'*/{n}/best.pth'));assert len(found)==1,(n,found);source=found[0]
        ck=torch.load(source,map_location='cpu',weights_only=False)
        arch=ck.get('model_name') or ck['config']['model'];model=build_model(arch,10,False,size=int(ck.get('size',320)))
        _load_ckpt(model,ck['model']);convlinear=set()
        for name,m in model.named_modules():
            if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear)):
                for k,_ in m.named_parameters(recurse=False):convlinear.add(f'{name}.{k}' if name else k)
        state={k:v.half() if k in convlinear and v.is_floating_point() else v for k,v in model.state_dict().items()}
        compact=dict(model=state,model_name=arch,size=320,epoch=ck.get('epoch'),source_sha256=sha(source))
        dest=model_dir/f'{n}.pth';torch.save(compact,dest)
        records[n]=dict(source=str(source.relative_to(R)),source_sha256=compact['source_sha256'],exported_sha256=sha(dest),bytes=dest.stat().st_size,
            stored_precision='conv/linear FP16; other parameters and buffers unchanged',original_meta=json.loads(str(z[n+'__meta'])))
        del ck,model,state,compact;gc.collect()
    candidates={}
    for tag,old,new in [('baseline',None,None),*SPECS]:
        t={k:[names[new] if old and n==names[old] else n for n in v] for k,v in table.items()}
        p=fusion(t);pa=roc_auc_score(y,p,average=None);union=sorted({n for v in t.values() for n in v});total=sum(records[n]['bytes'] for n in union)
        candidates[tag]=dict(table=t,macro=float(pa.mean()),delta=float(pa.mean()-ba.mean()),per_class=pa.tolist(),per_class_delta=(pa-ba).tolist(),
            complete_fusion=True,patient_oof_available=False,bytes=total,decimal_500MB_pass=total<=500000000,binary_500MiB_pass=total<=500*1024*1024,
            raw_inference_verified=False,online_unsubmitted='only according to handover; no live captain account check',t4_latency_verified=False)
    (O/'summary.json').write_text(json.dumps(dict(candidates=candidates,models=records,npz_sha256=sha(zpath),job=os.environ['SLURM_JOB_ID'],
        note='Historical reused official valid; not new independent evidence or online score prediction. Exports require raw numerical reproduction.'),indent=2))
    print('LEGACY_AUDIT',json.dumps({k:{a:v[a] for a in ('macro','delta','bytes','decimal_500MB_pass')} for k,v in candidates.items()}),flush=True)

if __name__=='__main__':main()
