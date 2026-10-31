"""One fixed inference-only RMS study-pooling test; no fitted parameters."""
import os,json,time,hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
from gpt_h_evaluate import score,bootstrap,sha

R=Path(__file__).resolve().parents[1]
H=R/'results/gpt_20261030_h'
O=R/'results/gpt_20261031_j/pooling'
DEADLINE=datetime.fromisoformat('2026-10-31T11:35:00+08:00').timestamp()

def main():
    assert os.environ.get('SLURM_JOB_ID') and time.time()<DEADLINE
    assert not (O/'summary.json').exists(),'Do not overwrite a completed experiment'
    O.mkdir(exist_ok=True)
    meta=np.load(H/'evaluation/full_fusion_oof.npz')
    ids,y,groups,fold=(meta[k] for k in ['study_ids','y','groups','fold'])
    assert len(ids)==18513
    ix={s:i for i,s in enumerate(ids)}
    table=json.load(open(R/'tests/gpt_h_configs/protocol.json'))['table']
    names=sorted({n for v in table.values() for n in v})
    means={};rmses={};sources=[]
    for name in names:
        short=name.split('_')[0]
        pm=np.full(y.shape,np.nan,np.float32);pr=pm.copy();seen=np.zeros(len(ids),int)
        for f in range(3):
            q=H/f'baseline/fold{f}/{short}'
            rec=json.load(open(q/'complete.json'))
            assert sha(q/'heldout.npz')==rec['prediction_sha256']
            a=np.load(q/'val_pred.npz');ref=np.load(q/'heldout.npz')
            assert int(a['best_epoch'])==6 or short not in ('w02','i05')
            sid=a['study_ids'];idx=a['img_sidx'];p=a['img_probs'].astype(np.float64)
            assert p.shape[1]==10 and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
            cnt=np.bincount(idx,minlength=len(sid));assert (cnt>0).all()
            sm=np.zeros((len(sid),10),np.float64);sq=sm.copy()
            np.add.at(sm,idx,p);np.add.at(sq,idx,p*p)
            m=(sm/cnt[:,None]).astype(np.float32)
            v=np.sqrt(sq/cnt[:,None]).astype(np.float32)
            np.testing.assert_array_equal(sid,ref['study_ids'])
            np.testing.assert_array_equal(m,ref['probs'])
            np.testing.assert_allclose(v[cnt==1],m[cnt==1],rtol=0,atol=1e-7)
            assert (v+1e-7>=m).all() and (v<=1).all()
            ind=np.array([ix[s] for s in sid]);assert (fold[ind]==f).all()
            np.testing.assert_array_equal(y[ind],a['labels'])
            pm[ind]=m;pr[ind]=v;seen[ind]+=1
            sources.append(dict(member=name,fold=f,raw_prediction_sha256=sha(q/'val_pred.npz'),baseline_receipt=rec))
        assert (seen==1).all() and np.isfinite(pm).all() and np.isfinite(pr).all()
        means[name]=pm;rmses[name]=pr
    def fuse(ms):
        return np.stack([np.mean([ms[n][:,c] for n in table[f'c{c+1}']],axis=0,dtype=np.float64) for c in range(10)],axis=1).astype(np.float32)
    base=fuse(means);p=fuse(rmses)
    np.testing.assert_array_equal(base,meta['baseline'])
    b=score(y,base,fold,groups);v=score(y,p,fold,groups)
    v['mean_fold_delta']=v['mean_fold_macro']-b['mean_fold_macro']
    v['fold_deltas']=[a['macro']-bb['macro'] for a,bb in zip(v['folds'],b['folds'])]
    v['equal_patient_pooled_delta']=v['equal_patient_pooled_macro']-b['equal_patient_pooled_macro']
    v['mean_fold_per_class_delta']=(np.array(v['mean_fold_per_class'])-np.array(b['mean_fold_per_class'])).tolist()
    v['bootstrap']=bootstrap(y,base,p,fold,groups,500)
    ready=v['mean_fold_delta']>=.003 and min(v['fold_deltas'])>0 and v['bootstrap']['mean_fold_macro_ci95'][0]>0 and v['equal_patient_pooled_delta']>=0
    report=dict(at=datetime.now().isoformat(),job=os.environ['SLURM_JOB_ID'],baseline_exact_match=True,method='sqrt(mean(image_probability**2)), then unchanged per-class member mean; all classes; no fitted parameters or classwise selection',baseline=b,candidate=v,review_ready=ready,sources=sources,submission_status='HOLD pending official-valid/full raw inference and deployment checks' if ready else 'HOLD: insufficient complete-fusion evidence')
    (O/'summary.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(O/'full_fusion_oof.npz',study_ids=ids,y=y,groups=groups,fold=fold,baseline=base,rms=p)
    if ready:(O.parent/'POOLING_REVIEW_READY.json').write_text(json.dumps(dict(method='fixed RMS all classes',summary=str(O/'summary.json')),indent=2))
    print('POOLING_RESULT',json.dumps({k:report[k] for k in ['job','baseline_exact_match','candidate','review_ready','submission_status']}),flush=True)

if __name__=='__main__':main()
