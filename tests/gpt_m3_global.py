"""Two preregistered global fusion controls; no fitted parameters or subset search."""
import json,os
from pathlib import Path
import numpy as np
from gpt_h_evaluate import sha,score,bootstrap
from gpt_m_resolution import fuse,guard
R=Path(__file__).resolve().parents[1];O=R/'results/gpt_20261031_m'
def main():
    assert os.environ.get('SLURM_JOB_ID');guard()
    out=O/'global';out.mkdir()
    source=O/'resolution';meta=np.load(source/'full_fusion_oof.npz');ids=meta['study_ids'];y=meta['y'];fold=meta['fold'];groups=meta['groups'];base=meta['baseline'];ix={s:i for i,s in enumerate(ids)}
    table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members'];names=sorted({n for v in table.values() for n in v});ms={};sources=[]
    for n in names:
        p=np.full(y.shape,np.nan,np.float32);seen=np.zeros(len(ids),int)
        for f in range(3):
            d=source/f'fold{f}'/n.split('_')[0];r=json.load(open(d/'complete.json'));path=d/'heldout_320.npz'
            assert r['patient_overlap']==0 and r['max_abs_320_vs_h']==0 and sha(path)==r['prediction_320_sha256']
            z=np.load(path);ind=np.array([ix[s] for s in z['study_ids']]);assert (fold[ind]==f).all() and np.array_equal(y[ind],z['y'])
            p[ind]=z['probs'];seen[ind]+=1;sources.append(dict(member=n,fold=f,sha256=sha(path)))
        assert (seen==1).all() and np.isfinite(p).all();ms[n]=p
    np.testing.assert_array_equal(fuse(ms,table),base)
    triplet=[next(n for n in names if n.startswith(s+'_')) for s in ('g04','i05','w02')]
    tables={'seven_global':{c:names for c in table},'three_families':{c:triplet for c in table}}
    b=score(y,base,fold,groups);reports={};preds={}
    for tag,t in tables.items():
        p=fuse(ms,t);preds[tag]=p;v=score(y,p,fold,groups)
        v['delta']=v['mean_fold_macro']-b['mean_fold_macro'];v['fold_deltas']=[a['macro']-z['macro'] for a,z in zip(v['folds'],b['folds'])]
        v['equal_patient_delta']=v['equal_patient_pooled_macro']-b['equal_patient_pooled_macro'];v['bootstrap']=bootstrap(y,base,p,fold,groups,500);v['table']=t
        v['strong_gate']=v['delta']>=.001 and min(v['fold_deltas'])>0 and v['equal_patient_delta']>=0 and v['bootstrap']['mean_fold_macro_ci95'][0]>0
        reports[tag]=v;print('M3_COMPLETE_FUSION',tag,v['mean_fold_macro'],v['delta'],v['fold_deltas'],v['equal_patient_delta'],v['bootstrap']['mean_fold_macro_ci95'],flush=True)
    (out/'summary.json').write_text(json.dumps(dict(baseline=b,candidates=reports,sources=sources,job=os.environ['SLURM_JOB_ID'],code_sha256=sha(Path(__file__)),protocol_sha256=sha(O/'ROUND_M3_PROTOCOL_CN.txt')),indent=2))
    np.savez_compressed(out/'full_fusion_oof.npz',study_ids=ids,y=y,fold=fold,groups=groups,baseline=base,**preds)
    (out/'FINISHED.json').write_text(json.dumps(dict(summary_sha256=sha(out/'summary.json'))))
if __name__=='__main__':main()
