"""One preregistered replacement in the original fixed seven-member fusion."""
import json
from pathlib import Path
import numpy as np
from gpt_h_evaluate import score, bootstrap, sha
from gpt_n_cached_audit import fuse, save
from gpt_o5_policy import oof_gate

R=Path(__file__).resolve().parents[1]
OUT=R/'results/gpt_20261101_o/depth_off';H=R/'results/gpt_20261030_h'


def main():
    meta=np.load(H/'evaluation/full_fusion_oof.npz')
    ids=meta['study_ids'];y=meta['y'];groups=meta['groups'];fold=meta['fold']
    ix={s:i for i,s in enumerate(ids)}
    table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
    names=sorted({n for v in table.values() for n in v});assert len(names)==7
    sources=[]
    def read(root,name):
        short=name.split('_')[0];p=np.full(y.shape,np.nan,np.float32);seen=np.zeros(len(ids),int)
        for f in range(3):
            d=root/f'fold{f}'/short;rec=json.load(open(d/'complete.json'))
            assert sha(d/'heldout.npz')==rec['prediction_sha256']
            a=np.load(d/'heldout.npz');ind=np.asarray([ix[s] for s in a['study_ids']])
            assert (fold[ind]==f).all();np.testing.assert_array_equal(y[ind],a['y'])
            p[ind]=a['probs'];seen[ind]+=1;sources.append(rec)
        assert (seen==1).all() and np.isfinite(p).all()
        return p
    members={n:read(H/'baseline',n) for n in names}
    base=fuse(members,table);np.testing.assert_array_equal(base,meta['baseline'])
    name=next(n for n in names if n.startswith('k04_'))
    candidate=fuse(dict(members,**{name:read(OUT,name)}),table)
    a=score(y,base,fold,groups);b=score(y,candidate,fold,groups)
    report=dict(baseline=a,candidate=b,delta=b['mean_fold_macro']-a['mean_fold_macro'],
        fold_deltas=[v['macro']-z['macro'] for v,z in zip(b['folds'],a['folds'])],
        equal_patient_delta=b['equal_patient_pooled_macro']-a['equal_patient_pooled_macro'],
        per_class_delta=(np.asarray(b['mean_fold_per_class'])-np.asarray(a['mean_fold_per_class'])).tolist(),
        bootstrap=bootstrap(y,base,candidate,fold,groups,500))
    e=OUT/'evaluation';e.mkdir()
    save(e/'summary.json',dict(report=report,sources=sources,full_baseline_exact=True,table=table,
        review_ready=oof_gate(report),recommend_submission=False,
        caveat='Repeated exploratory OOF. Original full production and current O1 full BCE must also be beaten before deployment review.'))
    np.savez_compressed(e/'full_fusion_oof.npz',study_ids=ids,y=y,groups=groups,fold=fold,baseline=base,candidate=candidate)
    if oof_gate(report):save(OUT/'FULL_TRAINING_REVIEW_READY.json',dict(summary_sha256=sha(e/'summary.json'),approval=False))
    print('O5_FULL_FUSION_RESULT',json.dumps({k:report[k] for k in ['delta','fold_deltas','equal_patient_delta','bootstrap']}),flush=True)


if __name__=='__main__':main()

