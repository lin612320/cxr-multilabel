"""Full fixed seven-member threefold paired evaluation, never single-model selection."""
import json
from pathlib import Path
import numpy as np
from gpt_h_evaluate import score,bootstrap,sha
from gpt_n_cached_audit import fuse,save

R=Path(__file__).resolve().parents[1]
OUT=R/'results/gpt_20261101_o/pcgrad';H=R/'results/gpt_20261030_h'


def main():
    meta=np.load(H/'evaluation/full_fusion_oof.npz');ids=meta['study_ids'];y=meta['y'];groups=meta['groups'];fold=meta['fold']
    ix={s:i for i,s in enumerate(ids)};table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
    names=sorted({n for v in table.values() for n in v});assert len(names)==7;sources=[]
    def read(root,name):
        short=name.split('_')[0];p=np.full(y.shape,np.nan,np.float32);seen=np.zeros(len(ids),int)
        for f in range(3):
            d=root/f'fold{f}'/short;rec=json.load(open(d/'complete.json'));assert sha(d/'heldout.npz')==rec['prediction_sha256']
            a=np.load(d/'heldout.npz');ind=np.asarray([ix[s] for s in a['study_ids']]);assert (fold[ind]==f).all()
            np.testing.assert_array_equal(y[ind],a['y']);p[ind]=a['probs'];seen[ind]+=1;sources.append(rec)
        assert (seen==1).all() and np.isfinite(p).all();return p
    members={n:read(H/'baseline',n) for n in names};base=fuse(members,table);np.testing.assert_array_equal(base,meta['baseline'])
    name=next(n for n in names if n.startswith('k04_'))
    candidates={arm:fuse(dict(members,**{name:read(OUT/arm,name)}),table) for arm in ['split_bce','pcgrad']}
    def compare(a,b):
        sa=score(y,a,fold,groups);sb=score(y,b,fold,groups)
        return dict(baseline=sa,candidate=sb,delta=sb['mean_fold_macro']-sa['mean_fold_macro'],
            fold_deltas=[x['macro']-z['macro'] for x,z in zip(sb['folds'],sa['folds'])],
            equal_patient_delta=sb['equal_patient_pooled_macro']-sa['equal_patient_pooled_macro'],
            per_class_delta=(np.asarray(sb['mean_fold_per_class'])-np.asarray(sa['mean_fold_per_class'])).tolist(),
            bootstrap=bootstrap(y,a,b,fold,groups,500))
    reports={arm+'_vs_H':compare(base,p) for arm,p in candidates.items()}
    reports['pcgrad_vs_split_bce']=compare(candidates['split_bce'],candidates['pcgrad'])
    r=reports['pcgrad_vs_H'];c=reports['pcgrad_vs_split_bce']
    ready=(r['delta']>=.001 and min(r['fold_deltas'])>0 and r['bootstrap']['mean_fold_macro_ci95'][0]>0
           and r['equal_patient_delta']>=0 and c['delta']>0 and c['equal_patient_delta']>=0
           and c['bootstrap']['mean_fold_macro_ci95'][0]>0)
    e=OUT/'evaluation';e.mkdir()
    save(e/'summary.json',dict(reports=reports,sources=sources,full_baseline_exact=True,table=table,
        review_ready=bool(ready),recommend_submission=False,policy='Exploratory paired OOF; full30344 paired production and official-valid/deployment required.'))
    np.savez_compressed(e/'full_fusion_oof.npz',study_ids=ids,y=y,groups=groups,fold=fold,baseline=base,**candidates)
    if ready:save(OUT/'FULL_TRAINING_REVIEW_READY.json',dict(summary_sha256=sha(e/'summary.json'),candidate='pcgrad',approval=False))
    print('O4_FULL_FUSION_RESULT',json.dumps({k:{t:v[t] for t in ['delta','fold_deltas','equal_patient_delta','bootstrap']} for k,v in reports.items()}),flush=True)

if __name__=='__main__':main()
