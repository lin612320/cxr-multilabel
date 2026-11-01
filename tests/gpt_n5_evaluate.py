"""All complete fixed-table seven-member OOF comparisons, never single-model selection."""
import json
from pathlib import Path
import numpy as np
from gpt_h_evaluate import score,bootstrap,sha
from gpt_n_cached_audit import fuse,save
R=Path(__file__).resolve().parents[1];O=R/'results/gpt_20261031_n/anchor';H=R/'results/gpt_20261030_h'

def main():
    meta=np.load(H/'evaluation/full_fusion_oof.npz');ids=meta['study_ids'];y=meta['y'];groups=meta['groups'];fold=meta['fold']
    ix={s:i for i,s in enumerate(ids)};table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members'];names=sorted({n for v in table.values() for n in v})
    sources=[]
    def read(root,name):
        short=name.split('_')[0];p=np.full(y.shape,np.nan,np.float32);seen=np.zeros(len(ids),int)
        for f in range(3):
            d=root/f'fold{f}'/short;rec=json.load(open(d/'complete.json'));assert sha(d/'heldout.npz')==rec['prediction_sha256']
            a=np.load(d/'heldout.npz');ind=np.asarray([ix[s] for s in a['study_ids']]);assert (fold[ind]==f).all();np.testing.assert_array_equal(y[ind],a['y'])
            p[ind]=a['probs'];seen[ind]+=1;sources.append(rec)
        assert (seen==1).all() and np.isfinite(p).all();return p
    members={n:read(H/'baseline',n) for n in names};base=fuse(members,table);np.testing.assert_array_equal(base,meta['baseline'])
    completed={s:next(n for n in names if n.startswith(s+'_')) for s in ['k04'] if (O/f'{s}_complete.json').exists()}
    replacements={s:read(O/'models',n) for s,n in completed.items()};candidates={}
    for combo in [('k04',)]:
        if all(s in completed for s in combo):
            ms=dict(members)
            for s in combo:ms[completed[s]]=replacements[s]
            candidates['_'.join(combo)]=fuse(ms,table)
    b=score(y,base,fold,groups);reports={};ready=[]
    for tag,p in candidates.items():
        r=score(y,p,fold,groups);r.update(delta=r['mean_fold_macro']-b['mean_fold_macro'],fold_deltas=[x['macro']-z['macro'] for x,z in zip(r['folds'],b['folds'])],equal_patient_delta=r['equal_patient_pooled_macro']-b['equal_patient_pooled_macro'],bootstrap=bootstrap(y,base,p,fold,groups,500))
        r['per_class_delta']=(np.array(r['mean_fold_per_class'])-np.array(b['mean_fold_per_class'])).tolist()
        if r['delta']>=.001 and min(r['fold_deltas'])>0 and r['bootstrap']['mean_fold_macro_ci95'][0]>0 and r['equal_patient_delta']>=0:ready.append(tag)
        reports[tag]=r;print('N5_FULL_FUSION',tag,json.dumps({k:r[k] for k in ['delta','fold_deltas','equal_patient_delta','bootstrap']}),flush=True)
    e=O/'evaluation';e.mkdir(exist_ok=True);version='_'.join(completed)
    summary=dict(reports=reports,baseline=b,full_baseline_exact=True,sources=sources,completed_members=list(completed),review_ready=ready,table=table,policy='Exploratory OOF, original fixed table, requires full30344 production and same-job official-valid before recommendation.')
    save(e/f'summary_{version}.json',summary);save(e/'summary.json',summary)
    np.savez_compressed(e/'full_fusion_oof.npz',study_ids=ids,y=y,groups=groups,fold=fold,baseline=base,**candidates)
    if ready:save(O/'FULL_TRAINING_REVIEW_READY.json',dict(candidates=ready,summary_sha256=sha(e/'summary.json'),approval=False))

if __name__=='__main__':main()
