"""Complete fixed seven-member fusion; distinguish compute benefit from KL benefit."""
import json
from pathlib import Path
import numpy as np
from gpt_h_evaluate import score,bootstrap,sha
R=Path(__file__).resolve().parents[1];O=R/'results/gpt_20261031_l/l2';H=R/'results/gpt_20261030_h'

def main():
    meta=np.load(H/'evaluation/full_fusion_oof.npz');ids=meta['study_ids'];y=meta['y'];groups=meta['groups'];fold=meta['fold']
    ix={s:i for i,s in enumerate(ids)};table=json.load(open(R/'tests/gpt_h_configs/protocol.json'))['table']
    names=sorted({n for v in table.values() for n in v});sources=[]
    def read(root,name):
        short=name.split('_')[0];p=np.full(y.shape,np.nan,np.float32);seen=np.zeros(len(ids),int)
        for f in range(3):
            d=root/f'fold{f}'/short;rec=json.load(open(d/'complete.json'));assert sha(d/'heldout.npz')==rec['prediction_sha256']
            a=np.load(d/'heldout.npz');ind=np.array([ix[s] for s in a['study_ids']]);assert (fold[ind]==f).all() and np.array_equal(y[ind],a['y'])
            p[ind]=a['probs'];seen[ind]+=1;sources.append(rec)
        assert (seen==1).all() and np.isfinite(p).all();return p
    members={n:read(H/'baseline',n) for n in names}
    def fuse(ms):return np.stack([np.mean([ms[n][:,c] for n in table[f'c{c+1}']],axis=0,dtype=np.float64) for c in range(10)],axis=1).astype(np.float32)
    base=fuse(members);np.testing.assert_array_equal(base,meta['baseline']);candidates={'baseline':base}
    name=next(n for n in names if n.startswith('k04_'))
    for arm in ('paired_bce','rdrop'):
        if (O/f'{arm}_complete.json').exists():
            ms=dict(members);ms[name]=read(O/arm,name);candidates[arm]=fuse(ms)
    b=score(y,base,fold,groups);reports={};ready=[]
    for arm,p in candidates.items():
        v=score(y,p,fold,groups);v['mean_fold_delta']=v['mean_fold_macro']-b['mean_fold_macro']
        v['fold_deltas']=[x['macro']-z['macro'] for x,z in zip(v['folds'],b['folds'])]
        v['equal_patient_pooled_delta']=v['equal_patient_pooled_macro']-b['equal_patient_pooled_macro']
        v['mean_fold_per_class_delta']=(np.array(v['mean_fold_per_class'])-np.array(b['mean_fold_per_class'])).tolist()
        if arm!='baseline':
            v['bootstrap']=bootstrap(y,base,p,fold,groups,500)
            if v['mean_fold_delta']>=.001 and min(v['fold_deltas'])>0 and v['bootstrap']['mean_fold_macro_ci95'][0]>0 and v['equal_patient_pooled_delta']>=0:ready.append(arm)
        v['submission_status']='HOLD until full30344 training and official-valid/deploy review';reports[arm]=v
        print('L2_FULL_FUSION',arm,json.dumps(v),flush=True)
    comparison=None
    if 'rdrop' in candidates:
        comparison=dict(mean_fold_delta=reports['rdrop']['mean_fold_macro']-reports['paired_bce']['mean_fold_macro'],
            fold_deltas=[a['macro']-b['macro'] for a,b in zip(reports['rdrop']['folds'],reports['paired_bce']['folds'])],
            bootstrap=bootstrap(y,candidates['paired_bce'],candidates['rdrop'],fold,groups,500))
    e=O/'evaluation';e.mkdir(exist_ok=True)
    (e/'summary.json').write_text(json.dumps(dict(candidates=reports,sources=sources,baseline_exact_match=True,
        rdrop_vs_matched_control=comparison,promising_for_full_training=ready),indent=2))
    np.savez_compressed(e/'full_fusion_oof.npz',study_ids=ids,y=y,groups=groups,fold=fold,**candidates)
    if ready:(O/'FULL_TRAINING_REVIEW_READY.json').write_text(json.dumps(dict(candidates=ready,warning='Not submission approval'),indent=2))

if __name__=='__main__':main()
