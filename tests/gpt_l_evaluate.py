"""Fixed replacements in the complete seven-member patient-isolated fusion."""
import json
from pathlib import Path
import numpy as np
from gpt_h_evaluate import score,bootstrap,sha
R=Path(__file__).resolve().parents[1];O=R/'results/gpt_20261031_l';H=R/'results/gpt_20261030_h'

def main():
    meta=np.load(H/'evaluation/full_fusion_oof.npz');ids=meta['study_ids'];y=meta['y'];groups=meta['groups'];fold=meta['fold']
    ix={s:i for i,s in enumerate(ids)};prot=json.load(open(R/'tests/gpt_h_configs/protocol.json'));table=prot['table']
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
    base=fuse(members);np.testing.assert_array_equal(base,meta['baseline'])
    candidates={'baseline':base};cumulative=dict(members);ready=[]
    for short in ['w02','k04']:
        if not (O/f'{short}_complete.json').exists():continue
        name=next(n for n in names if n.startswith(short+'_'));p=read(O/'mixstyle',name)
        changed=dict(members);changed[name]=p;candidates['mixstyle_replace_'+short]=fuse(changed)
        cumulative[name]=p;ready.append(short)
        if len(ready)>1:candidates['mixstyle_cumulative_'+'_'.join(ready)]=fuse(cumulative)
    b=score(y,base,fold,groups);reports={};promising=[]
    for name,p in candidates.items():
        v=score(y,p,fold,groups);v['mean_fold_delta']=v['mean_fold_macro']-b['mean_fold_macro']
        v['fold_deltas']=[a['macro']-bb['macro'] for a,bb in zip(v['folds'],b['folds'])]
        v['equal_patient_pooled_delta']=v['equal_patient_pooled_macro']-b['equal_patient_pooled_macro']
        v['mean_fold_per_class_delta']=(np.array(v['mean_fold_per_class'])-np.array(b['mean_fold_per_class'])).tolist()
        if name!='baseline':
            v['bootstrap']=bootstrap(y,base,p,fold,groups,500)
            if v['mean_fold_delta']>=.001 and min(v['fold_deltas'])>0 and v['bootstrap']['mean_fold_macro_ci95'][0]>0 and v['equal_patient_pooled_delta']>=0:promising.append(name)
        v['strong_local_signal']=v['mean_fold_delta']>=.003
        v['submission_status']='HOLD pending full-training and deploy/official-valid checks';reports[name]=v
        print('L_FULL_FUSION',name,json.dumps(v),flush=True)
    e=O/'evaluation';e.mkdir(exist_ok=True);(e/'summary.json').write_text(json.dumps(dict(candidates=reports,sources=sources,baseline_exact_match=True,promising_for_full_training=promising),indent=2))
    np.savez_compressed(e/'full_fusion_oof.npz',study_ids=ids,y=y,groups=groups,fold=fold,**candidates)
    if promising:(O/'FULL_TRAINING_REVIEW_READY.json').write_text(json.dumps(dict(candidates=promising,warning='Not submission approval; requires full30344 production training and complete validation'),indent=2))
if __name__=='__main__':main()
