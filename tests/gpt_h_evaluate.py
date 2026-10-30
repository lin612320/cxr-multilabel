"""Compare fixed full seven-member OOF fusion, with patient-cluster uncertainty.

All candidates retain the production class membership. No outer-fold weight search.
Historical DINO16 is a separately labelled, unquantized exploratory comparison only.
"""
import argparse, json, hashlib, csv
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score

R=Path(__file__).resolve().parents[1]
O=R/'results/gpt_20261030_h'

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

class WeightedAUC:
    def __init__(self,y,p):
        self.columns=[]
        for c in range(y.shape[1]):
            order=np.argsort(p[:,c],kind='stable')
            score=p[order,c]
            starts=np.r_[0,np.flatnonzero(score[1:]!=score[:-1])+1]
            self.columns.append((order,y[order,c].astype(float),starts))
    def __call__(self,w):
        out=[]
        for order,y,starts in self.columns:
            sw=w[order]; pos=np.add.reduceat(sw*y,starts);neg=np.add.reduceat(sw*(1-y),starts)
            total=pos.sum()*neg.sum()
            out.append(float(np.dot(pos,np.cumsum(neg)-.5*neg)/total) if total else float('nan'))
        return np.asarray(out)

def score(y,p,fold,groups):
    per=roc_auc_score(y,p,average=None)
    rows=[]
    for f in range(3):
        ix=fold==f;v=roc_auc_score(y[ix],p[ix],average=None)
        rows.append(dict(fold=f,macro=float(v.mean()),per_class=v.tolist(),studies=int(ix.sum()),patients=len(set(groups[ix]))))
    counts=Counter(groups)
    w=np.asarray([1/counts[g] for g in groups])
    eq=roc_auc_score(y,p,average=None,sample_weight=w)
    return dict(pooled_macro=float(per.mean()),pooled_per_class=per.tolist(),folds=rows,
                mean_fold_macro=float(np.mean([r['macro'] for r in rows])),
                mean_fold_per_class=np.mean([r['per_class'] for r in rows],axis=0).tolist(),
                equal_patient_pooled_macro=float(eq.mean()),equal_patient_per_class=eq.tolist())

def bootstrap(y,base,p,fold,groups,n=500):
    prepared=[]
    for f in range(3):
        ix=fold==f;u,inv=np.unique(groups[ix],return_inverse=True)
        prepared.append((WeightedAUC(y[ix],base[ix]),WeightedAUC(y[ix],p[ix]),inv,len(u)))
    rng=np.random.default_rng(20261030);draws=[]
    for _ in range(n):
        per=[]
        for a,b,inv,ng in prepared:
            w=np.bincount(rng.integers(0,ng,ng),minlength=ng)[inv].astype(float)
            per.append(b(w)-a(w))
        draws.append(np.mean(per,axis=0))
    draws=np.asarray(draws); assert np.isfinite(draws).all()
    return dict(replicates=n,unit='patient within each fixed fold; paired',
                mean_fold_macro_ci95=np.quantile(draws.mean(axis=1),[.025,.975]).tolist(),
                per_class_ci95=np.quantile(draws,[.025,.975],axis=0).T.tolist(),
                caveat='Exploratory: folds reused in earlier rounds, no correction for repeated research or recipe comparisons')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bootstrap',type=int,default=500);a=ap.parse_args()
    for f in range(3):assert (O/f'baseline_fold{f}_complete.json').exists(),'Incomplete full baseline'
    prot=json.load(open(R/'tests/gpt_h_configs/protocol.json'))
    meta=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz')
    ids=meta['study_ids'];y=meta['y'];fold=meta['fold'];groups=meta['groups']
    index={s:i for i,s in enumerate(ids)};assert len(index)==len(ids)==18513
    table=prot['table'];names=sorted({m for v in table.values() for m in v})
    source_records=[]
    def read_member(arm,name):
        short=name.split('_')[0];p=np.full(y.shape,np.nan,np.float32);seen=np.zeros(len(ids),int)
        for f in range(3):
            d=O/arm/f'fold{f}'/short;rec=json.load(open(d/'complete.json'))
            assert rec['prediction_sha256']==sha(d/'heldout.npz')
            dat=np.load(d/'heldout.npz');ix=np.asarray([index[s] for s in dat['study_ids']])
            assert (fold[ix]==f).all() and np.array_equal(y[ix],dat['y'])
            p[ix]=dat['probs'];seen[ix]+=1
            source_records.append(dict(arm=arm,member=name,fold=f,checkpoint_sha256=rec['checkpoint_sha256'],prediction_sha256=rec['prediction_sha256']))
        assert (seen==1).all() and np.isfinite(p).all()
        return p
    base_members={m:read_member('baseline',m) for m in names}
    def fuse(members):
        return np.stack([np.mean([members[m][:,c] for m in table[f'c{c+1}']],axis=0,dtype=np.float64) for c in range(10)],axis=1).astype(np.float32)
    base=fuse(base_members); candidates={'baseline':base};ready=[];cumulative=dict(base_members)
    member_scores={m:score(y,p,fold,groups) for m,p in base_members.items()}
    for short in prot['weighted_priority']:
        if not (O/f'patient05_{short}_complete.json').exists():continue
        name=next(m for m in names if m.startswith(short+'_'));weighted=read_member('patient05',name)
        changed=dict(base_members);changed[name]=weighted
        candidates[f'patient05_replace_{short}']=fuse(changed)
        cumulative[name]=weighted;ready.append(short)
        if len(ready)>1:candidates['patient05_cumulative_'+'_'.join(ready)]=fuse(cumulative)
        member_scores['patient05_'+name]=score(y,weighted,fold,groups)
    # Resolve a previously missing comparison, not a new search or recommendation.
    dino_paths=[R/f'results/gpt_20261030_e/production/initial/oof/fold{f}/predictions.npz' for f in range(3)]
    if all(p.exists() for p in dino_paths):
        dino=np.full(y.shape,np.nan,np.float32);seen=np.zeros(len(ids),int)
        for f,path in enumerate(dino_paths):
            d=np.load(path);ix=np.asarray([index[s] for s in d['study_ids']])
            assert (fold[ix]==f).all() and np.array_equal(d['y'],y[ix])
            dino[ix]=d['probs'];seen[ix]+=1
        assert (seen==1).all()
        cm=dict(base_members);w02=next(m for m in names if m.startswith('w02_'));cm[w02]=dino
        pred=fuse(cm);pred[:,7]=.8*base[:,7]+.2*dino[:,7]
        candidates['historical16_unquantized_exploratory']=pred
    baseline_score=score(y,base,fold,groups);reports={}
    for name,pred in candidates.items():
        s=score(y,pred,fold,groups)
        s['mean_fold_delta']=s['mean_fold_macro']-baseline_score['mean_fold_macro']
        s['fold_deltas']=[r['macro']-b['macro'] for r,b in zip(s['folds'],baseline_score['folds'])]
        s['mean_fold_per_class_delta']=(np.asarray(s['mean_fold_per_class'])-baseline_score['mean_fold_per_class']).tolist()
        s['equal_patient_pooled_delta']=s['equal_patient_pooled_macro']-baseline_score['equal_patient_pooled_macro']
        if name!='baseline':s['bootstrap']=bootstrap(y,base,pred,fold,groups,a.bootstrap)
        s['submission_status']='HOLD: no online gain established; official-valid and deploy validation required'
        reports[name]=s;print('FULL_FUSION_RESULT',name,json.dumps(s),flush=True)
    out=O/'evaluation';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'full_fusion_oof.npz',study_ids=ids,y=y,groups=groups,fold=fold,**candidates)
    (out/'summary.json').write_text(json.dumps(dict(candidates=reports,member_scores=member_scores,sources=source_records,
        primary_metric='mean of three fold-wise study-level macro AUC; pooled reported separately to expose cross-fold score shifts',
        source_protocol_sha256=sha(R/'tests/gpt_h_configs/protocol.json'),online_best=77.71,new_online_results=None),indent=2))
    with (out/'member_class_auc.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['member','mean_fold_macro']+[f'c{k}' for k in range(1,11)])
        for name,s in member_scores.items():writer.writerow([name,s['mean_fold_macro']]+s['mean_fold_per_class'])
    # Independent implementation verification, including noninteger weighted ties.
    for pred in (base,list(candidates.values())[-1]):
        weights=np.random.default_rng(7).uniform(.1,2,len(y))
        np.testing.assert_allclose(WeightedAUC(y,pred)(weights),roc_auc_score(y,pred,average=None,sample_weight=weights),rtol=0,atol=2e-12)
    print('INDEPENDENT_WEIGHTED_AUC_CHECK_PASS',flush=True)

if __name__=='__main__':main()
