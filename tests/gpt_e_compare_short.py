"""Fixed 3-epoch prefix versus 5-epoch DINO, using deployment FP16 OOF."""
import os,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from gpt_d_uncertainty import prep,auc
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'
def score(y,p): return dict(macro=float(roc_auc_score(y,p)),per_class=roc_auc_score(y,p,average=None).tolist())
def main():
    assert os.getenv('SLURM_JOB_ID'); z=np.load(O/'foundation_oof.npz'); data={k:z[k] for k in z.files}; ids=z['study_ids']; idx={s:i for i,s in enumerate(ids)}; p=np.full_like(z['eff'],np.nan); audit=[]
    for stage,f in [('oof',0),('oof',1),('oof',2),('full',0)]:
        old=json.load(open(O/'dino'/stage/('fold'+str(f))/'history.json')); new=json.load(open(O/'dino_short'/stage/('fold'+str(f))/'history.json')); assert len(new)==3 and len(old)==5; assert all(x['train_images']==y['train_images'] and x['steps']==y['steps'] for x,y in zip(old[:3],new)); delta=max(abs(x['loss']-y['loss']) for x,y in zip(old[:3],new)); audit.append(dict(stage=stage,fold=f,max_prefix_loss_delta=delta,samples_and_steps_match=True)); assert delta<.001, audit[-1]
        if stage=='oof':
            q=np.load(O/'production/short'/stage/('fold'+str(f))/'predictions.npz'); rows=np.array([idx[s] for s in q['study_ids']]); assert np.array_equal(z['y'][rows],q['y']) and np.all(z['fold'][rows]==f); p[rows]=q['probs']
    assert np.isfinite(p).all(); data.update(short=p,eff_short=.5*z['eff']+.5*p,triple_short=(z['eff']+p+z['siglip'])/3); names=['eff','eff_dino','eff_short','triple','triple_short']; report=dict(prefix_audit=audit,folds=[],pooled={k:score(z['y'],data[k]) for k in names},caveat='Shorter budget proposed after observing overfit; exploratory comparison, no online guarantee. Fixed first-three-epoch prefix, no within-run best checkpoint selection.'); folds=[]
    for f in range(3):
        sel=z['fold']==f; report['folds'].append(dict(fold=f,**{k:score(z['y'][sel],data[k][sel]) for k in names})); groups,inv=np.unique(z['groups'][sel],return_inverse=True); folds.append((len(groups),inv,{k:prep(z['y'][sel],data[k][sel]) for k in names}))
    pairs=[('eff_short','eff_dino'),('triple_short','triple'),('eff_short','eff')]; draws={u+'_minus_'+v:[] for u,v in pairs}; rng=np.random.default_rng(20261030)
    for rep in range(500):
        scores=[]
        for n,inv,prepared in folds:
            w=np.bincount(rng.integers(0,n,n),minlength=n)[inv]; scores.append({k:auc(v,w) for k,v in prepared.items()})
        for u,v in pairs: draws[u+'_minus_'+v].append(np.mean([s[u]-s[v] for s in scores],axis=0))
    report['bootstrap']={}
    for u,v in pairs:
        x=np.asarray(draws[u+'_minus_'+v]); assert np.isfinite(x).all(); ds=[r[u]['macro']-r[v]['macro'] for r in report['folds']]; report['bootstrap'][u+'_minus_'+v]=dict(fold_deltas=ds,mean_fold_delta=float(np.mean(ds)),macro_ci95=np.quantile(x.mean(1),[.025,.975]).tolist(),per_class_ci95=np.quantile(x,[.025,.975],axis=0).T.tolist())
    full=np.load(O/'foundation_valid.npz'); v={k:full[k] for k in full.files}; q=np.load(O/'production/short/full/fold0/predictions.npz'); assert np.array_equal(full['study_ids'],q['study_ids']) and np.array_equal(full['y'],q['y']); v.update(short=q['probs'].astype(float),eff_short=.5*full['eff']+.5*q['probs'],triple_short=(full['eff']+full['siglip']+q['probs'])/3); report['valid']={k:score(full['y'],v[k]) for k in names+['original77']}; np.savez_compressed(O/'foundation_oof.npz',**data); np.savez_compressed(O/'foundation_valid.npz',**v); (O/'short_comparison.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
