"""Analyze fixed continuation arms and production FP16 predictions; no test fitting."""
import os,json,argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from gpt_d_uncertainty import prep,auc
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'
def sc(y,p): return dict(macro=float(roc_auc_score(y,p)),per_class=roc_auc_score(y,p,average=None).tolist())
def logit(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def main(production=False):
    old=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz'); names=['initial','last4','all']; ys=old['y']; ids=old['study_ids']; report=dict(precision='FP16' if production else 'BF16',folds=[],complete=False); arrays={}; sources={a:(O/'production'/a if production else O/'dino' if a=='initial' else O/'continuation'/a) for a in names}
    for a in names:
        P=np.full_like(old['probs'],np.nan)
        for f in range(3):
            path=sources[a]/'oof'/('fold'+str(f))/'predictions.npz'
            if not path.exists(): continue
            z=np.load(path); ix={s:i for i,s in enumerate(ids)}; rows=np.array([ix[s] for s in z['study_ids']]); assert np.array_equal(ys[rows],z['y']) and np.all(old['fold'][rows]==f); P[rows]=z['probs']; base=old['probs'][rows]; report['folds'].append(dict(arm=a,fold=f,baseline=sc(z['y'],base),single=sc(z['y'],P[rows]),pair50=sc(z['y'],.5*base+.5*P[rows]),logit50=sc(z['y'],.5*logit(base)+.5*logit(P[rows]))))
        arrays[a]=P
    report['complete']=all(np.isfinite(p).all() for p in arrays.values())
    if report['complete']:
        keys={**arrays,**{a+'_pair50':.5*old['probs']+.5*p for a,p in arrays.items()},**{a+'_logit50':.5*logit(old['probs'])+.5*logit(p) for a,p in arrays.items()},'baseline':old['probs']}; report['pooled']={a:sc(ys,p) for a,p in keys.items()}; report['paired_control_audit']=[]
        for stage,f in [('oof',0),('oof',1),('oof',2),('full',0)]:
            x=json.load(open(O/'continuation/last4'/stage/('fold'+str(f))/'summary.json')); z=json.load(open(O/'continuation/all'/stage/('fold'+str(f))/'summary.json')); cx=x['config'].copy(); cz=z['config'].copy(); cx.pop('mode'); cz.pop('mode'); assert cx==cz and x['order_sha256']==z['order_sha256'] and x['steps']==z['steps']; assert x['block0_change']==0 and z['block0_change']>0; report['paired_control_audit'].append(dict(stage=stage,fold=f,configs_only_mode_diff=True,sample_order_identical=True,steps=x['steps']))
        if production:
            np.savez_compressed(O/'production/comparison_oof.npz',study_ids=ids,y=ys,groups=old['groups'],fold=old['fold'],**keys)
            rng=np.random.default_rng(20261030); folds=[]
            for f in range(3):
                s=old['fold']==f; groups,inv=np.unique(old['groups'][s],return_inverse=True); folds.append((len(groups),inv,{a:prep(ys[s],p[s]) for a,p in keys.items()}))
            pairs=[('last4_pair50','initial_pair50'),('all_pair50','last4_pair50'),('all_pair50','initial_pair50'),('all_pair50','baseline'),('all_logit50','all_pair50')]; draws={a+'_minus_'+b:[] for a,b in pairs}
            for rep in range(300):
                scores=[]
                for n,inv,data in folds:
                    w=np.bincount(rng.integers(0,n,n),minlength=n)[inv]; scores.append({a:auc(v,w) for a,v in data.items()})
                for a,b in pairs: draws[a+'_minus_'+b].append(np.mean([s[a]-s[b] for s in scores],axis=0))
            report['bootstrap']={k:dict(macro_ci95=np.quantile(np.asarray(v).mean(1),[.025,.975]).tolist(),perclass_ci95=np.quantile(v,[.025,.975],axis=0).T.tolist()) for k,v in draws.items()}; report['bootstrap_caveat']='Exploratory paired patient resampling within folds, not adjusted for research selection; not online performance.'
    Z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; rid='i05_efficientnetv2s_full_e6_grouped_hflip_s7'; B=np.column_stack([np.mean([Z[m+'__probs'][:,j].astype(float) for m in table['c'+str(j+1)]],axis=0) for j in range(10)]); report['valid']={}
    for a in names:
        path=sources[a]/'full/fold0/predictions.npz'
        if not path.exists(): continue
        z=np.load(path); assert np.array_equal(z['study_ids'],Z['study_ids']); y=z['y']; P=z['probs'].astype(float); base=Z[rid+'__probs'].astype(float); S=np.column_stack([np.mean([(P if m.startswith('w02_') else Z[m+'__probs'])[:,j] for m in table['c'+str(j+1)]],axis=0,dtype=float) for j in range(10)]); assert abs(roc_auc_score(y,B)-.821252588854024)<1e-9
        report['valid'][a]={k:sc(y,p) for k,p in dict(original77=B,eff=base,single=P,pair20=.8*base+.2*P,pair50=.5*base+.5*P,logit50=.5*logit(base)+.5*logit(P),swap_w02=S).items()}
    path=O/('production/comparison.json' if production else 'continuation_comparison.json'); path.write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--production',action='store_true'); a=ap.parse_args(); main(a.production)
