"""Fixed DINO pairing diagnostics; no fitting or test reads."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'
def sc(y,p): return dict(macro=float(roc_auc_score(y,p)),per_class=roc_auc_score(y,p,average=None).tolist())
def main():
    d=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz'); ids=d['study_ids']; ix={s:i for i,s in enumerate(ids)}; y=d['y']; base=d['probs'].astype(float); new=np.full_like(base,np.nan); rows=[]
    for f in range(3):
        path=O/('dino/oof/fold'+str(f)+'/predictions.npz')
        if not path.exists(): continue
        v=np.load(path); ii=np.array([ix[s] for s in v['study_ids']]); assert (d['fold'][ii]==f).all() and np.array_equal(y[ii],v['y']); new[ii]=v['probs']; rows.append(dict(fold=f,baseline=sc(y[ii],base[ii]),dino=sc(y[ii],new[ii]),pair20=sc(y[ii],.8*base[ii]+.2*new[ii]),pair50=sc(y[ii],.5*base[ii]+.5*new[ii])))
    report=dict(folds=rows,complete_oof=len(rows)==3,design='fixed .2/.5 DINO pairing with patient-isolated EffV2S; not the legacy 7-model ensemble OOF',online='not submitted')
    if len(rows)==3:
        report['pooled']={k:sc(y,p) for k,p in dict(baseline=base,dino=new,pair20=.8*base+.2*new,pair50=.5*base+.5*new).items()}; report['mean_fold_delta']={k:float(np.mean([r[k]['macro']-r['baseline']['macro'] for r in rows])) for k in ['dino','pair20','pair50']}; np.savez_compressed(O/'dino_oof.npz',study_ids=ids,y=y,groups=d['groups'],fold=d['fold'],baseline=base,dino=new,pair20=.8*base+.2*new,pair50=.5*base+.5*new)
    path=O/'dino/full/fold0/predictions.npz'
    if path.exists():
        v=np.load(path); Z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); assert np.array_equal(v['study_ids'],Z['study_ids']); T=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; P=v['probs'].astype(float); rid='i05_efficientnetv2s_full_e6_grouped_hflip_s7'; B=np.column_stack([np.mean([Z[m+'__probs'][:,j].astype(float) for m in T['c'+str(j+1)]],axis=0) for j in range(10)]); S=np.column_stack([np.mean([(P if m.startswith('w02_') else Z[m+'__probs'])[:,j] for m in T['c'+str(j+1)]],axis=0,dtype=float) for j in range(10)]); assert abs(roc_auc_score(v['y'],B)-.821252588854024)<1e-9
        report['valid']={k:sc(v['y'],p) for k,p in dict(baseline=B,dino=P,pair20=.8*Z[rid+'__probs']+.2*P,pair50=.5*Z[rid+'__probs']+.5*P,swap_w02=S,swap_w02_blend20=.8*S+.2*P).items()}
    (O/'dino_comparison.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
