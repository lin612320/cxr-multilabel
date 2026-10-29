"""Read-only paired analysis; never tune on test or use local gain as online proof."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_d'; RID='i05_efficientnetv2s_full_e6_grouped_hflip_s7'
def sc(y,p): return dict(macro=float(roc_auc_score(y,p)),per_class=roc_auc_score(y,p,average=None).tolist())
def main():
    ref=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz'); ids=ref['study_ids']; ix={s:i for i,s in enumerate(ids)}; y=ref['y']; base=ref['probs']; all_reports={}
    for family,arms in [('fullnetwork',['bce','auc']),('bn_reset',['bce','auc']),('detail',['low','raw']),('detail_global_only',['low','raw'])]:
        report=dict(family=family,baseline=sc(y,base),folds=[],complete_oof=False,online_status='not submitted'); predictions={arm:np.full_like(base,np.nan) for arm in arms}; covered={arm:np.zeros(len(ids),int) for arm in arms}
        for f in range(3):
            row=dict(fold=f,baseline=sc(y[ref['fold']==f],base[ref['fold']==f])); summaries=[]
            for arm in arms:
                d=O/family/'oof'/('fold'+str(f))/arm
                if not (d/'summary.json').exists(): continue
                s=json.load(open(d/'summary.json')); p=np.load(d/'predictions.npz'); ii=np.array([ix[k] for k in p['study_ids']]); assert (ref['fold'][ii]==f).all() and np.array_equal(p['y'],y[ii]); predictions[arm][ii]=p['probs']; covered[arm][ii]+=1; row[arm]=sc(p['y'],p['probs']); summaries.append(s)
            if len(summaries)==2:
                assert summaries[0]['steps']==summaries[1]['steps'] and summaries[0]['order_sha256']==summaries[1]['order_sha256']; row['treatment_minus_control']=row[arms[1]]['macro']-row[arms[0]]['macro']; row['treatment_minus_baseline']=row[arms[1]]['macro']-row['baseline']['macro']
            report['folds'].append(row)
        if all((covered[a]==1).all() for a in arms):
            report['complete_oof']=True; report['pooled']={a:sc(y,predictions[a]) for a in arms}; report['mean_fold_delta']=float(np.mean([r['treatment_minus_control'] for r in report['folds']])); report['treatment_wins_folds']=sum(r['treatment_minus_control']>0 for r in report['folds']); np.savez_compressed(O/(family+'_oof_comparison.npz'),study_ids=ids,y=y,groups=ref['groups'],fold=ref['fold'],baseline=base,**predictions)
        Z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); K=np.load(R/'results/gpt_20261029_a/c1_candidates/k02/predictions.npz'); T=json.load(open(R/'results/gpt_20261029_a/c1_candidates/k02_specialist/per_class_members.json'))['per_class_members']; Y=np.load(R/'results/gpt_20261029_b/spatial/valid_meta.npz')['y']; members={m:(K['valid'] if m.startswith('k02_') else Z[m+'__probs']).astype(float) for m in set(sum(T.values(),[]))}; baseline=np.column_stack([np.mean([members[m][:,j] for m in T['c'+str(j+1)]],axis=0) for j in range(10)]); assert abs(roc_auc_score(Y,baseline)-.8223924064945025)<1e-12; report['candidate5_valid_baseline']=sc(Y,baseline); report['full_valid']={}
        for arm in arms:
            d=O/family/'full/fold0'/arm
            if not (d/'summary.json').exists(): continue
            p=np.load(d/'predictions.npz'); assert np.array_equal(p['study_ids'],Z['study_ids']) and np.array_equal(p['y'],Y); q=p['probs'].astype(float); swapped=dict(members); swapped[RID]=q; mix=np.column_stack([np.mean([swapped[m][:,j] for m in T['c'+str(j+1)]],axis=0) for j in range(10)]); report['full_valid'][arm]=dict(single=sc(Y,q),swap=sc(Y,mix),blend20=sc(Y,.8*mix+.2*q))
        (O/(family+'_comparison.json')).write_text(json.dumps(report,indent=2)); all_reports[family]=report
    print(json.dumps(all_reports,indent=2))
if __name__=='__main__': main()
