"""Fixed architecture-specific size by explicit 2x2 budget ablation; no fitting."""
import json,os,sys
from pathlib import Path
import numpy as np
from gpt_h_evaluate import score,bootstrap,sha
from gpt_m_resolution import fuse,guard
R=Path(__file__).resolve().parents[1];O=R/'results/gpt_20261031_m';H=R/'results/gpt_20261030_h'

def main():
    assert os.environ.get('SLURM_JOB_ID');guard()
    out=O/'family_budget';out.mkdir()
    source=O/'resolution';assert (source/'FINISHED.json').exists()
    m=np.load(source/'full_fusion_oof.npz');ids=m['study_ids'];y=m['y'];groups=m['groups'];fold=m['fold'];base=m['baseline'];ix={s:i for i,s in enumerate(ids)}
    table=json.load(open(R/'tests/gpt_h_configs/protocol.json'))['table'];names=sorted({n for v in table.values() for n in v})
    predictions={s:{} for s in (320,384)};sources=[]
    for name in names:
        short=name.split('_')[0]
        for size in (320,384):
            p=np.full(y.shape,np.nan,np.float32);seen=np.zeros(len(ids),int)
            for f in range(3):
                d=source/f'fold{f}'/short;r=json.load(open(d/'complete.json'));path=d/f'heldout_{size}.npz'
                assert sha(path)==r[f'prediction_{size}_sha256'];assert r['max_abs_320_vs_h']==0 and r['patient_overlap']==0
                z=np.load(path);ind=np.array([ix[s] for s in z['study_ids']]);assert (fold[ind]==f).all() and np.array_equal(y[ind],z['y'])
                p[ind]=z['probs'];seen[ind]+=1;sources.append(dict(member=name,size=size,fold=f,sha256=sha(path)))
            assert (seen==1).all() and np.isfinite(p).all();predictions[size][name]=p
    np.testing.assert_array_equal(fuse(predictions[320],table),base)
    six={c:[n for n in v if not n.startswith('k01_')] for c,v in table.items()};assert all(six.values())
    assert len({n for v in six.values() for n in v})==6
    family={n:predictions[384][n] if n.startswith(('i05_','t02_')) else predictions[320][n] for n in names}
    candidates={'seven320':base,'seven_eff384':fuse(family,table),'six320':fuse(predictions[320],six),'six_eff384':fuse(family,six)}
    b=score(y,base,fold,groups);reports={}
    for name,p in candidates.items():
        v=score(y,p,fold,groups);v['delta_vs_original_seven']=v['mean_fold_macro']-b['mean_fold_macro']
        v['fold_deltas']=[a['macro']-z['macro'] for a,z in zip(v['folds'],b['folds'])]
        v['equal_patient_delta']=v['equal_patient_pooled_macro']-b['equal_patient_pooled_macro']
        v['bootstrap_vs_original']=bootstrap(y,base,p,fold,groups,500)
        if name.endswith('eff384'):
            control=candidates[name.replace('_eff384','320')];control_score=score(y,control,fold,groups)
            v['size_delta_vs_same_members']=v['mean_fold_macro']-control_score['mean_fold_macro']
            v['bootstrap_size_effect']=bootstrap(y,control,p,fold,groups,500)
        v['strong_evidence_gate']=v['delta_vs_original_seven']>=.001 and min(v['fold_deltas'])>0 and v['bootstrap_vs_original']['mean_fold_macro_ci95'][0]>0 and v['equal_patient_delta']>=0
        v['table']=six if name.startswith('six') else table
        v['resolution_by_member']={n:384 if name.endswith('eff384') and n.startswith(('i05_','t02_')) else 320 for n in sorted({n for a in v['table'].values() for n in a})}
        reports[name]=v;print('FULL_FUSION_M2',name,v['mean_fold_macro'],v['delta_vs_original_seven'],v['fold_deltas'],v['bootstrap_vs_original']['mean_fold_macro_ci95'],v['equal_patient_delta'],flush=True)
    (out/'summary.json').write_text(json.dumps(dict(candidates=reports,sources=sources,job=os.environ['SLURM_JOB_ID'],code_sha256=sha(Path(__file__)),source_summary_sha256=sha(source/'summary.json'),caveat='Exploratory; this fixed factorial was registered after the all384 result. No online prediction.'),indent=2))
    np.savez_compressed(out/'full_fusion_oof.npz',study_ids=ids,y=y,groups=groups,fold=fold,**candidates)
    (out/'FINISHED.json').write_text(json.dumps(dict(summary_sha256=sha(out/'summary.json'))))

if __name__=='__main__':main()
