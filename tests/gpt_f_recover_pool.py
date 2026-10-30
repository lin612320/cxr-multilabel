"""Recover already-computed legacy table; bounded composition, no new pool search.
The old CV evaluates a retrained selection procedure, not this fixed table, and
its comparator is a global equal ensemble rather than perclass_w02.json.
This audit does not claim that the selected table is independently validated.
"""
import csv,copy
from gpt_f_common import *
from gpt_f_analyze import interval
def main():
    z,original,y,base=base_valid();path=R/'results/batch_20261125_a/fuse20/fuse_report.json';old=json.load(open(path));tab=old['perclass']['per_class_members'];members=sorted({m for ms in tab.values() for m in ms});assert len(members)==7 and not any(m.startswith(('q01_','q02_')) for m in members)
    kroot=R/'results/gpt_20261029_a/c1_candidates/k02';km=json.load(open(kroot/'manifest.json'));assert km['single_c1']==.7669660678642715;assert json.load(open(R/'results/batch_20261024_b'/km['member']/'metrics.json'))['train_images']==30344
    kp=np.load(kroot/'predictions.npz')['valid'];probs={m:z[m+'__probs'].astype(float) for m in members};probs[km['member']]=kp.astype(float)
    configs={}
    for alpha in [0.,.5,1.]:
        name={0.:'legacy_pool20',.5:'pool20_expert_half',1.:'pool20_expert_full'}[alpha]
        weights={c:{m:1/len(ms) for m in ms} for c,ms in tab.items()}
        if alpha:
            weights['c1']={m:(1-alpha)*w for m,w in weights['c1'].items() if (1-alpha)*w>0};weights['c1'][km['member']]=alpha
        configs[name]=weights
    # These fixed soup integrations are diagnostic, not additional broad searches.
    for arm in ['base_seeds','base_tail']:
        pred=np.load(O/'soup/full/fold0'/(arm+'.npz'));assert np.array_equal(pred['study_ids'],z['study_ids']);probs['soup_'+arm]=pred['probs'].astype(float)
        weights=copy.deepcopy(configs['pool20_expert_full']);oldname=next(m for m in members if m.startswith('w02_'))
        for ws in weights.values():
            if oldname in ws:ws['soup_'+arm]=ws.pop(oldname)
        configs['pool20_expert_'+arm]=weights
    raw=list(csv.DictReader((Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv').open()));gm={r['Study_id']:r['Subject_id'] for r in raw};groups=np.asarray([gm[s] for s in z['study_ids']]);preds={};report={}
    for name,weights in configs.items():
        p=np.column_stack([sum(probs[m][:,j]*w for m,w in weights[f'c{j+1}'].items()) for j in range(10)]);assert np.isfinite(p).all();preds[name]=p
        report[name]=dict(**score(y,p),delta_vs_original=score(y,p)['macro']-score(y,base)['macro'],weights=weights,patient_bootstrap=interval([(y,groups,{'new':p,'base':base})],'new','base'))
    legacy_fp32=np.column_stack([np.mean([z[m+'__probs'][:,j] for m in tab[f'c{j+1}']],axis=0) for j in range(10)])
    legacy_check=score(y,legacy_fp32)['macro']
    print('LEGACY_PRECISION_CHECK',legacy_check,old['perclass']['auc_all'],report['legacy_pool20']['macro'],flush=True)
    assert abs(legacy_check-old['perclass']['auc_all'])<1e-12
    # Ranking is descriptive; all candidates were selected using this historical valid.
    out=dict(baseline=score(y,base),legacy_report_sha256=sha(path),legacy_cv=old['cv'],legacy_cv_comparator='global uniform mean of baseline member union, not current per-class table; evaluates reselected fold tables',legacy_members=members,legacy_partial_training_members=[],c1_expert_source=km,candidates=report,best_local=max(report,key=lambda n:report[n]['macro']),caveat='Repeated official-valid selection, no independent old-seven backbone OOF. Bootstrap conditional on these selected models, not selection-corrected. No online gain inferred. New parameter-average candidates failed to improve this combination.')
    out['legacy_precision_audit']=dict(original_fp32_auc=legacy_check,fp64_fusion_auc=report['legacy_pool20']['macro'],note='Float32 versus float64 averaging can change ties; final deployment uses explicit float64 fusion.')
    save(O/'recovered_pool_analysis.json',out);np.savez_compressed(O/'recovered_pool_valid.npz',study_ids=z['study_ids'],groups=groups,y=y,original77=base,**preds)
    print('RECOVERED_POOL',[(n,v['macro'],v['patient_bootstrap']['macro_ci95']) for n,v in report.items()],flush=True)
if __name__=='__main__':main()
