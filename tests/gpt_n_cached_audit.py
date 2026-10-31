"""Read-only diagnostic of cohort, trained weights, and marginal score changes.
Hybrid/marginal-swapped predictions are diagnostic only, never deployable candidates.
"""
import json, os, sys, hashlib, math, csv
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
M=R/'results/gpt_20261031_m';H=R/'results/gpt_20261030_h';O=R/'results/gpt_20261031_n'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8')
def fuse(ms,table):
    return np.stack([np.mean([ms[n][:,c] for n in table[f'c{c+1}']],axis=0,dtype=np.float64) for c in range(10)],axis=1).astype(np.float32)
def summaries(y,ms,table,delivery=False):
    alltable={c:sorted(ms) for c in table};b=fuse(ms,table);g=fuse(ms,alltable);hh=.5*b.astype(float)+.5*g.astype(float)
    if delivery:
        predictions=[]
        for tag in ['seven_global_int8','half_global_int8']:
            cfg=json.load(open(M/'deploy'/tag/'model/candidate.json'))
            pp=np.stack([ms[m['id']] for m in cfg['members']],axis=2).astype(float)
            predictions.append((pp*np.asarray(cfg['weights'],dtype=float)[None]).sum(2))
        g,hh=predictions
    auc={n:roc_auc_score(y,p,average=None) for n,p in [('original_table',b),('global',g),('half',hh)]}
    return dict(auc={n:dict(macro=float(a.mean()),per_class=a.tolist()) for n,a in auc.items()},
                global_delta=float(np.mean(auc['global']-auc['original_table'])),half_delta=float(np.mean(auc['half']-auc['original_table'])),
                global_per_class_delta=(auc['global']-auc['original_table']).tolist(),half_per_class_delta=(auc['half']-auc['original_table']).tolist())
def marginal_swap(rank_source,scale_source):
    assert rank_source.shape==scale_source.shape
    n=len(rank_source);out=np.empty_like(rank_source,dtype=np.float64)
    for c in range(rank_source.shape[1]):
        positions=rankdata(rank_source[:,c],method='average')-1
        values=np.interp(positions,np.arange(n),np.sort(scale_source[:,c]))
        # Preserve source ties and strict order even if the target marginal has ties.
        out[:,c]=(1-2e-10)*values+1e-10+1e-10*positions/max(1,n-1)
    return out
def main():
    assert os.environ.get('SLURM_JOB_ID');out=O/'cached_audit';out.mkdir()
    table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members'];names=sorted({n for v in table.values() for n in v});assert len(names)==7
    stages={};details=[];sources=[];oof_reports=[];fold_valid=[]
    def member_rows(stage,f,y,ms):
        for n,p in ms.items():
            auc=roc_auc_score(y,p,average=None)
            for c in range(10):
                details.append(dict(stage=stage,fold=f,member=n,class_id=c+1,study_count=len(y),positive_count=int(y[:,c].sum()),auc=float(auc[c]),mean=float(p[:,c].mean()),std=float(p[:,c].std()),positive_mean=float(p[y[:,c]==1,c].mean()),negative_mean=float(p[y[:,c]==0,c].mean()),in_original_table=n in table[f'c{c+1}']))
    for f in range(3):
        ms={};ids=None;y=None
        for n in names:
            p=M/f'resolution/fold{f}'/n.split('_')[0]/'heldout_320.npz';rec=json.load(open(p.parent/'complete.json'));assert sha(p)==rec['prediction_320_sha256'];assert rec['patient_overlap']==0 and rec['max_abs_320_vs_h']==0
            d=np.load(p)
            if ids is None:ids=d['study_ids'];y=d['y']
            else:np.testing.assert_array_equal(ids,d['study_ids']);np.testing.assert_array_equal(y,d['y'])
            ms[n]=d['probs'];sources.append(dict(path=str(p.relative_to(R)),sha256=sha(p)))
        oof_reports.append(summaries(y,ms,table));member_rows('heldout_oof',f,y,ms)
        p=M/f'transfer_audit/fold_model_{f}_official_valid.npz';d=np.load(p);fm={n:d[n] for n in names};fold_valid.append((d['study_ids'],d['y'],fm));stages[f'fold{f}_official_valid']=summaries(d['y'],fm,table);member_rows('fold_model_official_valid',f,d['y'],fm);sources.append(dict(path=str(p.relative_to(R)),sha256=sha(p)))
    stages['heldout_oof_mean']=dict(global_delta=float(np.mean([s['global_delta'] for s in oof_reports])),half_delta=float(np.mean([s['half_delta'] for s in oof_reports])),folds=oof_reports)
    stages['fold_models_official_valid_mean']={k:float(np.mean([stages[f'fold{f}_official_valid'][k] for f in range(3)])) for k in ['global_delta','half_delta']}
    p=M/'deploy/raw_valid_resume_predictions.npz';d=np.load(p);sources.append(dict(path=str(p.relative_to(R)),sha256=sha(p)));ids=d['study_ids'];y=d['y'];full={n:d['original_'+n] for n in names};quant={n:d['quant_'+n] for n in names}
    for k,ms in [('full_runtime_no_int8',full),('full_runtime_w02_int8',quant)]:stages[k]=summaries(y,ms,table,delivery=True);member_rows(k,-1,y,ms)
    stages['full_runtime_float32_fusion_reference']=summaries(y,full,table)
    fixed_base=stages['full_runtime_no_int8']['auc']['original_table']['macro']
    qstage=stages['full_runtime_w02_int8'];qstage['fixed_unquant_baseline_comparison']={k: qstage['auc'][k]['macro']-fixed_base for k in ['original_table','global','half']}
    expected=json.load(open(M/'deploy/seven_global_int8/validation.json'));assert abs(stages['full_runtime_no_int8']['auc']['original_table']['macro']-expected['baseline_macro'])<1e-7
    assert abs(stages['full_runtime_w02_int8']['auc']['global']['macro']-expected['candidate_macro'])<1e-12
    expected20=json.load(open(M/'deploy/half_global_int8/validation.json'));assert abs(qstage['auc']['half']['macro']-expected20['candidate_macro'])<1e-12
    swaps=[];correlations=[];mixed=[]
    for f,(fids,fy,fm) in enumerate(fold_valid):
        idx={s:i for i,s in enumerate(fids)};order=np.array([idx[s] for s in ids]);np.testing.assert_array_equal(fy[order],y);fm={n:p[order] for n,p in fm.items()}
        for kind,ms in [('full_ranks_fold_marginals',{n:marginal_swap(full[n],fm[n]) for n in names}),('fold_ranks_full_marginals',{n:marginal_swap(fm[n],full[n]) for n in names})]:
            rank_origin=full if kind.startswith('full_ranks') else fm
            for n in names:np.testing.assert_allclose(roc_auc_score(y,ms[n],average=None),roc_auc_score(y,rank_origin[n],average=None),rtol=0,atol=1e-12)
            swaps.append(dict(fold=f,diagnostic=kind,report=summaries(y,ms,table)))
        for n in names:
            mix=dict(fm);mix[n]=full[n];mixed.append(dict(fold=f,replaced_member=n,report=summaries(y,mix,table)))
            for c in range(10):correlations.append(dict(fold=f,member=n,class_id=c+1,spearman=float(spearmanr(fm[n][:,c],full[n][:,c]).statistic),max_probability_difference=float(np.max(np.abs(fm[n][:,c]-full[n][:,c])))))
    deltas={}
    for k in ['global_delta','half_delta']:
        a=stages['heldout_oof_mean'][k];b=stages['fold_models_official_valid_mean'][k];c=stages['full_runtime_no_int8'][k];q=qstage['fixed_unquant_baseline_comparison'][k.replace('_delta','')]
        deltas[k]=dict(OOF=a,fold_models_on_official_valid=b,full_runtime_no_int8=c,full_runtime_int8=q,cohort_associated_change=b-a,weights_and_runtime_associated_change=c-b,quantization_associated_change=q-c)
    # Inspect the stored training recipes, without changing or loading the network.
    import torch
    recipes=[];audit=json.load(open(M/'legacy_audit/summary.json'))['models']
    keys=['model','seed','epochs','batch_size','lr','min_lr','weight_decay','norm_mean','norm_std','optimizer','loss','pos_weight','init_from','pretrained','valid_official']
    for n in names:
        path=R/audit[n]['source'];assert sha(path)==audit[n]['source_sha256'];ck=torch.load(path,map_location='cpu',weights_only=False);cfg=ck.get('config',{});prod={k:cfg.get(k) for k in keys};full_bs=int(cfg.get('batch_size',32));ep=int(ck['epoch']);hrows=[]
        for f in range(3):
            root=H/f'baseline/fold{f}'/n.split('_')[0];rec=json.load(open(root/'complete.json'));fcfg=json.load(open(R/rec['path']));hp=json.load(open(root/'h_protocol.json'))
            hrows.append(dict(fold=f,config={k:fcfg.get(k) for k in keys},train_images=rec['train_images'],fixed_stop_epoch=hp['fixed_stop_epoch'],schedule_epochs=hp['schedule_epochs'],nominal_batches=math.ceil(rec['train_images']/int(fcfg['batch_size']))*hp['fixed_stop_epoch']))
        recipes.append(dict(member=n,production_config=prod,production_epoch=ep,production_nominal_batches=math.ceil(30344/full_bs)*ep,folds=hrows,step_count_note='nominal ceil(image_count/batch_size)*epochs; inspect loader/sampler/drop_last/accum before causal use'))
        del ck
    result=dict(stages=stages,decomposition=deltas,marginal_swaps=swaps,mixed_sources_diagnostic=mixed,member_rank_correlations=correlations,recipes=recipes,sources=sources,job=os.environ['SLURM_JOB_ID'],code_sha256=sha(Path(__file__)),candidate_created=False,caveat='All swaps are observational diagnostics on official valid, not deployable candidates or causal proof. Reused evaluation data; no test data read.')
    save(out/'summary.json',result)
    with (out/'member_class.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
    save(out/'FINISHED.json',dict(summary_sha256=sha(out/'summary.json'),member_csv_sha256=sha(out/'member_class.csv'),at=datetime.now().astimezone().isoformat()))
    print('N1_DECOMPOSITION',json.dumps(deltas),flush=True)
if __name__=='__main__':main()
