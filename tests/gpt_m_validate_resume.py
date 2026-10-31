"""Resume only raw valid after job123852's report-import failure; preserve all outputs."""
from gpt_m_deploy import *
from gpt_m_valid_metrics import evaluate
@torch.no_grad()
def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();guard();torch.set_num_threads(1);D=O/'deploy';assert not (D/'VALIDATION_COMPLETE.json').exists()
    qr=json.load(open(D/'quantization_oof.json'));assert qr['delta']>=.001 and min(qr['fold_deltas'])>0 and qr['bootstrap']['mean_fold_macro_ci95'][0]>0
    m3=json.load(open(O/'global/summary.json'));audit=json.load(open(O/'legacy_audit/summary.json'));table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members'];names=sorted({n for v in table.values() for n in v});w=next(n for n in names if n.startswith('w02_'));roots={t:D/t for t in ('seven_global_int8','three_families')};configs={t:json.load(open(root/'model/candidate.json')) for t,root in roots.items()}
    for tag,root in roots.items():
        assert not (root/'validation.json').exists() and not (root/'submission.csv').exists()
        for item in configs[tag]['members']:assert sha(root/'model'/item['file'])==item['sha256']
    impl=runtime(roots['seven_global_int8']);vid,vg,gray,si=raw_set(impl,'valid');assert len(vid)==859 and len(gray)==1422 and len(set(vg))==228
    labels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv');assert set(vid)==set(labels);y=np.stack([labels[s] for s in vid]);per=infer_all(impl,roots['seven_global_int8'],configs['seven_global_int8'],gray,si,len(vid))
    c3=configs['three_families'];item=next(m for m in c3['members'] if m['id']==w);net=impl.load_member(roots['three_families']/'model',item);chunks=[]
    for i in range(len(gray)):
        guard();chunks.append(impl.infer_shared([net],gray[i:i+1],c3)[0])
    original=dict(per);original[w]=aggregate(np.concatenate(chunks),si,len(vid)).astype(float);del net;gc.collect();torch.cuda.empty_cache()
    # Persist costly predictions before report calculation, unlike the failed attempt.
    np.savez_compressed(D/'raw_valid_resume_predictions.npz',study_ids=vid,groups=vg,y=y,**{'quant_'+n:p for n,p in per.items()},**{'original_'+n:p for n,p in original.items()})
    base=fuse(original,table).astype(float);unquant=fuse(original,m3['candidates']['seven_global']['table']).astype(float);reports={}
    for tag,cfg in configs.items():
        cur=per if tag=='seven_global_int8' else original;p=impl.fuse([cur[n['id']] for n in cfg['members']],cfg);v=evaluate(y,base,p,vg);v.update(tag=tag,device=torch.cuda.get_device_name(),model_bytes=json.load(open(roots[tag]/'size.json')),oof=qr if tag=='seven_global_int8' else m3['candidates']['three_families'],m3_summary_sha256=sha(O/'global/summary.json'),actual_T4='unmeasured',csv_created=False)
        if tag=='seven_global_int8':v['official_valid_quantization_delta']=evaluate(y,unquant,p,vg)['delta']
        reports[tag]=v;save(roots[tag]/'validation.json',v);np.savez_compressed(roots[tag]/'valid.npz',study_ids=vid,groups=vg,y=y,baseline=base,candidate=p);print('RAW_VALID_FULL_FUSION',tag,v['baseline_macro'],v['candidate_macro'],v['delta'],flush=True)
    save(D/'VALIDATION_COMPLETE.json',dict(reports=reports,job=os.environ['SLURM_JOB_ID'],source_provenance={n:audit['models'][n] for n in names},code_sha256=sha(Path(__file__)),no_csv=True,previous_failed_job='123852',resumed='only raw valid; OOF quantization and frozen deployments reused'))
if __name__=='__main__':main()
