"""One fixed half-shrinkage contrast, after explicitly recorded validation conflict."""
from gpt_m_deploy import *
from src.train import _load_ckpt
from gpt_m_valid_metrics import evaluate
@torch.no_grad()
def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4);guard();out=O/'shrink';out.mkdir();D=O/'deploy';m3=json.load(open(O/'global/summary.json'));z=np.load(O/'global/full_fusion_oof.npz');ids=z['study_ids'];y=z['y'];fold=z['fold'];groups=z['groups'];ix={s:i for i,s in enumerate(ids)};table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members'];names=sorted({n for v in table.values() for n in v});w=next(n for n in names if n.startswith('w02_'));ms={};sources=[]
    for n in names:
        p=np.empty(y.shape,np.float32)
        for f in range(3):
            d=O/'resolution'/f'fold{f}'/n.split('_')[0];path=d/'heldout_320.npz';r=json.load(open(d/'complete.json'));assert sha(path)==r['prediction_320_sha256'] and r['patient_overlap']==0;a=np.load(path);ind=np.array([ix[s] for s in a['study_ids']]);assert (fold[ind]==f).all() and np.array_equal(y[ind],a['y']);p[ind]=a['probs']
        ms[n]=p
    np.testing.assert_array_equal(fuse(ms,table),z['baseline']);q=np.empty(y.shape,np.float32);cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320');labels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/train.csv')
    for f in range(3):
        guard();d=H/f'baseline/fold{f}/w02';r=json.load(open(d/'complete.json'));assert sha(R/r['checkpoint'])==r['checkpoint_sha256'];cfg=json.load(open(R/r['path']));a=np.load(d/'heldout.npz');ck=torch.load(R/r['checkpoint'],map_location='cpu',weights_only=False);state,scales=quantize(ck['model']);net=build_model(cfg['model'],10,False,size=320);_load_ckpt(net,dequantize(state,scales));net.cuda().eval();ds=CXRDataset(cache,'train',labels,a['study_ids'],False,cfg['norm_mean'],cfg['norm_std']);assert np.array_equal(ds.study_list,a['study_ids']);p=predict(net,ds,int(cfg['batch_size']));q[np.array([ix[s] for s in ds.study_list])]=p;np.savez_compressed(out/f'w02_quant_fold{f}.npz',study_ids=ds.study_list,y=a['y'],probs=p);sources.append(dict(fold=f,checkpoint_sha256=r['checkpoint_sha256'],prediction_sha256=sha(out/f'w02_quant_fold{f}.npz')));del net,ck,state,scales;gc.collect();torch.cuda.empty_cache()
    qm=dict(ms);qm[w]=q;global_table={c:names for c in table};qp=fuse(qm,global_table);np.testing.assert_array_equal(qp,np.load(D/'quantization_oof.npz')['candidate']);baseq=fuse(qm,table)
    root=D/'half_global_int8';(root/'model').mkdir(parents=True);source=D/'seven_global_int8'
    for sub in ('code','licenses'):shutil.copytree(source/sub,root/sub,ignore=shutil.ignore_patterns('__pycache__'))
    for p in (source/'model').iterdir():
        if p.suffix=='.pth':os.link(p,root/'model'/p.name)
    cfg=json.load(open(source/'model/candidate.json'));cfg['candidate_id']=20;cfg['form']='half_global_int8';cfg['weights']=[[.5/7+(.5/len(table[f'c{c+1}']) if n in table[f'c{c+1}'] else 0) for n in names] for c in range(10)];assert [m['id'] for m in cfg['members']]==names;save(root/'model/candidate.json',cfg);impl=runtime(root)
    p=impl.fuse([qm[n] for n in names],cfg);unquant=impl.fuse([ms[n] for n in names],cfg);oo=report_oof(y,z['baseline'],p,fold,groups);oo['quantization_delta']=oo['mean_fold_macro']-score(y,unquant,fold,groups)['mean_fold_macro'];oo['original_table_quantization_delta']=score(y,baseq,fold,groups)['mean_fold_macro']-score(y,z['baseline'],fold,groups)['mean_fold_macro'];oo['source_records']=sources
    np.savez_compressed(out/'full_fusion_oof.npz',study_ids=ids,y=y,fold=fold,groups=groups,baseline=z['baseline'],candidate=p,unquantized=unquant,quantized_original_table=baseq)
    v=np.load(D/'raw_valid_resume_predictions.npz');raw={n:v['quant_'+n] for n in names};orig={n:v['original_'+n] for n in names};base=fuse(orig,table);pred=impl.fuse([raw[n] for n in names],cfg);rep=evaluate(v['y'],base,pred,v['groups']);size=sum(p.stat().st_size for sub in ('code','model','licenses') for p in (root/sub).rglob('*') if p.is_file() and '__pycache__' not in p.parts);assert size<500000000;save(root/'size.json',dict(loaded_model_and_code_license_bytes=size));rep.update(tag='half_global_int8',device=json.load(open(source/'validation.json'))['device'],model_bytes=dict(loaded_model_and_code_license_bytes=size),oof=oo,m3_summary_sha256=sha(O/'global/summary.json'),m4_protocol_sha256=sha(O/'ROUND_M4_PROTOCOL_CN.txt'),actual_T4='unmeasured',csv_created=False)
    save(root/'validation.json',rep);np.savez_compressed(root/'valid.npz',study_ids=v['study_ids'],groups=v['groups'],y=v['y'],baseline=base,candidate=pred);save(out/'summary.json',rep);save(out/'FINISHED.json',dict(summary_sha256=sha(out/'summary.json'),job=os.environ['SLURM_JOB_ID']));print('M4_COMPLETE',oo['delta'],oo['fold_deltas'],oo['bootstrap']['mean_fold_macro_ci95'],oo['equal_patient_delta'],'VALID',rep['delta'],rep['bootstrap']['macro_ci95'],flush=True)
if __name__=='__main__':main()
