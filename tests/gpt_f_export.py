"""Freeze recovered historical table, pack weights, same-device controls and raw export.
No fitting, calibration or selection on test. Candidate ID is immutable after freeze.
"""
import csv,gc,shutil,subprocess,importlib.util
from torch.utils.data import DataLoader
from gpt_f_common import *
from gpt_f_analyze import interval

def source(rid):
    paths=list((R/'results').glob('batch_*/'+rid+'/best.pth'))
    assert len(paths)==1,(rid,paths)
    return paths[0]

def pack(src,dst,quant=False):
    ck=torch.load(src,map_location='cpu',weights_only=False)
    model_name=ck.get('model_name',ck.get('config',{}).get('model'))
    assert model_name
    state=ck['model'];scales={}
    if quant:
        out={}
        for name,w in state.items():
            if w.is_floating_point() and w.ndim>=2:
                scale=w.float().flatten(1).abs().amax(1).clamp_min(1e-12)/127
                shape=[len(scale)]+[1]*(w.ndim-1)
                out[name]=(w.float()/scale.reshape(shape)).round().clamp(-127,127).to(torch.int8);scales[name]=scale
            else:out[name]=w
    else:
        # Keep normalization and LayerScale at original precision.
        net=build_model(model_name,10,pretrained=False,size=320);net.load_state_dict(state,strict=True)
        for module in net.modules():
            if isinstance(module,(torch.nn.Linear,torch.nn.Conv2d)):module.half()
        out=net.state_dict()
    torch.save(dict(model=out,model_name=model_name,quant_scales=scales,source_sha256=sha(src)),dst)
    metrics=src.parent/'metrics.json';proof=json.load(open(metrics)) if metrics.exists() else None
    if proof is not None:assert proof.get('train_images')==30344,(src,proof.get('train_images'))
    config=ck.get('config',{})
    return dict(source=str(src),source_sha256=sha(src),source_config=config,training_metrics=proof,
        training_evidence='metrics train_images=30344' if proof else 'Historical handover says full training; metrics unavailable, checkpoint config retained',
        storage='per-output-channel int8 matrix weights; FP32 dequantization on load' if quant else 'Conv/Linear FP16 storage; normalization unchanged')

@torch.no_grad()
def main():
    assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4);guard()
    analysis=json.load(open(O/'recovered_pool_analysis.json'));name=analysis['best_local'];assert name in ['pool20_expert_half','pool20_expert_full']
    chosen=analysis['candidates'][name];tab=chosen['weights'];ids=sorted({rid for ws in tab.values() for rid in ws});assert len(ids)==8 and not any(r.startswith(('q01_','q02_')) for r in ids)
    label='17_pool20_c1';D=O/'deployment'/label;M=D/'model';C=D/'code';S=O/'candidates'/label
    assert not (M/'candidate.json').exists(),'Frozen candidate already exists; do not overwrite'
    M.mkdir(parents=True,exist_ok=True);C.mkdir(exist_ok=True);S.mkdir(parents=True,exist_ok=True)
    members=[];provenance={}
    for rid in ids:
        guard();src=source(rid);dst=M/(rid+'.pth');provenance[rid]=pack(src,dst,rid.startswith('w02_'))
        members.append(dict(id=rid,file=dst.name,kind='standard',sha256=sha(dst)));gc.collect()
    weights=[[tab[f'c{j+1}'].get(rid,0) for rid in ids] for j in range(10)]
    cfg=dict(candidate_id=17,form=name,batch_size=1,fusion='probability',norm=dict(mean=.492905,std=.293502),members=members,weights=weights,
        precision='FP16 autocast and FP16 sigmoid, study mean then probability fusion',frozen_before_test=True)
    save(M/'candidate.json',cfg);save(S/'source_provenance.json',provenance)
    for file in ['utils.py','model.py','requirements.txt']:shutil.copyfile(R/'submit/code'/file,C/file)
    for src,dst in [('gpt_e_predict_raw.py','predict.py'),('gpt_e_cost.py','cost.py')]:shutil.copyfile(R/'tests'/src,C/dst)
    shutil.copytree(E/'licenses',D/'licenses',dirs_exist_ok=True)
    total=sum(p.stat().st_size for p in D.rglob('*') if p.is_file() and '__pycache__' not in p.parts);assert total<=500000000,total
    sys.path.insert(0,str(C));spec=importlib.util.spec_from_file_location('f_predict',C/'predict.py');impl=importlib.util.module_from_spec(spec);spec.loader.exec_module(impl)
    cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320');data=Path.home()/'projects/cxr-data/extracted';z,original,y,historic=base_valid();preds={};labels={};controls={}
    def run(ds,item,root):
        guard();net=impl.load_member(root,item);sums=np.zeros((len(ds.study_list),10));counts=np.zeros(len(ds.study_list),int)
        for b in DataLoader(ds,batch_size=1,shuffle=False,num_workers=2):
            guard();gray=np.rint(b['image'][:,0].numpy()*255).astype(np.uint8);p=impl.infer_member(net,gray,item,cfg);ix=b['study_idx'].numpy();np.add.at(sums,ix,p);np.add.at(counts,ix,1)
        assert counts.sum()==len(ds) and (counts>0).all();del net;gc.collect();torch.cuda.empty_cache()
        print('INFER_DONE',ds.split if hasattr(ds,'split') else len(ds),item['id'],flush=True)
        return (sums/counts[:,None]).astype(np.float32).astype(float)
    for split in ['valid','test']:
        ds=CXRDataset(cache,split,load_label_map(data/'cxr_first'/(split+'.csv')),None,False,0.,1.);assert len(ds)==(1422 if split=='valid' else 2218)
        if split=='valid':
            assert np.array_equal(ds.study_list,z['study_ids'])
            assert np.array_equal(study_labels_from(ds),y),'Official valid label alignment failed'
        per={m['id']:run(ds,m,M) for m in members};preds[split]=impl.fuse([per[rid] for rid in ids],cfg);labels[split]=np.asarray(ds.study_list)
        if split=='valid':
            # All baseline members are independently recomputed on the same GPU/batch1.
            old_ids=sorted({r for ms in original.values() for r in ms})
            for rid in sorted(set(old_ids)|set(ids)):
                src=source(rid);item=dict(id=rid+'_original',file=src.name,kind='standard',sha256=sha(src));controls[rid]=run(ds,item,src.parent)
            baseline=np.column_stack([np.mean([controls[r][:,j] for r in original[f'c{j+1}']],axis=0) for j in range(10)])
            unquant=impl.fuse([controls[r] for r in ids],cfg)
            w02=next(r for r in ids if r.startswith('w02_'));qd=np.asarray(score(y,per[w02])['per_class'])-score(y,controls[w02])['per_class']
            qa=dict(macro_delta=float(qd.mean()),per_class_delta=qd.tolist(),max_abs_probability_delta=float(abs(per[w02]-controls[w02]).max()),calibration_data='none')
            save(S/'quantization_validation.json',qa)
            assert abs(qd.mean())<.001 and abs(qd).max()<.003,qa
            assert score(y,preds['valid'])['macro']>score(y,baseline)['macro'],'Export lost complete-ensemble gain'
            groups=np.load(O/'recovered_pool_valid.npz')['groups'];ci=interval([(y,groups,{'candidate':preds['valid'],'base':baseline})],'candidate','base')
            report=dict(candidate_id=17,form=name,status='VALID_COMPLETE_TEST_PENDING',device=torch.cuda.get_device_name(),
                baseline_same_device=score(y,baseline),candidate_same_device=score(y,preds['valid']),candidate_unquantized_same_device=score(y,unquant),
                delta_macro=score(y,preds['valid'])['macro']-score(y,baseline)['macro'],patient_bootstrap=ci,quantization=qa,
                total_deployment_bytes=total,online_status='not submitted',actual_T4='unmeasured',
                caveat='Historical table and c1 selected on repeatedly used official valid. Bootstrap is conditional, not selection-adjusted. No independent full-ensemble OOF and no online gain guarantee.')
            save(S/'manifest.json',report);np.savez_compressed(S/'same_device_valid.npz',study_ids=labels['valid'],y=y,baseline=baseline,candidate=preds['valid'],unquantized=unquant,**{'original_'+r:p for r,p in controls.items()},**{'packed_'+r:p for r,p in per.items()})
            print('VALID_COMPLETE',json.dumps(report),flush=True)
    old=list(csv.DictReader(open(R/'results/gpt_20261029_a/c1_candidates/k02_specialist/submission.csv',newline='')));assert len(old)==14140 and np.array_equal([old[i]['Study_id'] for i in range(0,len(old),10)],labels['test'])
    with (S/'submission.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\r\n');w.writerow(['Subject_id','Study_id','Predict_class','Probability'])
        for i,r in enumerate(old):w.writerow([r['Subject_id'],r['Study_id'],r['Predict_class'],format(preds['test'][i//10,i%10],'.6f')])
    assert (S/'submission.csv').read_bytes().count(b'\r\n')==14141
    np.savez_compressed(S/'predictions.npz',valid=preds['valid'],test=preds['test'],valid_ids=labels['valid'],test_ids=labels['test'])
    guard();subprocess.run([sys.executable,str(C/'predict.py'),'--data-root',str(data),'--model-dir',str(M),'--out',str(D/'submission_reproduced.csv'),'--expected-csv',str(S/'submission.csv')],check=True)
    report.update(status='PASS_RAW_REPRODUCTION_ONLINE_UNTESTED',sha256=sha(S/'submission.csv'),raw_reproduction=json.load(open(D/'submission_reproduced.reproduction.json')));save(S/'manifest.json',report)
    bench=E/'benchmark_inputs';assert len(list((bench/'images100').iterdir()))==100
    guard();subprocess.run([sys.executable,str(C/'cost.py'),'--images-dir',str(bench/'images100'),'--warmup-dir',str(bench/'warmup5'),'--model-dir',str(M),'--out',str(D/'latency_RTX5090.json')],check=True)
    report['latency']=json.load(open(D/'latency_RTX5090.json'));report['latency_cohort']='105 fixed local images; not official sample; RTX5090 not T4'
    report['files']=[dict(path=str(p.relative_to(D)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(D.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and 'timing_predictions' not in p.parts]
    save(S/'manifest.json',report);save(D/'manifest.json',report);print('CANDIDATE_READY',json.dumps(report),flush=True)

if __name__=='__main__':main()
