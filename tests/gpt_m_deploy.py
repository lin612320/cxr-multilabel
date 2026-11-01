"""Validate two frozen global ensembles, then release only with a SHA-bound review."""
import argparse,csv,gc,importlib.util,json,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from gpt_m_resolution import R,O,H,guard,aggregate,fuse,predict
from gpt_h_evaluate import sha,score,bootstrap
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model,_load_ckpt

def save(p,v):p.write_text(json.dumps(v,indent=2))
def quantize(state):
    out={};scales={}
    for key,w in state.items():
        if w.is_floating_point() and w.ndim>=2:
            s=w.float().flatten(1).abs().amax(1).clamp_min(1e-12)/127
            out[key]=(w.float()/s.reshape([len(s)]+[1]*(w.ndim-1))).round().clamp(-127,127).to(torch.int8);scales[key]=s
        else:out[key]=w.clone()
    return out,scales
def dequantize(state,scales):
    return {k:v.float()*scales[k].reshape([len(scales[k])]+[1]*(v.ndim-1)) if k in scales else v for k,v in state.items()}
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def runtime(root):
    sys.path.insert(0,str(root/'code'));return module(root/'code/predict.py','predict')
def report_oof(y,b,p,fold,groups):
    x=score(y,p,fold,groups);z=score(y,b,fold,groups);x['delta']=x['mean_fold_macro']-z['mean_fold_macro'];x['fold_deltas']=[a['macro']-bb['macro'] for a,bb in zip(x['folds'],z['folds'])];x['equal_patient_delta']=x['equal_patient_pooled_macro']-z['equal_patient_pooled_macro'];x['bootstrap']=bootstrap(y,b,p,fold,groups,500);return x
def raw_set(impl,split):
    data=Path.home()/'projects/cxr-data/extracted/cxr_first';rows=impl.read_meta_csv(data/f'{split}.csv');index=impl.index_images(data/split);by={};subjects={}
    for r in rows:
        s=r['Study_id'];d=r['Dicom_id'];assert d in index
        assert s not in subjects or subjects[s]==r['Subject_id'];subjects[s]=r['Subject_id'];by.setdefault(s,[]).append(d)
    ids=sorted(by);paths=[];si=[]
    for i,s in enumerate(ids):
        assert len(by[s])==len(set(by[s]));paths.extend(index[d] for d in sorted(by[s]));si.extend([i]*len(by[s]))
    gray=np.stack([impl.preprocess(p) for p in paths]);return ids,np.array([subjects[s] for s in ids]),gray,np.array(si)
@torch.no_grad()
def infer_all(impl,root,cfg,gray,si,n):
    nets=[impl.load_member(root/'model',item) for item in cfg['members']];chunks=[[] for _ in nets]
    for i in range(len(gray)):
        guard()
        for bucket,p in zip(chunks,impl.infer_shared(nets,gray[i:i+1],cfg)):bucket.append(p)
    out={m['id']:aggregate(np.concatenate(p),si,n).astype(float) for m,p in zip(cfg['members'],chunks)}
    del nets;gc.collect();torch.cuda.empty_cache();return out
def candidate_cfg(tag,names,root):
    return dict(candidate_id=18 if tag=='seven_global_int8' else 19,form=tag,batch_size=1,fusion='probability',norm=dict(mean=.492905,std=.293502),members=[dict(id=n,file=n+'.pth',kind='standard',sha256=sha(root/'model'/(n+'.pth'))) for n in names],weights=[[1/len(names)]*len(names) for _ in range(10)],frozen_before_test=True)

@torch.no_grad()
def validate():
    torch.set_num_threads(4);guard();D=O/'deploy';D.mkdir();src=O/'resolution';m3=json.load(open(O/'global/summary.json'));assert all(v['strong_gate'] for v in m3['candidates'].values())
    z=np.load(O/'global/full_fusion_oof.npz');ids=z['study_ids'];y=z['y'];fold=z['fold'];groups=z['groups'];ix={s:i for i,s in enumerate(ids)};table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members'];names=sorted({n for v in table.values() for n in v});w=next(n for n in names if n.startswith('w02_'));ms={};sources=[]
    for n in names:
        pp=np.empty(y.shape,np.float32)
        for f in range(3):
            p=src/f'fold{f}'/n.split('_')[0]/'heldout_320.npz';rr=json.load(open(p.parent/'complete.json'));assert sha(p)==rr['prediction_320_sha256'] and rr['patient_overlap']==0
            a=np.load(p);ind=np.array([ix[s] for s in a['study_ids']]);assert (fold[ind]==f).all() and np.array_equal(y[ind],a['y']);pp[ind]=a['probs']
        ms[n]=pp
    np.testing.assert_array_equal(fuse(ms,table),z['baseline'])
    q=np.empty(y.shape,np.float32);cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320');labels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/train.csv')
    for f in range(3):
        guard();d=H/f'baseline/fold{f}/w02';rec=json.load(open(d/'complete.json'));assert sha(R/rec['checkpoint'])==rec['checkpoint_sha256'];cfg=json.load(open(R/rec['path']));a=np.load(d/'heldout.npz');ck=torch.load(R/rec['checkpoint'],map_location='cpu',weights_only=False)
        state,scales=quantize(ck['model']);net=build_model(cfg['model'],10,False,size=320);_load_ckpt(net,dequantize(state,scales));net.cuda().eval();ds=CXRDataset(cache,'train',labels,a['study_ids'],False,cfg['norm_mean'],cfg['norm_std']);assert np.array_equal(ds.study_list,a['study_ids'])
        pred=predict(net,ds,int(cfg['batch_size']));q[np.array([ix[s] for s in ds.study_list])]=pred;sources.append(dict(fold=f,checkpoint_sha256=rec['checkpoint_sha256'],config_sha256=sha(R/rec['path'])));del net,ck,state,scales;gc.collect();torch.cuda.empty_cache();print('QUANT_OOF_FOLD_COMPLETE',f,flush=True)
    qm=dict(ms);qm[w]=q;qt=m3['candidates']['seven_global']['table'];qp=fuse(qm,qt);qr=report_oof(y,z['baseline'],qp,fold,groups);qr['quantization_delta_vs_unquantized']=qr['mean_fold_macro']-m3['candidates']['seven_global']['mean_fold_macro'];qr['source_records']=sources
    save(D/'quantization_oof.json',qr);np.savez_compressed(D/'quantization_oof.npz',study_ids=ids,y=y,fold=fold,groups=groups,baseline=z['baseline'],candidate=qp)
    assert qr['delta']>=.001 and min(qr['fold_deltas'])>0 and qr['bootstrap']['mean_fold_macro_ci95'][0]>0 and qr['equal_patient_delta']>=0,qr
    assert abs(qr['quantization_delta_vs_unquantized'])<.0005,qr
    print('QUANT_FULL_FUSION_PASS',qr['delta'],qr['quantization_delta_vs_unquantized'],flush=True)
    pool=O/'legacy_audit/compact_pool';audit=json.load(open(O/'legacy_audit/summary.json'));runtime_source=R/'results/gpt_20261030_f/deployment/17_pool20_c1_fast';triplet=sorted(m3['candidates']['three_families']['table']['c1']);configs={};roots={};provenance={}
    for tag,nn in [('seven_global_int8',names),('three_families',triplet)]:
        root=D/tag;(root/'model').mkdir(parents=True);shutil.copytree(runtime_source/'code',root/'code',ignore=shutil.ignore_patterns('__pycache__'));shutil.copytree(runtime_source/'licenses',root/'licenses');roots[tag]=root
        for n in nn:
            target=root/'model'/(n+'.pth');s=pool/(n+'.pth');assert sha(s)==audit['models'][n]['exported_sha256']
            if tag=='seven_global_int8' and n==w:
                origin=R/'submit/model'/(n+'.pth');ck=torch.load(origin,map_location='cpu',weights_only=False);state,scales=quantize(ck['model']);torch.save(dict(model=state,model_name=ck.get('model_name') or ck['config']['model'],quant_scales=scales,source_sha256=sha(origin)),target);del ck,state,scales
            else:shutil.copy2(s,target)
            provenance[n]=audit['models'][n]
        cfg=candidate_cfg(tag,nn,root);save(root/'model/candidate.json',cfg);configs[tag]=cfg;size=sum(p.stat().st_size for base in ('code','model','licenses') for p in (root/base).rglob('*') if p.is_file() and '__pycache__' not in p.parts);assert size<500000000;save(root/'size.json',dict(loaded_model_and_code_license_bytes=size))
    # Same GPU, exact delivery runtime. Raw valid includes every all-negative study.
    impl=runtime(roots['seven_global_int8']);torch.set_num_threads(1);vid,vg,gray,si=raw_set(impl,'valid');assert len(vid)==859 and len(gray)==1422 and len(set(vg))==228
    yy=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv');assert set(vid)==set(yy);vy=np.stack([yy[s] for s in vid]);per=infer_all(impl,roots['seven_global_int8'],configs['seven_global_int8'],gray,si,len(vid))
    # Quantized w02 in seven, original compact w02 in three and the original baseline.
    c3=configs['three_families'];witem=next(m for m in c3['members'] if m['id']==w);net=impl.load_member(roots['three_families']/'model',witem);chunks=[]
    for i in range(len(gray)):
        guard();chunks.append(impl.infer_shared([net],gray[i:i+1],c3)[0])
    wp=aggregate(np.concatenate(chunks),si,len(vid)).astype(float);del net;gc.collect();torch.cuda.empty_cache();original=dict(per);original[w]=wp
    base=fuse(original,table).astype(float);unquant=fuse(original,qt).astype(float)
    from gpt_m_valid_metrics import evaluate
    reports={}
    for tag,cfg in configs.items():
        cur=per if tag=='seven_global_int8' else original;p=impl.fuse([cur[n['id']] for n in cfg['members']],cfg);v=evaluate(vy,base,p,vg);v.update(tag=tag,device=torch.cuda.get_device_name(),model_bytes=json.load(open(roots[tag]/'size.json')),oof=qr if tag=='seven_global_int8' else m3['candidates']['three_families'],m3_summary_sha256=sha(O/'global/summary.json'),actual_T4='unmeasured',csv_created=False)
        if tag=='seven_global_int8':v['official_valid_quantization_delta']=float(np.mean(__import__('sklearn').metrics.roc_auc_score(vy,p,average=None)-__import__('sklearn').metrics.roc_auc_score(vy,unquant,average=None)))
        reports[tag]=v;save(roots[tag]/'validation.json',v);np.savez_compressed(roots[tag]/'valid.npz',study_ids=vid,groups=vg,y=vy,baseline=base,candidate=p);print('RAW_VALID_FULL_FUSION',tag,v['baseline_macro'],v['candidate_macro'],v['delta'],flush=True)
    save(D/'VALIDATION_COMPLETE.json',dict(reports=reports,job=os.environ['SLURM_JOB_ID'],source_provenance=provenance,code_sha256=sha(Path(__file__)),no_csv=True))

@torch.no_grad()
def release():
    D=O/'deploy';review=json.load(open(O/'RELEASE_REVIEW.json'));assert review['validation_sha256']==sha(D/'VALIDATION_COMPLETE.json');assert review['candidates']==['half_global_int8','seven_global_int8'];assert review['shrink_sha256']==sha(O/'shrink/summary.json');guard()
    for tag in review['candidates']:
        root=D/tag;assert not (root/'submission.csv').exists();impl=runtime(root);torch.set_num_threads(1);cfg=json.load(open(root/'model/candidate.json'));ids,groups,gray,si=raw_set(impl,'test');assert len(ids)==1414 and len(gray)==2218
        per=infer_all(impl,root,cfg,gray,si,len(ids));p=impl.fuse([per[n['id']] for n in cfg['members']],cfg)
        with (root/'submission.csv').open('w',newline='') as f:
            wr=csv.writer(f,lineterminator='\r\n');wr.writerow(['Subject_id','Study_id','Predict_class','Probability']);wr.writerows([groups[i],s,c+1,format(p[i,c],'.6f')] for i,s in enumerate(ids) for c in range(10))
        guard();subprocess.run([sys.executable,str(root/'code/predict.py'),'--data-root',str(Path.home()/'projects/cxr-data/extracted'),'--model-dir',str(root/'model'),'--out',str(root/'submission_reproduced.csv'),'--expected-csv',str(root/'submission.csv')],check=True)
        rr=json.load(open(root/'submission_reproduced.reproduction.json'));assert rr['byte_identical'] and rr['sha256']==sha(root/'submission.csv')
        bench=R/'results/gpt_20261030_e/benchmark_inputs';guard();subprocess.run([sys.executable,str(root/'code/cost.py'),'--images-dir',str(bench/'images100'),'--warmup-dir',str(bench/'warmup5'),'--model-dir',str(root/'model'),'--out',str(root/'latency.json')],check=True)
        report=json.load(open(root/'validation.json'));report.update(csv_created=True,sha256=sha(root/'submission.csv'),raw_reproduction=rr,latency=json.load(open(root/'latency.json')),status='VERIFIED_EXPLORATORY_CANDIDATE_ONLINE_UNTESTED',files=[dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=sha(p)) for base in ('code','model','licenses') for p in (root/base).rglob('*') if p.is_file() and '__pycache__' not in p.parts]);save(root/'manifest.json',report);print('RELEASED',tag,report['sha256'],flush=True)
    save(D/'RELEASE_COMPLETE.json',dict(candidates=review['candidates'],job=os.environ['SLURM_JOB_ID'],review_sha256=sha(O/'RELEASE_REVIEW.json')))
if __name__=='__main__':
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    ap=argparse.ArgumentParser();ap.add_argument('--release',action='store_true');a=ap.parse_args()
    release() if a.release else validate()


