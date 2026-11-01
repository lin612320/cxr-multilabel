"""Freeze a selected fixed ensemble, validate at batch=1, export and reproduce raw CSV."""
import os,sys,json,csv,shutil,argparse,hashlib,subprocess,importlib.util,gc,time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'; sys.path.insert(0,str(R))
from src.dataset import CXRCache,CXRDataset,load_label_map
RID='i05_efficientnetv2s_full_e6_grouped_hflip_s7'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def guard():
    if time.time()>=datetime.fromisoformat('2026-10-30T11:40:00+08:00').timestamp(): raise RuntimeError('COMPUTE_DEADLINE_REACHED')
@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--form',choices=['eff_dino','eff_siglip','triple','eff_short','triple_short','eff_sam','integrate_dino','integrate_short','integrate_sam'],required=True); ap.add_argument('--candidate-id',type=int,required=True); a=ap.parse_args(); assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available(); torch.set_num_threads(4); guard(); label=str(a.candidate_id)+'_'+a.form; D=O/'deployment'/label; M=D/'model'; C=D/'code'; S=O/'candidates'/label; M.mkdir(parents=True,exist_ok=True); C.mkdir(exist_ok=True); S.mkdir(parents=True,exist_ok=True); assert not (S/'manifest.json').exists(),'Use a new identifier or explicit reviewed repair, never overwrite an existing candidate.'
    selected={'eff_dino':['eff','dino'],'eff_siglip':['eff','siglip'],'triple':['eff','dino','siglip'],'eff_short':['eff','short'],'triple_short':['eff','short','siglip'],'eff_sam':['eff','sam'],'integrate_dino':[],'integrate_short':[],'integrate_sam':[]}[a.form]; sources={'eff':R/'results/gpt_20261029_b/deployment/model'/(RID+'.pth'),'dino':O/'production/initial/full/fold0/model.pth','siglip':O/'production/siglip/full/fold0/model.pth','short':O/'production/short/full/fold0/model.pth','sam':O/'production/sam/full/fold0/model.pth'}; members=[]
    integration=a.form.startswith('integrate_')
    if integration:
        import gpt_e_integration as integrate
        selected,sources=integrate.prepare(a.form.split('_',1)[1])
    weights=integrate.weights(selected) if integration else np.full((10,len(selected)),1/len(selected))
    quant_check=None
    for name in selected:
        dest=M/(name+'.pth'); assert sources[name].is_file()
        if not dest.exists(): os.link(sources[name],dest)
        assert sha(dest)==sha(sources[name]); members.append(dict(id=name,file=dest.name,kind='standard' if name in ['eff','g04','k01','k04','m02','t02'] else 'dino' if name in ['short','sam'] else name,sha256=sha(dest),source=str(sources[name]),full_training_images=30344))
    cfg=dict(candidate_id=a.candidate_id,form=a.form,batch_size=1,fusion='probability',norm=dict(mean=.492905,std=.293502),members=members,weights=weights.tolist(),precision='FP16 autocast. Legacy CNN sigmoid FP16; DINO/SigLIP sigmoid FP32. Fixed batch1 in both predict.py and cost.py.'); (M/'candidate.json').write_text(json.dumps(cfg,indent=2))
    for name in ['utils.py','model.py','requirements.txt']: shutil.copyfile(R/'submit/code'/name,C/name)
    for src,dst in [('gpt_e_predict_raw.py','predict.py'),('gpt_e_cost.py','cost.py'),('gpt_e_dino_portable.py','gpt_e_dino_portable.py'),('gpt_e_siglip_portable.py','gpt_e_siglip_portable.py')]: shutil.copyfile(R/'tests'/src,C/dst)
    shutil.copytree(O/'licenses',D/'licenses',dirs_exist_ok=True); total=sum(p.stat().st_size for p in D.rglob('*') if p.is_file() and '__pycache__' not in p.parts); assert total<=500000000,total
    sys.path.insert(0,str(C)); spec=importlib.util.spec_from_file_location('e_candidate_predict',C/'predict.py'); impl=importlib.util.module_from_spec(spec); spec.loader.exec_module(impl); cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); data=Path.home()/'projects/cxr-data/extracted'; V=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); T=np.load(R/'results/batch_20261118_a/_probs/test_plain.npz'); preds={}; labels={}
    for split,ref in [('valid',V),('test',T)]:
        ds=CXRDataset(cache,split,load_label_map(data/'cxr_first'/(split+'.csv')),None,False,0.,1.); assert np.array_equal(ds.study_list,ref['study_ids']); assert len(ds)==(1422 if split=='valid' else 2218); per=[]
        for item in members:
            guard(); net=impl.load_member(M,item); sums=np.zeros((len(ds.study_list),10)); counts=np.zeros(len(ds.study_list),int)
            for b in DataLoader(ds,batch_size=1,shuffle=False,num_workers=2):
                guard(); gray=np.rint(b['image'][:,0].numpy()*255).astype(np.uint8); p=impl.infer_member(net,gray,item,cfg); ix=b['study_idx'].numpy(); np.add.at(sums,ix,p); np.add.at(counts,ix,1)
            assert counts.sum()==len(ds) and (counts>0).all(); per.append((sums/counts[:,None]).astype(np.float32).astype(float)); del net; gc.collect(); torch.cuda.empty_cache(); print('CACHE_MEMBER',label,split,item['id'],flush=True)
            if integration and split=='valid' and item['id']=='k01': quant_check=integrate.quant_audit(impl,ds,per[-1],cfg,guard)
        preds[split]=impl.fuse(per,cfg); labels[split]=np.asarray(ds.study_list)
    old=list(csv.DictReader(open(R/'results/gpt_20261029_a/c1_candidates/k02_specialist/submission.csv',newline=''))); assert np.array_equal([old[i]['Study_id'] for i in range(0,len(old),10)],labels['test']); assert len(old)==14140
    with (S/'submission.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\r\n'); w.writerow(['Subject_id','Study_id','Predict_class','Probability'])
        for i,r in enumerate(old): w.writerow([r['Subject_id'],r['Study_id'],r['Predict_class'],format(preds['test'][i//10,i%10],'.6f')])
    raw=(S/'submission.csv').read_bytes(); assert raw.count(b'\r\n')==14141; y=np.load(O/'foundation_valid.npz')['y']; stats=dict(macro=float(roc_auc_score(y,preds['valid'])),per_class=roc_auc_score(y,preds['valid'],average=None).tolist()); np.savez_compressed(S/'predictions.npz',valid=preds['valid'],test=preds['test'],valid_ids=labels['valid'],test_ids=labels['test']); report=dict(candidate_id=a.candidate_id,form=a.form,status='CACHE_COMPLETE_RAW_PENDING',online_status='not submitted',full_training_images=30344,valid_batch1=stats,total_deployment_bytes=total,sha256=sha(S/'submission.csv'),files=[dict(path=str(p.relative_to(D)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(D.rglob('*')) if p.is_file() and '__pycache__' not in p.parts],precision=cfg['precision'],actual_T4='unmeasured; platform inventory has A100/RTX5090 only',OOF_evidence='foundation_comparison.json, FP16 batch32; final export separately recomputed batch1'); (S/'manifest.json').write_text(json.dumps(report,indent=2))
    report['integration_note']='Fixed old table w02 replaced by new encoder; c8=.8 old mean+.2 new encoder. Whole seven-member OOF unavailable. k01 storage quantization separately controlled.' if integration else 'Fixed equal-probability fusion'; report['quantization_validation']=quant_check; reference=integrate.reference(selected,V) if integration else np.load(O/'foundation_valid.npz')[a.form]; report['batch32_to_batch1_valid_max_abs']=float(abs(preds['valid']-reference).max()); report['batch32_to_batch1_valid_macro_delta']=stats['macro']-float(roc_auc_score(y,reference))
    guard(); subprocess.run([sys.executable,str(C/'predict.py'),'--data-root',str(data),'--model-dir',str(M),'--out',str(D/'submission_reproduced.csv'),'--expected-csv',str(S/'submission.csv')],check=True); report['raw_reproduction']=json.load(open(D/'submission_reproduced.reproduction.json')); report['status']='PASS_RAW_REPRODUCTION_ONLINE_UNTESTED'; (S/'manifest.json').write_text(json.dumps(report,indent=2)); (D/'manifest.json').write_text(json.dumps(report,indent=2))
    meta,imgdir=impl.locate_layouts(data); index=impl.index_images(imgdir); rows=impl.read_meta_csv(meta); files=sorted({str(index[r['Dicom_id']]) for r in rows})[:105]; assert len(files)==105; bench=O/'benchmark_inputs'
    for i,path in enumerate(files):
        folder=bench/('warmup5' if i<5 else 'images100'); folder.mkdir(parents=True,exist_ok=True); dst=folder/Path(path).name
        if not dst.exists(): dst.symlink_to(path)
    guard(); subprocess.run([sys.executable,str(C/'cost.py'),'--images-dir',str(bench/'images100'),'--warmup-dir',str(bench/'warmup5'),'--model-dir',str(M),'--out',str(D/'latency_A100.json')],check=True); report['latency']=json.load(open(D/'latency_A100.json')); report['latency_cohort']='deterministic 105 local images, not the official timing sample'; (S/'manifest.json').write_text(json.dumps(report,indent=2)); (D/'manifest.json').write_text(json.dumps(report,indent=2)); print('CANDIDATE_READY',json.dumps(report),flush=True)
if __name__=='__main__': main()
