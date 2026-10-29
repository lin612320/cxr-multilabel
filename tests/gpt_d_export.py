"""Compact full-data Round D models, fixed candidate CSVs, raw reproduction."""
import os,sys,json,csv,shutil,subprocess,argparse,gc
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from gpt_d_fullnetwork import R,O,RID,sha,guard,predict,score
from gpt_d_detail import DetailModel,make_data,infer
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--family',choices=['fullnetwork','bn_reset','detail','detail_global_only'],required=True); ap.add_argument('--arms'); ap.add_argument('--forms',default='swap,blend20'); args=ap.parse_args(); assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available(); torch.set_num_threads(4); family=args.family; arms=['bce','auc'] if family not in ['detail','detail_global_only'] else ['low','raw']; cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); data=Path.home()/'projects/cxr-data/extracted'; V=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); TST=np.load(R/'results/batch_20261118_a/_probs/test_plain.npz'); K=np.load(R/'results/gpt_20261029_a/c1_candidates/k02/predictions.npz'); T=json.load(open(R/'results/gpt_20261029_a/c1_candidates/k02_specialist/per_class_members.json'))['per_class_members']; Y=np.load(R/'results/gpt_20261029_b/spatial/valid_meta.npz')['y']; old=list(csv.DictReader(open(R/'results/gpt_20261029_a/c1_candidates/k02_specialist/submission.csv',newline=''))); oldids=np.asarray([old[i]['Study_id'] for i in range(0,len(old),10)]); assert np.array_equal(oldids,TST['study_ids']); B=R/'results/gpt_20261029_b/deployment/model'
    for arm in (args.arms.split(',') if args.arms else arms):
        assert arm in arms
        guard(); src=O/family/'full/fold0'/arm; summ=json.load(open(src/'summary.json')); assert summ['train_images']==30344 and summ['train_studies']==18513; name='d_'+family+'_'+arm+'_full_20261029'; root=O/'deployment'/(family+'_'+arm); common=root/'common_model'; common.mkdir(parents=True,exist_ok=True); net=DetailModel() if family=='detail' else build_model('efficientnet_v2_s',10,False,320); ck=torch.load(src/'final.pth',map_location='cpu',weights_only=False); halfkeys={n+'.weight' for n,m in net.named_modules() if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))}; sd={k:(v.half() if k in halfkeys else v) for k,v in ck['model'].items()}; net.load_state_dict(sd,strict=True); dest=common/(name+'.pth'); torch.save(dict(model=sd,model_name='efficientnet_v2_s',kind='detail' if family=='detail' else 'standard',size=320,train_images=30344,source_sha256=sha(src/'final.pth')),dest); del ck,sd; net.cuda().eval(); preds={}
        for split,ref in [('valid',V),('test',TST)]:
            ds=CXRDataset(cache,split,load_label_map(data/('cxr_first/'+split+'.csv')),None,False,.492905,.293502); p=infer(net,make_data(ds,arm,False,.492905,.293502)) if family=='detail' else predict(net,ds); assert np.array_equal(np.asarray(ds.study_list),ref['study_ids']); assert len(ds)==(1422 if split=='valid' else 2218); preds[split]=p
        original=np.load(src/'predictions.npz')['probs']; err=float(abs(original-preds['valid']).max()); assert err<1e-6,err; del net; gc.collect(); torch.cuda.empty_cache(); np.savez_compressed(src/'deployment_predictions.npz',valid=preds['valid'],test=preds['test'],valid_ids=V['study_ids'],test_ids=TST['study_ids']); tab={c:[name if m==RID else m for m in ms] for c,ms in T.items()}
        for m in sorted(set(sum(tab.values(),[]))):
            if m==name: continue
            q=common/(m+'.pth')
            if not q.exists(): os.link(B/(m+'.pth'),q)
        for form in args.forms.split(','):
            assert form in ['swap','blend20']; blend=0. if form=='swap' else .2
            guard(); label=family+'_'+arm+('_swap' if blend==0 else '_blend20'); D=root/('swap' if blend==0 else 'blend20'); M=D/'model'; C=D/'code'; S=O/'candidates'/label; M.mkdir(parents=True,exist_ok=True); C.mkdir(exist_ok=True); S.mkdir(parents=True,exist_ok=True)
            for p in common.glob('*.pth'):
                if not (M/p.name).exists(): os.link(p,M/p.name)
            shutil.copyfile(B/'norm_stats.json',M/'norm_stats.json'); (M/'per_class_members.json').write_text(json.dumps(tab,indent=2)); cfg=dict(family=family,arm=arm,new_member=name,blend=blend); (M/'candidate.json').write_text(json.dumps(cfg,indent=2))
            for n in ['utils.py','model.py','requirements.txt']: shutil.copyfile(R/'submit/code'/n,C/n)
            shutil.copyfile(R/'tests/gpt_d_predict_raw.py',C/'predict.py'); total=sum(p.stat().st_size for p in M.iterdir() if p.is_file()); assert total<=500000000,total; fused={}
            for split,Z in [('valid',V),('test',TST)]:
                members={m:(preds[split] if m==name else K[split] if m.startswith('k02_') else Z[m+'__probs']).astype(float) for m in set(sum(tab.values(),[]))}; base=np.column_stack([np.mean([members[m][:,j] for m in tab['c'+str(j+1)]],axis=0) for j in range(10)]); fused[split]=(1-blend)*base+blend*preds[split].astype(float)
            with (S/'submission.csv').open('w',newline='') as f:
                w=csv.writer(f,lineterminator='\r\n'); w.writerow(['Subject_id','Study_id','Predict_class','Probability'])
                for i,r in enumerate(old): w.writerow([r['Subject_id'],r['Study_id'],r['Predict_class'],format(fused['test'][i//10,i%10],'.6f')])
            raw=(S/'submission.csv').read_bytes(); assert raw.count(b'\r\n')==14141; report=dict(candidate=label,config=cfg,status='cached verified; raw pending',online_status='not submitted',train_images=30344,valid=score(Y,fused['valid']),compact_valid_max_abs=err,sha256=sha(S/'submission.csv'),total_model_bytes=total,actual_T4_latency='unmeasured',source_checkpoint_sha256=sha(src/'final.pth'),model_files=[dict(name=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(M.iterdir())]); (S/'manifest.json').write_text(json.dumps(report,indent=2)); (D/'manifest.json').write_text(json.dumps(report,indent=2))
            subprocess.run([sys.executable,str(C/'predict.py'),'--data-root',str(data),'--model-dir',str(M),'--out',str(D/'submission_reproduced.csv'),'--expected-csv',str(S/'submission.csv')],check=True); report['raw_reproduction']=json.load(open(D/'submission_reproduced.reproduction.json')); report['status']='PASS cached and full raw test reproduction; online untested'; (S/'manifest.json').write_text(json.dumps(report,indent=2)); (D/'manifest.json').write_text(json.dumps(report,indent=2)); print('D_CANDIDATE_DONE',label,report['valid'],report['raw_reproduction'],flush=True)
if __name__=='__main__': main()
