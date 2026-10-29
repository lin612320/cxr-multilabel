"""Export frozen OOF head candidate and size-bounded raw-inference package."""
import sys,os,json,csv,hashlib,shutil,argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from gpt_probability_refiner import refine_c8,RID
R=Path(__file__).resolve().parents[1]; ap=argparse.ArgumentParser(); ap.add_argument('--kind',choices=['graph','tree'],required=True); args=ap.parse_args(); O=R/'results/gpt_20261029_c'; src=O/'oof'; S=O/'candidates'/('c1_k02_oof_'+args.kind); S.mkdir(parents=True,exist_ok=True)
if args.kind=='graph':
    a=np.load(src/'graph_head.npz'); head=dict(kind='graph',A=a['A'].tolist(),alpha=float(a['alpha'])); valid_reference=a['valid_refined'][:,7]
else:
    head=json.load(open(src/'tree_head.json')); head['kind']='tree'; valid_reference=np.load(src/'tree_predictions.npz')['valid_prob']
(S/'refiner.json').write_text(json.dumps(head)); headsha=hashlib.sha256((S/'refiner.json').read_bytes()).hexdigest()
T=json.load(open(R/'results/gpt_20261029_a/c1_candidates/k02_specialist/per_class_members.json'))['per_class_members']; (S/'per_class_members.json').write_text(json.dumps(T,indent=2)); K=np.load(R/'results/gpt_20261029_a/c1_candidates/k02/predictions.npz'); Z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); Y=np.load(R/'results/gpt_20261029_b/spatial/valid_meta.npz')['y']
def fuse(z,k):
    members={m:(k if m.startswith('k02_') else z[m+'__probs']).astype(np.float64) for m in set(sum(T.values(),[]))}; original=members[RID].copy(); members[RID][:,7]=refine_c8(original,head); return np.column_stack([np.mean([members[m][:,j] for m in T['c'+str(j+1)]],axis=0) for j in range(10)])
err=float(abs(refine_c8(Z[RID+'__probs'],head)-valid_reference).max()); assert err<2e-12,err
pv=fuse(Z,K['valid']); TEST=np.load(R/'results/batch_20261118_a/_probs/test_plain.npz'); pt=fuse(TEST,K['test']); assert pt.shape==(1414,10)
old=list(csv.DictReader((R/'results/gpt_20261029_a/c1_candidates/k02_specialist/submission.csv').open(newline=''))); study_ids=[old[i]['Study_id'] for i in range(0,len(old),10)]; assert np.array_equal(np.asarray(study_ids),TEST['study_ids']); assert len(old)==14140
with (S/'submission.csv').open('w',newline='') as fh:
    w=csv.writer(fh,lineterminator='\r\n'); w.writerow(['Subject_id','Study_id','Predict_class','Probability'])
    for i,r in enumerate(old):
        j=i%10; assert r['Predict_class']==str(j+1); value=format(pt[i//10,j],'.6f')
        if j!=7: assert value==r['Probability'],(i,value,r['Probability'])
        w.writerow([r['Subject_id'],r['Study_id'],r['Predict_class'],value])
raw=(S/'submission.csv').read_bytes(); assert raw.count(b'\r\n')==14141 and raw.count(b'\n')==14141
D=O/('deployment_'+args.kind); M=D/'model'; C=D/'code'; M.mkdir(parents=True,exist_ok=True); C.mkdir(exist_ok=True); B=R/'results/gpt_20261029_b/deployment/model'
for p in B.glob('*.pth'):
    q=M/p.name
    if not q.exists(): os.link(p,q)
    assert hashlib.sha256(q.read_bytes()).digest()==hashlib.sha256(p.read_bytes()).digest()
shutil.copyfile(B/'norm_stats.json',M/'norm_stats.json'); shutil.copyfile(S/'per_class_members.json',M/'per_class_members.json'); shutil.copyfile(S/'refiner.json',M/'refiner.json')
for n in ['utils.py','model.py','predict.py','requirements.txt']: shutil.copyfile(R/'submit/code'/n,C/n)
for n in ['gpt_probability_refiner.py','gpt_predict_refined_raw.py']: shutil.copyfile(R/'tests'/n,C/n)
shutil.copyfile(C/'predict.py',C/'predict_base.py')
(C/'predict.py').write_text("from gpt_predict_refined_raw import main\nif __name__ == '__main__': main()\n")
for ref in C.glob('gpt_predict*_raw.py'):
    ref.write_text(ref.read_text().replace('import predict as base_predict','import predict_base as base_predict'))
size=sum(p.stat().st_size for p in M.iterdir() if p.is_file()); assert size<=500000000,size
report=dict(kind=args.kind,status='cached candidate verified; raw reproduction pending',sha256=hashlib.sha256(raw).hexdigest(),head_sha256=headsha,rows=14140,studies=1414,bytes=len(raw),valid_macro=float(roc_auc_score(Y,pv)),valid_c1=float(roc_auc_score(Y[:,0],pv[:,0])),valid_c8=float(roc_auc_score(Y[:,7],pv[:,7])),refiner_reproduction_max_abs=err,total_model_bytes=size,actual_T4_latency='unmeasured',online_status='not submitted',model_files=[dict(name=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(M.iterdir()) if p.is_file()])
(S/'manifest.json').write_text(json.dumps(report,indent=2)); (D/'manifest.json').write_text(json.dumps(report,indent=2)); print('OOF_CANDIDATE_EXPORTED',report,flush=True)
