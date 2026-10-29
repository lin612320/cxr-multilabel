"""Frozen spatial+OOF context candidate; only c8 differs from round B candidate9."""
import os,sys,json,csv,hashlib,shutil
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from gpt_probability_refiner import combine_c8,RID
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_c'; S=O/'candidates/c1_k02_spatial_context'; S.mkdir(parents=True,exist_ok=True)
head=json.load(open(O/'oof/tree_head.json')); head['kind']='tree'; (S/'refiner.json').write_text(json.dumps(head)); T=json.load(open(R/'results/gpt_20261029_a/c1_candidates/k02_specialist/per_class_members.json'))['per_class_members']; (S/'per_class_members.json').write_text(json.dumps(T,indent=2))
Z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); TEST=np.load(R/'results/batch_20261118_a/_probs/test_plain.npz'); K=np.load(R/'results/gpt_20261029_a/c1_candidates/k02/predictions.npz'); SP=np.load(R/'results/gpt_20261029_b/spatial_candidates/predictions.npz'); Y=np.load(R/'results/gpt_20261029_b/spatial/valid_meta.npz')['y']
def fuse(z,k,sp):
    assert np.array_equal(sp[:,0],z[RID+'__probs'][:,7]); members={m:(k if m.startswith('k02_') else z[m+'__probs']).astype(float) for m in set(sum(T.values(),[]))}; members[RID][:,7]=combine_c8(members[RID],sp[:,1],head); return np.column_stack([np.mean([members[m][:,j] for m in T['c'+str(j+1)]],axis=0) for j in range(10)])
assert np.array_equal(SP['valid_ids'],Z['study_ids']); assert np.array_equal(SP['test_ids'],TEST['study_ids']); pv=fuse(Z,K['valid'],SP['valid']); pt=fuse(TEST,K['test'],SP['test']); assert pt.shape==(1414,10)
source=R/'results/gpt_20261029_b/spatial_candidates/c1_k02_plus_c8_spatial/submission.csv'; old=list(csv.DictReader(source.open(newline=''))); assert len(old)==14140; assert np.array_equal(np.array([old[i]['Study_id'] for i in range(0,len(old),10)]),TEST['study_ids'])
with (S/'submission.csv').open('w',newline='') as fh:
    w=csv.writer(fh,lineterminator='\r\n'); w.writerow(['Subject_id','Study_id','Predict_class','Probability'])
    for i,r in enumerate(old):
        j=i%10; assert r['Predict_class']==str(j+1); value=format(pt[i//10,j],'.6f')
        if j!=7: assert value==r['Probability']
        w.writerow([r['Subject_id'],r['Study_id'],r['Predict_class'],value])
raw=(S/'submission.csv').read_bytes(); assert len(raw)==538781 and raw.count(b'\r\n')==14141 and raw.count(b'\n')==14141
DEP=O/'deployment_spatial_context'; M=DEP/'model'; C=DEP/'code'; M.mkdir(parents=True,exist_ok=True); C.mkdir(exist_ok=True); B=R/'results/gpt_20261029_b/deployment/model'; oldmanifest=json.load(open(B.parent/'manifest.json')); hashes={r['member']+'.pth':r['sha256'] for r in oldmanifest['files']}
for p in B.glob('*.pth'):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.name]; q=M/p.name
    if not q.exists(): os.link(p,q)
    assert hashlib.sha256(q.read_bytes()).hexdigest()==hashes[p.name]
for n in ['norm_stats.json','spatial_head.npz']: shutil.copyfile(B/n,M/n)
for n in ['per_class_members.json','refiner.json']: shutil.copyfile(S/n,M/n)
for n in ['utils.py','model.py','predict.py','requirements.txt']: shutil.copyfile(R/'submit/code'/n,C/n)
for n in ['gpt_predict_spatial_raw.py','gpt_probability_refiner.py','gpt_predict_spatial_context_raw.py']: shutil.copyfile(R/'tests'/n,C/n)
shutil.copyfile(C/'predict.py',C/'predict_base.py')
(C/'predict.py').write_text("from gpt_predict_spatial_context_raw import main\nif __name__ == '__main__': main()\n")
for ref in C.glob('gpt_predict*_raw.py'):
    ref.write_text(ref.read_text().replace('import predict as base_predict','import predict_base as base_predict'))
size=sum(p.stat().st_size for p in M.iterdir() if p.is_file()); assert size<=500000000,size
report=dict(name='c1_k02_spatial_context',status='cached candidate verified; raw reproduction pending',sha256=hashlib.sha256(raw).hexdigest(),head_sha256=hashlib.sha256((S/'refiner.json').read_bytes()).hexdigest(),bytes=len(raw),rows=14140,studies=1414,changed_vs_candidate9=[8],valid_macro=float(roc_auc_score(Y,pv)),valid_c1=float(roc_auc_score(Y[:,0],pv[:,0])),valid_c8=float(roc_auc_score(Y[:,7],pv[:,7])),total_model_bytes=size,actual_T4_latency='unmeasured',online_status='not submitted',model_files=[dict(name=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(M.iterdir()) if p.is_file()])
np.savez_compressed(S/'predictions.npz',valid=pv,test=pt,valid_ids=Z['study_ids'],test_ids=TEST['study_ids']); (S/'manifest.json').write_text(json.dumps(report,indent=2)); (DEP/'manifest.json').write_text(json.dumps(report,indent=2)); print('SPATIAL_CONTEXT_EXPORTED',report,flush=True)
