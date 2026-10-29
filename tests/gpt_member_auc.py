"""Study-level member diagnostics; no backbone training."""
import csv,json,hashlib,os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import numpy as np
from sklearn.metrics import roc_auc_score
out=Path('results/gpt_20261029_a'); out.mkdir(parents=True,exist_ok=True)
npz=Path('results/batch_20261125_a/_probs_all/valid_all20.npz')
label_file=Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv'
table_file=Path('ops/perclass_w02.json')
z=np.load(npz,allow_pickle=False); ids=z['study_ids'].astype(str)
assert len(ids)==len(set(ids))==859
labels={}; subjects={}
for row in csv.DictReader(label_file.open()):
    s=row['Study_id']; labels.setdefault(s,np.zeros(10,dtype=int))
    assert s not in subjects or subjects[s]==row['Subject_id']
    subjects[s]=row['Subject_id']
    for token in row['Predict_class'].split(';'):
        if token.strip():
            c=int(token); assert 1<=c<=10; labels[s][c-1]=1
assert set(ids)==set(labels)
y=np.array([labels[s] for s in ids])
all_members=sorted(k[:-7] for k in z.files if k.endswith('__probs'))
excluded=[m for m in all_members if m.startswith(('q01_','q02_'))]
members=[m for m in all_members if m not in excluded]
probs={m:z[m+'__probs'].astype(float) for m in members}
for m,p in probs.items():
    assert p.shape==(859,10) and np.isfinite(p).all() and p.min()>=0 and p.max()<=1,m
table=json.loads(table_file.read_text())['per_class_members']
base=np.stack([np.mean([probs[m][:,j] for m in table[f'c{j+1}']],axis=0) for j in range(10)],axis=1)
base_auc=roc_auc_score(y,base,average=None)
assert abs(base_auc.mean()-0.8212526)<1e-6
matrix={m:roc_auc_score(y,p,average=None) for m,p in probs.items()}
with (out/'member_class_auc.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['member','macro_auc']+[f'c{i}' for i in range(1,11)])
    for m,a in matrix.items(): w.writerow([m,float(a.mean())]+a.tolist())
    w.writerow(['CURRENT_W02_ENSEMBLE',float(base_auc.mean())]+base_auc.tolist())
focus={}
for j in (7,0):
    c=f'c{j+1}'; ranked=sorted(members,key=lambda m:matrix[m][j],reverse=True)
    leave={m:float(roc_auc_score(y[:,j],np.mean([probs[k][:,j] for k in table[c] if k!=m],axis=0))) for m in table[c]}
    focus[c]={'baseline_auc':float(base_auc[j]),'positive_studies':int(y[:,j].sum()),'ranking':[{'member':m,'auc':float(matrix[m][j]),'delta_vs_ensemble':float(matrix[m][j]-base_auc[j])} for m in ranked],'leave_one_out_auc':leave}
summary={'eligible_members':members,'excluded_nonfull_members':excluded,'studies':len(ids),'subjects':len(set(subjects.values())),'baseline_macro_auc':float(base_auc.mean()),'baseline_per_class':base_auc.tolist(),'positive_counts':y.sum(axis=0).tolist(),'focus':focus,'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (npz,label_file,table_file)},'interpretation':'Descriptive valid diagnostics, not a prediction of online gain.'}
(out/'member_auc_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('DONE',len(members),'eligible',len(excluded),'excluded',base_auc.mean())
for c,d in focus.items():
    print(c,'baseline',d['baseline_auc'],'positive',d['positive_studies'])
    for r in d['ranking'][:6]: print(r['member'].split('_')[0],round(r['auc'],7),round(r['delta_vs_ensemble'],7))
    print('leave_one_out',{m.split('_')[0]:round(a,7) for m,a in d['leave_one_out_auc'].items()})
