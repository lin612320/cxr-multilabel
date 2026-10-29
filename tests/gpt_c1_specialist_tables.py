"""Fixed c1-only specialist with k01 pruned from other classes; no fitting."""
import os
os.environ['OMP_NUM_THREADS']='4'; os.environ['OPENBLAS_NUM_THREADS']='4'
import csv,json,sys,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dataset import load_label_map
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_a/c1_candidates'
table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; old='k01_convnext_t_320_e25_s7_full'
vz=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); tz=np.load(R/'results/batch_20261118_a/_probs/test_plain.npz')
l=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv'); Y=np.stack([l[k] for k in vz['study_ids'].astype(str)])
base=R/'10.27作业/提交_20261027/submission77.71.csv'; raw=base.read_bytes(); assert hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()=='10ecd8038cc381c3fa8649fc3db52e2c40e657fcf518a93c5a7048283651fd20'
rows=list(csv.DictReader(base.open(newline=''))); idx={s:i for i,s in enumerate(tz['study_ids'].astype(str))}; reports=[]
for short in ['k02','i08']:
    source=O/short; m=json.load(open(source/'manifest.json')); rid=m['member']; p=np.load(source/'predictions.npz')
    # This table is defined without examining any test prediction values.
    tab={c:[v for v in ms if v!=old] for c,ms in table.items()}; tab['c1']=[rid]
    assert all(tab.values()) and len({v for ms in tab.values() for v in ms})==7
    assert [int(c[1:]) for c in tab if tab[c]!=table[c]]==[1,3,5,10]
    def fuse(z,new):
        return np.column_stack([np.mean([(new[:,j] if v==rid else z[v+'__probs'][:,j]).astype(float) for v in tab['c'+str(j+1)]],axis=0) for j in range(10)])
    v=fuse(vz,p['valid']); a=roc_auc_score(Y,v,average=None); t=fuse(tz,p['test'])
    dest=O/(short+'_specialist'); dest.mkdir(exist_ok=True); tp=dest/'per_class_members.json'; tp.write_text(json.dumps({'per_class_members':tab},indent=2))
    target=dest/'submission.csv'
    with target.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\r\n'); w.writeheader()
        for row in rows:
            x=dict(row); c=int(x['Predict_class'])-1
            if c in [0,2,4,9]: x['Probability']=f"{t[idx[x['Study_id']],c]:.6f}"
            w.writerow(x)
    data=target.read_bytes(); assert len(data)==538781 and data.count(b'\r\n')==14141
    read=list(csv.DictReader(target.open(newline=''))); assert len({(x['Study_id'],x['Predict_class']) for x in read})==14140
    assert all(x['Probability']==y['Probability'] for x,y in zip(read,rows) if int(x['Predict_class']) not in [1,3,5,10])
    count=m['fp16_file_total_bytes']-(source/'per_class_members.json').stat().st_size+tp.stat().st_size
    report=dict(kind='c1 single expert; k01 removed from c3,c5,c10',member=rid,source_manifest=str((source/'manifest.json').relative_to(R)),macro=float(a.mean()),delta_macro=float(a.mean()-.821252588854024),per_class=a.tolist(),changed_classes=[1,3,5,10],csv_sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),fp16_file_total_bytes=count,decimal_500MB_pass=count<=500000000,status='UNSUBMITTED; exploratory selection on reused valid; online score unknown; actual T4 and FP16 output equivalence pending')
    (dest/'manifest.json').write_text(json.dumps(report,indent=2)); reports.append(report); print('SPECIALIST_TABLE',report,flush=True)
(O/'specialist_summary.json').write_text(json.dumps(reports,indent=2))
