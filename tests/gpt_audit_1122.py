"""Audit distinct 1122a searched table without changing original submission."""
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dataset import load_label_map
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_b/candidate_1122a'; O.mkdir(parents=True,exist_ok=True)
S=R/'results/batch_20261122_a/_fuse_m01_convnext_t_ssl_320_e10_s7_full'; rep=json.load(open(S/'fuse_report.json')); tab=rep['perclass']['per_class_members']
V=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); T=np.load(R/'results/batch_20261122_a/_probs_all/test_all.npz')
assert len(T['study_ids'])==1414
D=Path.home()/'projects/cxr-data/extracted/cxr_first'; labels=load_label_map(D/'valid.csv'); y=np.stack([labels[s] for s in V['study_ids'].astype(str)])
def fuse(z): return np.column_stack([np.mean([z[m+'__probs'][:,j].astype(float) for m in tab['c'+str(j+1)]],axis=0) for j in range(10)])
v=fuse(V); t=fuse(T); a=roc_auc_score(y,v,average=None)
assert abs(a.mean()-rep['perclass']['auc_all'])<1e-6
raw=(S/'submission_best.csv').read_bytes(); lf=raw.replace(b'\r\n',b'\n'); assert hashlib.sha256(lf).hexdigest()=='3d00e342f11b23c0b0653e1a660eae189c914c3351731a42e6deb24f9e972f63'
rows=list(csv.DictReader(lf.decode().splitlines())); assert len(rows)==14140 and len({(r['Study_id'],r['Predict_class']) for r in rows})==14140
ix={s:i for i,s in enumerate(T['study_ids'].astype(str))}; err=max(abs(float(r['Probability'])-t[ix[r['Study_id']],int(r['Predict_class'])-1]) for r in rows); assert err<1.1e-6,err
base=list(csv.DictReader((R/'10.27作业/提交_20261027/submission77.71.csv').open(newline=''))); assert all((a['Subject_id'],a['Study_id'],a['Predict_class'])==(b['Subject_id'],b['Study_id'],b['Predict_class']) for a,b in zip(rows,base))
crlf=lf.replace(b'\n',b'\r\n'); assert len(crlf)==538781; (O/'submission.csv').write_bytes(crlf)
(O/'per_class_members.json').write_text(json.dumps({'per_class_members':tab},indent=2))
union=sorted(set(sum(tab.values(),[]))); assert len(union)==7
size=json.load(open(R/'results/gpt_20261029_a/fp16_size_summary.json')); sz={x['member']:x['bytes'] for x in size['files']}
source=[]; torch.set_num_threads(1)
for member in union:
    paths=list((R/'results').glob('*/'+member+'/best.pth')); assert len(paths)==1,paths
    p=paths[0].parent; m=json.load(open(p/'metrics.json')) if (p/'metrics.json').exists() else {'train_images':None}; assert m['train_images']==30344 or member=='t02_efficientnetv2s_full_e8_grouped_hflip_s7'
    if member not in sz:
        st=torch.load(p/'best.pth',map_location='cpu',weights_only=False); cfg=st['config']; assert not cfg.get('distill_from')
        sd={k:(v.half() if v.is_floating_point() else v) for k,v in st['model'].items()}
        dest=O/(member+'.pth'); torch.save(dict(model=sd,model_name=st.get('model_name') or cfg['model'],size=320),dest); sz[member]=dest.stat().st_size
    source.append(dict(member=member,train_images=m['train_images'],metadata_note='original metrics absent' if m['train_images'] is None else 'original metrics checked',fp16_bytes=sz[member],checkpoint=str(p/'best.pth')))
bytes_total=sum(sz[x] for x in union)+(R/'results/gpt_20261029_a/fp16_probe/norm_stats.json').stat().st_size+(O/'per_class_members.json').stat().st_size
out=dict(status='UNSUBMITTED per supplied handover, not live account verified',source_lf_sha256=hashlib.sha256(lf).hexdigest(),csv_sha256=hashlib.sha256(crlf).hexdigest(),rows=len(rows),test_prediction_max_rounding_error=err,macro=float(a.mean()),per_class_auc=a.tolist(),delta_vs_current_w02=float(a.mean()-.821252588854024),original_report_cv_gain=rep['cv']['gain'],note='cv_gain is diagnostic only, not eligibility gate; repeated-valid selection bias; distinct from fixed m02-to-m01 77.68 CSV',fp16_total_bytes=bytes_total,decimal_500MB_pass=bytes_total<=500000000,fp16_numerical_equivalence=False,actual_T4_latency='unknown',members=source)
(O/'manifest.json').write_text(json.dumps(out,indent=2)); (O/'.gitattributes').write_text('submission.csv -text\n'); print('AUDIT_1122_DONE',out,flush=True)
