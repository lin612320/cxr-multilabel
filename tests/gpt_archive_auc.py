"""Recompute historical full-train member AUC using official labels and mean study pooling."""
import os
os.environ['OMP_NUM_THREADS']='4'; os.environ['OPENBLAS_NUM_THREADS']='4'
import csv,json,sys,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dataset import load_label_map
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_a'
l=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv'); rows=[]; skipped=[]
for mp in sorted((R/'results').glob('*/*/metrics.json')):
    m=json.loads(mp.read_text()); npz=mp.parent/'val_pred.npz'
    if m.get('train_images')!=30344 or m.get('val_studies')!=859: continue
    if not npz.exists(): skipped.append(str(mp.relative_to(R))+': missing val_pred'); continue
    z=np.load(npz,allow_pickle=False); ids=z['study_ids'].astype(str); ip=z['img_probs']; ix=z['img_sidx']
    if len(ids)!=859 or set(ids)!=set(l) or ip.shape!=(1422,10): skipped.append(str(mp.relative_to(R))+': shape/identity mismatch'); continue
    assert np.isfinite(ip).all() and ip.min()>=0 and ip.max()<=1
    p=np.zeros((859,10)); np.add.at(p,ix,ip.astype(float)); n=np.bincount(ix,minlength=859); assert (n>0).all()
    p=(p/n[:,None]).astype(np.float32); y=np.stack([l[k] for k in ids]); a=roc_auc_score(y,p,average=None)
    pp=mp.parent/'provenance.json'; prov=json.loads(pp.read_text()) if pp.exists() else {}
    flagged=bool(prov.get('medical_pretrained_used') or prov.get('test_peek_used'))
    row=dict(run=str(mp.parent.relative_to(R)),macro=float(a.mean()),c1=float(a[0]),c8=float(a[7]),auc=a.tolist(),source_sha256=hashlib.sha256(npz.read_bytes()).hexdigest(),known_disallowed=flagged,provenance_status='flagged' if flagged else 'requires source/teacher verification',has_checkpoint=(mp.parent/'best.pth').exists())
    rows.append(row)
with (O/'archive_member_class_auc.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow(['run','macro']+['c'+str(i) for i in range(1,11)]+['known_disallowed','has_checkpoint'])
    for r in rows: w.writerow([r['run'],r['macro']]+r['auc']+[r['known_disallowed'],r['has_checkpoint']])
report=dict(recomputed=len(rows),skipped=skipped,top_c1=sorted(rows,key=lambda r:r['c1'],reverse=True)[:10],top_c8=sorted(rows,key=lambda r:r['c8'],reverse=True)[:10],note='Full train30344, official valid859/1422, mean pooling. Historical cache may predate preprocessing changes; reproduce checkpoint before promotion. Provenance flags are not a full lineage audit.')
(O/'archive_auc_summary.json').write_text(json.dumps(report,indent=2))
print('ARCHIVE_COUNT',len(rows),flush=True)
for c in ['c1','c8']: print(c,[(r['run'],r[c],r['known_disallowed']) for r in report['top_'+c][:10]],flush=True)
