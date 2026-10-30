"""Descriptive patient-history strata; no fitting or test access."""
import csv,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'
def score(y,p):
    pos=y.sum(0); neg=len(y)-pos; a=[]
    for j in range(10): a.append(float(roc_auc_score(y[:,j],p[:,j])) if pos[j]>0 and neg[j]>0 else None)
    return dict(macro=float(np.mean(a)) if all(v is not None for v in a) else None,per_class=a)
def audit(ids,y,groups,preds,fold=None):
    patients,inv,counts=np.unique(groups,return_inverse=True,return_counts=True); n=counts[inv]; out={}
    for name,sel in [('one_study',n==1),('two_to_four',(n>=2)&(n<=4)),('five_plus',n>=5),('ten_plus',n>=10)]:
        row=dict(studies=int(sel.sum()),patients=int(len(np.unique(groups[sel]))),positive_studies=y[sel].sum(0).astype(int).tolist(),scores={k:score(y[sel],v[sel]) for k,v in preds.items()})
        if fold is not None: row['folds']=[dict(fold=f,studies=int((sel&(fold==f)).sum()),scores={k:score(y[sel&(fold==f)],v[sel&(fold==f)]) for k,v in preds.items()}) for f in range(3)]
        out[name]=row
    return out
def main():
    o=np.load(O/'foundation_oof.npz'); v=np.load(O/'foundation_valid.npz'); names=['eff','dino','siglip','eff_dino','eff_siglip','triple']; mapping={}
    for row in csv.DictReader(open(Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv')):
        if row['Study_id'] in mapping: assert mapping[row['Study_id']]==row['Subject_id']
        mapping[row['Study_id']]=row['Subject_id']
    groups=np.asarray([mapping[s] for s in v['study_ids']]); out=dict(method='Stratify by number of studies per patient within the observed split. No test rows read, no prediction fitting. Ten-plus is a subset of five-plus. Undefined class AUC means ten-class macro is undefined.',caveat='Descriptive post hoc cohorts, small multi-study patient strata may be unstable; not proof of test-distribution match.',oof=audit(o['study_ids'],o['y'],o['groups'],{k:o[k] for k in names},o['fold']),valid=audit(v['study_ids'],v['y'],groups,{k:v[k] for k in names+['original77']})); (O/'patient_history_strata.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
