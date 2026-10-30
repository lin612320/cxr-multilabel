"""Audit candidate 17 feedback. No fitting, test-label use, or new submission."""
import argparse,ast,csv,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np

def auc(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p)
    if y.sum()==0 or y.sum()==len(y):return float('nan')
    _,inv=np.unique(p,return_inverse=True)
    pos=np.bincount(inv,weights=y);neg=np.bincount(inv,weights=1-y)
    return float(np.sum(pos*(np.cumsum(neg)-.5*neg))/(y.sum()*(len(y)-y.sum())))

def score(y,p):return np.array([auc(y[:,j],p[:,j]) for j in range(10)])
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    a=argparse.ArgumentParser();a.add_argument('--feedback',required=True);a.add_argument('--baseline-csv',required=True);args=a.parse_args()
    r=Path(__file__).resolve().parents[1];f=r/'results/gpt_20261030_f';o=r/'results/gpt_20261030_g';o.mkdir(exist_ok=True)
    with zipfile.ZipFile(args.feedback) as z:
        for line in z.read('SHA256SUMS.txt').decode('utf-8-sig').splitlines():
            if not line.strip():continue
            h,n=line.split(None,1);assert sha(z.read(n.strip().replace('\\','/')))==h
        raw=z.read('submission_candidate17.csv')
        assert sha(raw)=='4ef5f49be323f2d9aea34a7f714f57a862dee64eb43cb7a788fa12d3b0dbccb9'
        received=o/'received_feedback';received.mkdir(exist_ok=True)
        for n in z.namelist():
            p=received/n;assert p.resolve().is_relative_to(received.resolve());p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(n))
    def csvmap(b):
        rows=list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))));m={(x['Study_id'],int(x['Predict_class'])):float(x['Probability']) for x in rows};assert len(rows)==len(m)==14140;return m
    old=csvmap(Path(args.baseline_csv).read_bytes());new=csvmap(raw);assert old.keys()==new.keys()
    tree=ast.parse((r/'submit/code/utils.py').read_text(encoding='utf-8'))
    oldtab=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name) and n.target.id=='PER_CLASS_MEMBERS')
    cfg=json.load(open(f/'deployment/17_pool20_c1_fast/model/candidate.json')) if (f/'deployment/17_pool20_c1_fast/model/candidate.json').exists() else None
    if cfg is None:
        with zipfile.ZipFile(r.parent/'DEPLOY_ROUND_F_17_pool20_c1_FAST.zip') as z:cfg=json.loads(z.read('model/candidate.json'))
    rows=[]
    for j in range(10):
        keys=sorted(k for k in old if k[1]==j+1);x=np.array([old[k] for k in keys]);y=np.array([new[k] for k in keys]);tri=np.triu_indices(len(x),1)
        dx=np.sign((x[:,None]-x)[tri]);dy=np.sign((y[:,None]-y)[tri])
        newtab={m['id']:w for m,w in zip(cfg['members'],cfg['weights'][j]) if w}
        same=set(newtab)==set(oldtab['c'+str(j+1)])
        rows.append(dict(class_id=j+1,changed_values=int(np.sum(x!=y)),mean_abs_change=float(np.abs(x-y).mean()),max_abs_change=float(np.abs(x-y).max()),strict_pair_reversals=int(np.sum(dx*dy<0)),tie_status_changes=int(np.sum((dx==0)!=(dy==0))),all_pairs=len(dx),same_member_set=same,baseline_members=oldtab['c'+str(j+1)],candidate_weights=newtab))
    z=np.load(f/'candidates/17_pool20_c1/same_device_valid.npz');g=np.load(f/'recovered_pool_valid.npz');assert np.array_equal(z['study_ids'],g['study_ids'])
    y=z['y'];b=z['baseline'];c=z['candidate'];groups=g['groups'];uniq,inv,counts=np.unique(groups,return_inverse=True,return_counts=True)
    ba=score(y,b);ca=score(y,c);assert abs(ba.mean()-.8212233158309227)<1e-12 and abs(ca.mean()-.8246223743203986)<1e-12
    for j,row in enumerate(rows):row.update(valid_baseline_auc=float(ba[j]),valid_candidate_auc=float(ca[j]),valid_delta=float(ca[j]-ba[j]),positive_studies=int(y[:,j].sum()),positive_patients=int(len(np.unique(groups[y[:,j]==1]))))
    bins={}
    for name,mask in [('one_study',counts[inv]==1),('two_to_four',(counts[inv]>=2)&(counts[inv]<=4)),('five_plus',counts[inv]>=5)]:
        sb=score(y[mask],b[mask]);sc=score(y[mask],c[mask]);bins[name]=dict(studies=int(mask.sum()),patients=len(np.unique(groups[mask])),macro_delta=float(np.nanmean(sc-sb)),valid_classes=int(np.isfinite(sc-sb).sum()),per_class_delta=(sc-sb).tolist())
    # Each patient has unit weight: descriptive sensitivity, not competition metric.
    weighted=[]
    for j in range(10):
        def wa(p):
            pos=np.flatnonzero(y[:,j]==1);neg=np.flatnonzero(y[:,j]==0);w=1/counts[inv];d=p[pos,None]-p[neg];pairs=w[pos,None]*w[neg];return float(np.sum(pairs*((d>0)+.5*(d==0)))/np.sum(pairs))
        weighted.append(wa(c[:,j])-wa(b[:,j]))
    positive_groups=np.unique(groups[y[:,0]==1]);leave=[]
    for gp in positive_groups:
        mask=groups!=gp;leave.append(auc(y[mask,0],c[mask,0])-auc(y[mask,0],b[mask,0]))
    out=dict(candidate=17,online_score=77.37,previous_best=77.71,online_delta=-.34,receipt_id=25960,receipt_source='user-supplied report; not independently logged into competition portal',feedback_archive_sha256=sha(Path(args.feedback).read_bytes()),submission_sha256=sha(raw),baseline_csv_sha256=sha(Path(args.baseline_csv).read_bytes()),class_audit=rows,local_macro_delta=float((ca-ba).mean()),c1_share_of_local_gain=float((ca[0]-ba[0])/np.sum(ca-ba)),same_member_set_classes=[q['class_id'] for q in rows if q['same_member_set']],patient_equal_weight_macro_delta=float(np.mean(weighted)),patient_equal_weight_per_class_delta=weighted,study_frequency_subgroups=bins,c1_positive_patient_leave_one_out_delta_range=[min(leave),max(leave)],limitations=['No hidden labels: cannot identify class-specific online damage.','Rank changes quantify scope, not good or bad predictions.','Repeated validation selection; sensitivity analyses are descriptive, not independent confirmation.','c10 has the same member set; CSV changes do not prove membership changes.','No new candidate generated.'])
    (o/'feedback17_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    with (o/'class_change_audit.csv').open('w',newline='',encoding='utf-8-sig') as fh:
        cols=[k for k in rows[0] if k not in ('baseline_members','candidate_weights')];w=csv.DictWriter(fh,fieldnames=cols);w.writeheader();w.writerows({k:v for k,v in q.items() if k in cols} for q in rows)
    print(json.dumps({k:v for k,v in out.items() if k not in ('class_audit','study_frequency_subgroups')},ensure_ascii=False,indent=2))
    print('RANK_REVERSAL_PERCENT',[(q['class_id'],round(100*q['strict_pair_reversals']/q['all_pairs'],3)) for q in rows])
    print('SUBGROUPS',bins)
if __name__=='__main__':main()
