"""Reproduce two archived c1 specialists; generate fixed k01 replacement CSVs.
No test fitting or selection: two tables fixed before test forward pass.
"""
import os,sys,json,csv,hashlib
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.collect_member_probs import predict_study
from src.dataset import load_label_map
assert torch.cuda.is_available() and os.getenv('SLURM_JOB_ID')
torch.set_num_threads(4)
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_a/c1_candidates'; O.mkdir(exist_ok=True,parents=True)
DATA=Path.home()/'projects/cxr-data/extracted'; CACHE=Path.home()/'projects/cxr-cache'
paths=[R/'results/batch_20261024_b/k02_effv2s_320_e25_s42_full',R/'results/batch_20261105_a/i08_resnet50_full_e6_grouped_hflip_s7']
table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; old='k01_convnext_t_320_e25_s7_full'
changed=[j for j in range(10) if old in table['c'+str(j+1)]]; assert changed==[0,2,4,9]
vz=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); tz=np.load(R/'results/batch_20261118_a/_probs/test_plain.npz')
labels=load_label_map(DATA/'cxr_first/valid.csv'); Y=np.stack([labels[k] for k in vz['study_ids'].astype(str)])
def fuse(z,tab,extra=None):
    return np.column_stack([np.mean([(extra[1][:,j] if extra and m==extra[0] else z[m+'__probs'][:,j]).astype(float) for m in tab['c'+str(j+1)]],axis=0) for j in range(10)])
bv=fuse(vz,table); bt=fuse(tz,table); ba=roc_auc_score(Y,bv,average=None); assert abs(ba.mean()-.8212526)<1e-6
baseline=R/'10.27作业/提交_20261027/submission77.71.csv'; raw=baseline.read_bytes(); assert hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()=='10ecd8038cc381c3fa8649fc3db52e2c40e657fcf518a93c5a7048283651fd20'
base_rows=list(csv.DictReader(baseline.open(newline=''))); assert len(base_rows)==14140
index={s:i for i,s in enumerate(tz['study_ids'].astype(str))}
assert all(row['Probability']==f"{bt[index[row['Study_id']],int(row['Predict_class'])-1]:.6f}" for row in base_rows)
size_report=json.load(open(R/'results/gpt_20261029_a/fp16_size_summary.json')); old_size=next(x['bytes'] for x in size_report['files'] if x['member']==old)
results=[]
for path in paths:
    rid=path.name; ck=path/'best.pth'; st=torch.load(ck,map_location='cpu',weights_only=False); cfg=st['config']; met=json.load(open(path/'metrics.json')); prov=json.load(open(path/'provenance.json')) if (path/'provenance.json').exists() else {}
    assert met['train_images']==30344 and met['val_studies']==859 and cfg['valid_official']
    assert not cfg.get('init_from') and not cfg.get('distill_from') and cfg.get('resample')!='test_matched'
    assert not prov.get('medical_pretrained_used') and not prov.get('test_peek_used')
    if not prov:
        assert rid=='k02_effv2s_320_e25_s42_full' and cfg.get('pretrained') is True
        evidence=(path/'train.log').read_text(); assert 'ImageNet' in evidence and '30,344' in evidence
    print('SOURCE',rid,cfg,flush=True)
    pv,_,ids,cnt,meta=predict_study(ck,DATA,CACHE,'valid',32,3,torch.device('cuda'))
    assert np.array_equal(ids,vz['study_ids']) and cnt.sum()==1422
    arch=np.load(path/'val_pred.npz'); ap=np.zeros((859,10)); np.add.at(ap,arch['img_sidx'],arch['img_probs'].astype(float)); ap=(ap/np.bincount(arch['img_sidx'],minlength=859)[:,None]).astype(np.float32)
    order={s:i for i,s in enumerate(arch['study_ids'].astype(str))}; ap=ap[[order[s] for s in ids]]
    err=float(np.max(abs(pv-ap))); assert err<2e-4,err
    newtab={c:[rid if m==old else m for m in ms] for c,ms in table.items()}
    qv=fuse(vz,newtab,(rid,pv)); qa=roc_auc_score(Y,qv,average=None)
    dest=O/rid.split('_')[0]; dest.mkdir(exist_ok=True); (dest/'per_class_members.json').write_text(json.dumps({'per_class_members':newtab},indent=2))
    # Freeze table above before reading any new test predictions.
    pt,_,tids,tcnt,_=predict_study(ck,DATA,CACHE,'test',32,3,torch.device('cuda'))
    assert np.array_equal(tids,tz['study_ids']) and tcnt.sum()==2218
    qt=fuse(tz,newtab,(rid,pt)); assert np.isfinite(qt).all() and qt.min()>=0 and qt.max()<=1
    assert np.array_equal(qt[:,[j for j in range(10) if j not in changed]],bt[:,[j for j in range(10) if j not in changed]])
    target=dest/'submission.csv'
    with target.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['Subject_id','Study_id','Predict_class','Probability'],lineterminator='\r\n'); w.writeheader()
        for row in base_rows:
            row=dict(row); c=int(row['Predict_class'])-1
            if c in changed: row['Probability']=f"{qt[index[row['Study_id']],c]:.6f}"
            w.writerow(row)
    data=target.read_bytes(); assert len(data)==538781 and data.count(b'\r\n')==14141
    outrows=list(csv.DictReader(target.open(newline=''))); assert len({(r['Study_id'],r['Predict_class']) for r in outrows})==14140
    assert all(a['Probability']==b['Probability'] for a,b in zip(outrows,base_rows) if int(a['Predict_class'])-1 not in changed)
    weight=dest/(rid+'.pth'); sd={k:(v.half() if v.is_floating_point() else v) for k,v in st['model'].items()}; torch.save(dict(model=sd,model_name=st.get('model_name') or cfg['model'],size=320),weight)
    baseline_table_bytes=(R/'results/gpt_20261029_a/fp16_probe/perclass_w02.json').stat().st_size
    deployed_bytes=size_report['total_bytes']-old_size+weight.stat().st_size-baseline_table_bytes+(dest/'per_class_members.json').stat().st_size
    report=dict(provenance_method='original_provenance' if prov else 'retrospective_config_and_train_log; original provenance file absent',train_log_sha256=hashlib.sha256((path/'train.log').read_bytes()).hexdigest(),member=rid,replacement=old,changed_classes=[j+1 for j in changed],source_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),reproduction_max_abs=err,single_c1=float(roc_auc_score(Y[:,0],pv[:,0])),baseline_per_class=ba.tolist(),candidate_per_class=qa.tolist(),macro=float(qa.mean()),delta_macro=float(qa.mean()-ba.mean()),csv_sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),fp16_file_total_bytes=deployed_bytes,decimal_500MB_pass=deployed_bytes<=500000000,job=os.getenv('SLURM_JOB_ID'),status='UNSUBMITTED; valid diagnostic only; FP16 output equivalence and T4 latency not certified')
    (dest/'manifest.json').write_text(json.dumps(report,indent=2)); np.savez_compressed(dest/'predictions.npz',valid=pv,test=pt); results.append(report); print('CANDIDATE',report,flush=True)
(O/'candidate_summary.json').write_text(json.dumps(results,indent=2)); print('C1_CANDIDATES_DONE',flush=True)
