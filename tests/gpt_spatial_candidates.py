"""Reproduce spatial c8 inference, then generate fixed test candidates. No test fitting."""
import os,sys,json,csv,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dataset import CXRCache,CXRDataset,compute_stats,load_label_map
from src.train import build_model
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_b/spatial_candidates'; O.mkdir(parents=True,exist_ok=True)
D=Path.home()/'projects/cxr-data/extracted/cxr_first'; CK=R/'results/batch_20261105_a/i05_efficientnetv2s_full_e6_grouped_hflip_s7/best.pth'; member=CK.parent.name
assert torch.cuda.is_available() and os.getenv('SLURM_JOB_ID'); torch.set_num_threads(4)
params=dict(np.load(R/'results/gpt_20261029_b/spatial/query.npz',allow_pickle=False)); dim=len(params['query'])
q,mu,sd,w=[torch.from_numpy(params[k]).cuda() for k in ['query','mu','sd','weight']]; alpha=float(params['alpha'])
np.savez_compressed(O/'spatial_head.npz',**{k:params[k] for k in ['query','mu','sd','weight','alpha']})
st=torch.load(CK,map_location='cpu',weights_only=False); model=build_model(st['config']['model'],10,pretrained=False,size=320).cuda().eval(); model.load_state_dict(st['model']); del st
cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); mean,std=compute_stats(cache,'train'); fs=[]
def hook(m,i,o): fs.append(torch.nn.functional.adaptive_avg_pool2d(o.float(),(4,4)).flatten(2).transpose(1,2).half())
h=model.features.register_forward_hook(hook)
@torch.no_grad()
def predict(split):
    ds=CXRDataset(cache,split,None,None,train=False,mean=mean,std=std); assert len(ds)=={'valid':1422,'test':2218}[split]
    acc=np.zeros((len(ds.study_list),2),np.float64); cnt=np.zeros(len(acc),np.int64)
    for b in DataLoader(ds,batch_size=32,shuffle=False,num_workers=3,pin_memory=True):
        fs.clear(); x=b['image'].cuda(non_blocking=True).repeat(1,3,1,1)
        with torch.amp.autocast('cuda',dtype=torch.float16): z=model(x)
        f=fs[0].float(); a=torch.softmax(((f-mu)/sd)@q/(dim**.5),dim=-1); score=f@w
        residual=alpha*((a*score).sum(-1)-score.mean(-1)); original=z.sigmoid().float()[:,7]; p=original.clamp(1e-5,1-1e-5)
        revised=torch.sigmoid(torch.logit(p)+residual); values=torch.stack([original,revised],dim=1).cpu().numpy(); ix=b['study_idx'].numpy()
        np.add.at(acc,ix,values.astype(float)); np.add.at(cnt,ix,1)
    assert (cnt>0).all(); return (acc/cnt[:,None]).astype(np.float32),np.asarray(ds.study_list)
pv,ids=predict('valid'); assert np.array_equal(ids,params['study_ids']); err=float(abs(pv[:,1]-params['valid_prob']).max()); assert err<2e-6,err
V=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); assert np.array_equal(ids,V['study_ids']); assert np.array_equal(pv[:,0],V[member+'__probs'][:,7])
labels=load_label_map(D/'valid.csv'); y=np.stack([labels[s] for s in ids]); table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
special=R/'results/gpt_20261029_a/c1_candidates/k02_specialist'; stable=json.load(open(special/'per_class_members.json'))['per_class_members']
kpred=np.load(R/'results/gpt_20261029_a/c1_candidates/k02/predictions.npz'); kname='k02_effv2s_320_e25_s42_full'
def fuse(z,tab,kp): return np.column_stack([np.mean([(kp[:,j] if m==kname else z[m+'__probs'][:,j]).astype(float) for m in tab['c'+str(j+1)]],axis=0) for j in range(10)])
base=fuse(V,table,kpred['valid']); assert abs(roc_auc_score(y,base)-.821252588854024)<1e-9
variants={}
for name,tab in [('c8_spatial_only',table),('c1_k02_plus_c8_spatial',stable)]:
    v=fuse(V,tab,kpred['valid']); assert tab['c8']==table['c8']; v[:,7]+=(pv[:,1].astype(float)-pv[:,0].astype(float))/len(tab['c8']); variants[name]=(tab,v)
# Fixed inference only, after the two variants above were frozen.
pt,tids=predict('test'); T=np.load(R/'results/batch_20261118_a/_probs/test_plain.npz'); assert np.array_equal(tids,T['study_ids']); assert np.array_equal(pt[:,0],T[member+'__probs'][:,7])
base_rows=list(csv.DictReader((R/'10.27作业/提交_20261027/submission77.71.csv').open(newline=''))); ti={s:i for i,s in enumerate(tids)}
bootrows=list(csv.DictReader(open(D/'valid.csv'))); gm={r['Study_id']:r['Subject_id'] for r in bootrows}; groups=np.array([gm[s] for s in ids]); uniq=np.unique(groups); slices=[np.flatnonzero(groups==g) for g in uniq]; rng=np.random.default_rng(20261029)
boot=[]; newv=variants['c8_spatial_only'][1]
for _ in range(1000):
    ix=np.concatenate([slices[i] for i in rng.integers(0,len(slices),len(slices))]); boot.append(float(roc_auc_score(y[ix,7],newv[ix,7])-roc_auc_score(y[ix,7],base[ix,7])))
results=[]
for name,(tab,v) in variants.items():
    dest=O/name; dest.mkdir(exist_ok=True); t=fuse(T,tab,kpred['test']); t[:,7]+=(pt[:,1].astype(float)-pt[:,0].astype(float))/len(tab['c8'])
    changed=[7] if name=='c8_spatial_only' else [0,2,4,7,9]
    assert np.array_equal(v[:,[j for j in range(10) if j not in changed]],base[:,[j for j in range(10) if j not in changed]])
    assert np.isfinite(t).all() and t.min()>=0 and t.max()<=1
    with (dest/'submission.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['Subject_id','Study_id','Predict_class','Probability'],lineterminator='\r\n'); writer.writeheader()
        for row in base_rows:
            r=dict(row); j=int(r['Predict_class'])-1
            if j in changed: r['Probability']=f"{t[ti[r['Study_id']],j]:.6f}"
            writer.writerow(r)
    raw=(dest/'submission.csv').read_bytes(); assert len(raw)==538781 and raw.count(b'\r\n')==14141
    rr=list(csv.DictReader((dest/'submission.csv').open(newline=''))); assert len({(r['Study_id'],r['Predict_class']) for r in rr})==14140
    assert all(a['Probability']==b['Probability'] for a,b in zip(rr,base_rows) if int(a['Predict_class'])-1 not in changed)
    size0=json.load(open(R/'results/gpt_20261029_a/fp16_size_summary.json'))['total_bytes'] if name=='c8_spatial_only' else json.load(open(special/'manifest.json'))['fp16_file_total_bytes']
    config=json.dumps({'per_class_members':tab,'spatial_c8_member':member,'head':'../spatial_head.npz'},indent=2); oldconfig=R/'results/gpt_20261029_a/fp16_probe/perclass_w02.json' if name=='c8_spatial_only' else special/'per_class_members.json'; extra=(O/'spatial_head.npz').stat().st_size+len(config.encode())-oldconfig.stat().st_size; auc=roc_auc_score(y,v,average=None)
    report=dict(name=name,status='UNSUBMITTED; local valid does not establish online improvement',job=os.getenv('SLURM_JOB_ID'),changed_classes=[x+1 for x in changed],macro=float(auc.mean()),delta_macro=float(auc.mean()-roc_auc_score(y,base)),per_class_auc=auc.tolist(),csv_sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),valid_inference_max_abs=err,c8_subject_bootstrap_delta_ci95=np.quantile(boot,[.025,.975]).tolist(),bootstrap_note='descriptive paired subject bootstrap, not correcting prior model selection',fp16_file_total_bytes=size0+extra,decimal_500MB_pass=size0+extra<=500000000,fp16_equivalence_and_T4_latency='not certified',head_sha256=hashlib.sha256((O/'spatial_head.npz').read_bytes()).hexdigest(),source_checkpoint_sha256=hashlib.sha256(CK.read_bytes()).hexdigest())
    (dest/'manifest.json').write_text(json.dumps(report,indent=2)); (dest/'per_class_members.json').write_text(json.dumps({'per_class_members':tab,'spatial_c8_member':member,'head':'../spatial_head.npz'},indent=2)); results.append(report); print('SPATIAL_CANDIDATE',report,flush=True)
(O/'.gitattributes').write_text('*/submission.csv -text\nspatial_head.npz -text\n'); np.savez_compressed(O/'predictions.npz',valid=pv,test=pt,valid_ids=ids,test_ids=tids)
(O/'summary.json').write_text(json.dumps(results,indent=2)); print('SPATIAL_EXPORT_DONE',flush=True)
