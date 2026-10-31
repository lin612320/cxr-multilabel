"""Paired inference only: separate normalization, batch/precision path, and weights."""
import gc, json, os, sys, time, traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch.utils.data import DataLoader
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model,_load_ckpt,study_labels_from,GroupedStudyBatchSampler
from gpt_n_cached_audit import sha,save,summaries
O=R/'results/gpt_20261031_n';M=R/'results/gpt_20261031_m';H=R/'results/gpt_20261030_h'
DEADLINE=datetime.fromisoformat('2026-11-01T00:35:00+08:00').timestamp()
def guard():
    assert time.time()<DEADLINE,'Round N compute guard'
@torch.no_grad()
def predict(net,ds,bs):
    sums=np.zeros((len(ds.study_list),10),np.float64);counts=np.zeros(len(ds.study_list),np.int64)
    for b in DataLoader(ds,batch_size=bs,shuffle=False,num_workers=3,pin_memory=True):
        guard();x=b['image'].cuda(non_blocking=True).repeat(1,3,1,1)
        with torch.amp.autocast('cuda',dtype=torch.float16):z=net(x)
        p=z.sigmoid().float().cpu().numpy();idx=b['study_idx'].numpy();np.add.at(sums,idx,p.astype(float));np.add.at(counts,idx,1)
    assert (counts>0).all();return (sums/counts[:,None]).astype(np.float32)
def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4);guard()
    out=O/'runtime_audit';out.mkdir();started=time.time()
    table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members'];names=sorted({n for row in table.values() for n in row})
    cached=json.load(open(O/'cached_audit/summary.json'));assert json.load(open(O/'cached_audit/FINISHED.json'))['summary_sha256']==sha(O/'cached_audit/summary.json')
    cfg18=json.load(open(M/'deploy/seven_global_int8/model/candidate.json'));mean,std=cfg18['norm']['mean'],cfg18['norm']['std']
    cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320');labels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv')
    ds=CXRDataset(cache,'valid',labels,None,False,mean,std);assert len(ds)==1422 and len(ds.study_list)==859
    ids=np.asarray(ds.study_list);y=study_labels_from(ds);runtime=np.load(M/'deploy/raw_valid_resume_predictions.npz')
    np.testing.assert_array_equal(ids,runtime['study_ids']);np.testing.assert_array_equal(y,runtime['y'])
    reports={};sources=[];stages={};pathdiff=[];schedules=[]
    for f in range(3):
        old=np.load(M/f'transfer_audit/fold_model_{f}_official_valid.npz');np.testing.assert_array_equal(ids,old['study_ids']);ms={}
        for n in names:
            guard();d=H/f'baseline/fold{f}'/n.split('_')[0];rec=json.load(open(d/'complete.json'));cfg=json.load(open(R/rec['path']))
            assert sha(R/rec['checkpoint'])==rec['checkpoint_sha256'];assert sha(R/rec['path'])==rec['config_sha256'];assert json.load(open(d/'h_protocol.json'))['patient_overlap']==0
            ck=torch.load(R/rec['checkpoint'],map_location='cpu',weights_only=False);net=build_model(cfg['model'],10,False,size=320);_load_ckpt(net,ck['model']);net.cuda().eval();del ck
            ms[n]=predict(net,ds,int(cfg['batch_size']));sources.append(dict(fold=f,member=n,checkpoint_sha256=rec['checkpoint_sha256'],native_norm=[cfg['norm_mean'],cfg['norm_std']],common_norm=[mean,std]));pathdiff.append(dict(fold=f,member=n,max_abs_native_vs_common=float(np.abs(ms[n]-old[n]).max())))
            del net;gc.collect();torch.cuda.empty_cache();print('N2_FOLD_MEMBER_DONE',f,n[:3],flush=True)
        stages[f'fold{f}_common']=ms;reports[f'fold{f}_common']=summaries(y,ms,table);np.savez_compressed(out/f'fold{f}_common.npz',study_ids=ids,y=y,**ms)
    audit=json.load(open(M/'legacy_audit/summary.json'))['models'];full32={};full1={}
    for n in names:
        guard();path=R/audit[n]['source'];assert sha(path)==audit[n]['source_sha256'];ck=torch.load(path,map_location='cpu',weights_only=False);cfg=ck['config'];net=build_model(cfg['model'],10,False,size=320);_load_ckpt(net,ck['model']);net.cuda().eval();del ck
        full32[n]=predict(net,ds,32);full1[n]=predict(net,ds,1)
        pathdiff.append(dict(fold='full',member=n,max_abs_batch32_vs_1=float(np.abs(full32[n]-full1[n]).max()),max_abs_fp32cache1_vs_delivery=float(np.abs(full1[n]-runtime['original_'+n]).max())))
        sources.append(dict(fold='full',member=n,checkpoint_sha256=audit[n]['source_sha256'],common_norm=[mean,std]));del net;gc.collect();torch.cuda.empty_cache();print('N2_FULL_MEMBER_DONE',n[:3],flush=True)
    for name,ms in [('full_fp32_cache32',full32),('full_fp32_cache1',full1)]:
        reports[name]=summaries(y,ms,table,delivery=True);np.savez_compressed(out/(name+'.npz'),study_ids=ids,y=y,**ms)
    # Count actual grouped batches, because its __len__ is an approximation.
    trainlabels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/train.csv');alltr=CXRDataset(cache,'train',trainlabels,None,False,mean,std)
    assert len(alltr)==30344
    split=json.load(open(R/'tests/gpt_oof3_20261029.json'))
    for rec in cached['recipes']:
        n=rec['member'];orig=torch.load(R/audit[n]['source'],map_location='cpu',weights_only=False);cfg=orig['config'];del orig
        for f in [-1,0,1,2]:
            if f<0:tr=alltr;cc=cfg;ep=rec['production_epoch']
            else:cc=json.load(open(R/f'tests/gpt_h_configs/{n.split("_")[0]}_f{f}_baseline.json'));tr=CXRDataset(cache,'train',trainlabels,split['folds'][f]['train_studies'],False,mean,std);ep=rec['folds'][f]['fixed_stop_epoch']
            bs=int(cc['batch_size']);grouped=bool(cc.get('grouped_batch',False));epochs=int(cc['epochs'])
            if grouped:
                sampler=GroupedStudyBatchSampler(tr.study_idx,bs,shuffle=True,seed=int(cc['seed']));steps=[]
                for e in range(1,ep+1):sampler.set_epoch(e);steps.append(sum(1 for _ in sampler))
                nominal=len(sampler)
            else:nominal=len(tr)//bs;steps=[nominal]*ep
            schedules.append(dict(member=n,fold=f,grouped=grouped,images=len(tr),stop_epoch=ep,schedule_epochs=epochs,steps_per_epoch_used_by_schedule=nominal,actual_batches_per_epoch=steps,total_updates=sum(steps),schedule_total_steps=nominal*epochs,accum=cc.get('grad_accum',1)))
    result=dict(reports=reports,path_differences=pathdiff,sources=sources,schedule_audit=schedules,job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),seconds=time.time()-started,code_sha256=sha(Path(__file__)),no_training=True,no_candidate=True,caveat='Same cohort observational diagnostic. Existing production checkpoints were selected with official valid; no independent generalization claim.')
    save(out/'summary.json',result);save(out/'FINISHED.json',dict(summary_sha256=sha(out/'summary.json')))
    print('N2_COMPLETE',json.dumps({k:{q:v[q] for q in ['global_delta','half_delta']} for k,v in reports.items()}),flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:
        (O/f'RUNTIME_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc());raise
