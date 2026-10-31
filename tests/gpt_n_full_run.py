"""Requires explicit SHA-bound review of finished N3; never emits test CSV."""
import gc,json,os,sys,time,subprocess,traceback
from pathlib import Path
import numpy as np
import torch
from gpt_n_runtime_audit import R,H,M,O,guard,predict,DEADLINE
from gpt_n_cached_audit import save,fuse
from gpt_h_evaluate import sha
from gpt_m_valid_metrics import evaluate
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model,_load_ckpt,study_labels_from

def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4);guard()
    E=O/'ensemble_aware';review=json.load(open(E/'PRODUCTION_REVIEW.json'));s=json.load(open(E/'summary.json'));assert review['summary_sha256']==sha(E/'summary.json')==json.load(open(E/'FINISHED.json'))['summary_sha256'];assert review['approve_fixed_recipe_full30344'] is True and s['review_ready'];assert time.time()+30*60<DEADLINE,'Reserve full inference and review time'
    out=O/'full_production';out.mkdir();table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members'];names=sorted({n for v in table.values() for n in v});target=next(n for n in names if n.startswith('t02_'));active=[target in table[f'c{c+1}'] for c in range(10)];k=np.array([len(table[f'c{c+1}']) if active[c] else 1 for c in range(10)],np.float32);peers={n for c in range(10) if active[c] for n in table[f'c{c+1}'] if n!=target}
    audit=json.load(open(M/'legacy_audit/summary.json'))['models'];norm=json.load(open(M/'deploy/seven_global_int8/model/candidate.json'))['norm'];cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320');data=Path.home()/'projects/cxr-data/extracted/cxr_first'
    tr=CXRDataset(cache,'train',load_label_map(data/'train.csv'),None,False,norm['mean'],norm['std']);va=CXRDataset(cache,'valid',load_label_map(data/'valid.csv'),None,False,norm['mean'],norm['std']);assert len(tr)==30344 and len(va.study_list)==859
    peer_sum=np.zeros((len(tr.study_list),10),np.float64);base_members={};sources=[]
    for n in names:
        guard();source=R/audit[n]['source'];assert sha(source)==audit[n]['source_sha256'];ck=torch.load(source,map_location='cpu',weights_only=False);cfg=ck['config'];net=build_model(cfg['model'],10,False,size=320);_load_ckpt(net,ck['model']);net.cuda().eval();del ck
        base_members[n]=predict(net,va,32)
        if n in peers:
            p=predict(net,tr,32)
            for c in range(10):
                if active[c] and n in table[f'c{c+1}']:peer_sum[:,c]+=p[:,c]
        if n==target:base_cfg=cfg
        sources.append(dict(member=n,source=str(source.relative_to(R)),sha256=audit[n]['source_sha256']));del net;gc.collect();torch.cuda.empty_cache();print('N_FULL_PEER_BASELINE_DONE',n[:3],flush=True)
    pp=out/'peers_full.npz';np.savez_compressed(pp,study_ids=np.asarray(tr.study_list),peer_sum=peer_sum.astype(np.float32),k=k);save(out/'sources.json',sources)
    vy=study_labels_from(va);base=fuse(base_members,table);ids=np.asarray(va.study_list);raw=np.load(M/'deploy/raw_valid_resume_predictions.npz');np.testing.assert_array_equal(ids,raw['study_ids']);np.testing.assert_array_equal(vy,raw['y']);groups=raw['groups']
    np.savez_compressed(out/'baseline_same_job.npz',study_ids=ids,y=vy,groups=groups,baseline=base,**base_members);pred={};records={}
    for arm,beta in [('control',0.),('aware',.5)]:
        guard();d=out/arm;d.mkdir();cfg=dict(base_cfg,pretrained=False,init_from=audit[target]['source'],valid_official=True,norm_mean=norm['mean'],norm_std=norm['std'],lr=1e-5,epochs=1,h_stop_epoch=1,h_patient_power=0.,warmup_epochs=0,n_beta=beta,n_peers=str(pp.relative_to(R)),n_peers_sha256=sha(pp),n_init_sha256=audit[target]['source_sha256']);cp=d/'config.json';save(cp,cfg)
        if arm=='aware':
            cc=json.load(open(out/'control/config.json'));assert {key for key in set(cfg)|set(cc) if cfg.get(key)!=cc.get(key)}=={'n_beta'}
        with (d/'driver.log').open('w') as log:
            subprocess.run([sys.executable,'-u','tests/gpt_n_full_train.py','--config',str(cp),'--out',str(d),'--run-id','N_full_'+arm,'--data-split',str(R/'tests/gpt_oof3_20261029.json'),'--data-dir',str(data.parent),'--cache-dir',str(cache.root) if hasattr(cache,'root') else str(Path.home()/'projects/cxr-cache/v1_320')],stdout=log,stderr=subprocess.STDOUT,check=True)
        a=np.load(d/'val_pred.npz');assert int(a['best_epoch'])==1;np.testing.assert_array_equal(a['study_ids'],ids);np.testing.assert_array_equal(a['labels'],vy);sums=np.zeros(vy.shape,np.float64);ind=a['img_sidx'];np.add.at(sums,ind,a['img_probs'].astype(float));count=np.bincount(ind,minlength=len(ids));p=(sums/count[:,None]).astype(np.float32);ms=dict(base_members);ms[target]=p;pred[arm]=fuse(ms,table)
        rec=dict(initial_sha256=(d/'h_initial_sha.txt').read_text(),order_sha256=(d/'h_order_sha.txt').read_text(),train_images=json.load(open(d/'h_protocol.json'))['train_images'],checkpoint_sha256=sha(d/'epoch_01.pth'),prediction_sha256=sha(d/'val_pred.npz'),config_sha256=sha(cp));assert rec['train_images']==30344 and json.load(open(d/'n_initial_verified.json'))['exact_all_tensors'];records[arm]=rec;save(d/'complete.json',rec)
    for key in ['initial_sha256','order_sha256','train_images']:assert records['aware'][key]==records['control'][key]
    reports={arm:evaluate(vy,base,p,groups) for arm,p in pred.items()};reports['aware_vs_control']=evaluate(vy,pred['control'],pred['aware'],groups);save(out/'summary.json',dict(reports=reports,sources=sources,training=records,job=os.environ['SLURM_JOB_ID'],device=torch.cuda.get_device_name(),oof_summary_sha256=sha(E/'summary.json'),no_test_csv=True,requires_separate_deployment_validation=True));np.savez_compressed(out/'full_fusion_valid.npz',study_ids=ids,y=vy,groups=groups,baseline=base,**pred);save(out/'FINISHED.json',dict(summary_sha256=sha(out/'summary.json')));print('N_FULL_COMPLETE',json.dumps({k:v['delta'] for k,v in reports.items()}),flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:
        (O/f'FULL_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc());raise
