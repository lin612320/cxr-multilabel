"""Frozen peers, paired t02 continuation, full fixed seven-member OOF evaluation."""
import gc,json,os,sys,time,subprocess,traceback,shutil
from pathlib import Path
import numpy as np
import torch
from gpt_n_runtime_audit import R,H,M,O,guard,predict
from gpt_n_cached_audit import save,fuse
from gpt_h_evaluate import sha,score,bootstrap
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model,_load_ckpt,study_labels_from
E=O/'ensemble_aware'

def metrics(y,b,p,fold,groups):
    x=score(y,p,fold,groups);z=score(y,b,fold,groups)
    x.update(delta=x['mean_fold_macro']-z['mean_fold_macro'],fold_deltas=[a['macro']-bb['macro'] for a,bb in zip(x['folds'],z['folds'])],equal_patient_delta=x['equal_patient_pooled_macro']-z['equal_patient_pooled_macro'],bootstrap=bootstrap(y,b,p,fold,groups,500))
    return x

def evaluate(table,names,target):
    meta=np.load(H/'evaluation/full_fusion_oof.npz');ids=meta['study_ids'];y=meta['y'];fold=meta['fold'];groups=meta['groups'];ix={s:i for i,s in enumerate(ids)}
    def read(root,n):
        p=np.full(y.shape,np.nan,np.float32);seen=np.zeros(len(ids),int)
        for f in range(3):
            d=root/f'fold{f}'/n.split('_')[0];rec=json.load(open(d/'complete.json'));assert sha(d/'heldout.npz')==rec['prediction_sha256'];a=np.load(d/'heldout.npz');ind=np.asarray([ix[s] for s in a['study_ids']]);assert (fold[ind]==f).all();np.testing.assert_array_equal(y[ind],a['y']);p[ind]=a['probs'];seen[ind]+=1
        assert (seen==1).all() and np.isfinite(p).all();return p
    members={n:read(H/'baseline',n) for n in names};base=fuse(members,table);np.testing.assert_array_equal(base,meta['baseline']);pred={}
    for arm in ['control','aware']:
        ms=dict(members);ms[target]=read(E/arm,target);pred[arm]=fuse(ms,table)
    reports={arm:metrics(y,base,p,fold,groups) for arm,p in pred.items()};reports['aware_vs_control']=metrics(y,pred['control'],pred['aware'],fold,groups)
    a=reports['aware'];b=reports['aware_vs_control'];ready=a['delta']>=.001 and min(a['fold_deltas'])>0 and a['bootstrap']['mean_fold_macro_ci95'][0]>0 and a['equal_patient_delta']>=0 and b['delta']>0 and b['equal_patient_delta']>=0
    save(E/'summary.json',dict(reports=reports,review_ready=bool(ready),full_baseline_exact=True,table=table,job=os.environ['SLURM_JOB_ID'],caveat='Repeated exploratory OOF. No online prediction; require full30344 production plus same-device official-valid before release.'))
    np.savez_compressed(E/'full_fusion_oof.npz',study_ids=ids,y=y,fold=fold,groups=groups,baseline=base,**pred)
    save(E/'FINISHED.json',dict(summary_sha256=sha(E/'summary.json')))
    if ready:save(E/'FULL_TRAINING_REVIEW_READY.json',dict(summary_sha256=sha(E/'summary.json'),candidate='aware',approval=False))
    print('N3_FULL_FUSION',json.dumps({k:{x:r[x] for x in ['delta','fold_deltas','equal_patient_delta','bootstrap']} for k,r in reports.items()}),flush=True)

def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4);guard();E.mkdir()
    review=json.load(open(O/'N2_REVIEW.json'));assert review['runtime_summary_sha256']==sha(O/'runtime_audit/summary.json') and review['new_mechanism']=='fixed_fusion_aware_t02_continuation'
    subprocess.run([sys.executable,'tests/test_gpt_n_ensemble.py'],check=True)
    table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members'];names=sorted({n for v in table.values() for n in v});target=next(n for n in names if n.startswith('t02_'))
    active=[target in table[f'c{c+1}'] for c in range(10)];assert [i+1 for i,x in enumerate(active) if x]==[1,4,6,8]
    k=np.array([len(table[f'c{c+1}']) if active[c] else 1 for c in range(10)],np.float32)
    peers=sorted({n for c in range(10) if active[c] for n in table[f'c{c+1}'] if n!=target});assert len(peers)==5
    cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320');labels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/train.csv');split=json.load(open(R/'tests/gpt_oof3_20261029.json'));gmdata=np.load(H/'evaluation/full_fusion_oof.npz');gm=dict(zip(gmdata['study_ids'],gmdata['groups']))
    for f in range(3):
        guard();base_rec=json.load(open(H/f'baseline/fold{f}/t02/complete.json'));base_cfg=json.load(open(R/base_rec['path']));assert sha(R/base_rec['checkpoint'])==base_rec['checkpoint_sha256']
        tr_ids=split['folds'][f]['train_studies'];va_ids=split['folds'][f]['val_studies'];assert not {gm[s] for s in tr_ids}&{gm[s] for s in va_ids}
        peer_sum=None;sources=[];recovery=O/'failures/job124218/partial_output';reuse=f==0 and recovery.exists()
        if reuse:
            recovery_record=json.load(open(O/'failures/job124218/recovery.json'));pr=json.load(open(recovery/'peers_fold0.json'));a=recovery/'peers_fold0.npz'
            assert sha(a)==pr['sha256']==recovery_record['peer_prediction_sha256'];assert pr['patient_overlap']==0 and pr['train_images']==20022 and pr['train_only']
            rd=np.load(a);ids=rd['study_ids'];assert set(ids)==set(tr_ids);np.testing.assert_array_equal(rd['k'],k);peer_sum=rd['peer_sum'];sources=pr['sources'];assert sorted(x['member'] for x in sources)==peers
            for item in sources:assert item['checkpoint_sha256']==json.load(open(H/f'baseline/fold0/{item["member"].split("_")[0]}/complete.json'))['checkpoint_sha256']
            ds=CXRDataset(cache,'train',labels,tr_ids,False,base_cfg['norm_mean'],base_cfg['norm_std']);np.testing.assert_array_equal(ids,np.asarray(ds.study_list));print('N3_REUSE_VERIFIED_PEERS',sha(a),flush=True)
        for n in ([] if reuse else peers):
            guard();rec=json.load(open(H/f'baseline/fold{f}/{n.split("_")[0]}/complete.json'));cfg=json.load(open(R/rec['path']));assert sha(R/rec['checkpoint'])==rec['checkpoint_sha256'];assert json.load(open(H/f'baseline/fold{f}/{n.split("_")[0]}/h_protocol.json'))['patient_overlap']==0
            ds=CXRDataset(cache,'train',labels,tr_ids,False,cfg['norm_mean'],cfg['norm_std']);assert len(ds)==[20022,20392,20274][f]
            ck=torch.load(R/rec['checkpoint'],map_location='cpu',weights_only=False);net=build_model(cfg['model'],10,False,size=320);_load_ckpt(net,ck['model']);net.cuda().eval();del ck
            p=predict(net,ds,32)
            if peer_sum is None:peer_sum=np.zeros(p.shape,np.float64);ids=np.asarray(ds.study_list)
            else:np.testing.assert_array_equal(ids,np.asarray(ds.study_list))
            for c in range(10):
                if active[c] and n in table[f'c{c+1}']:peer_sum[:,c]+=p[:,c]
            sources.append(dict(member=n,checkpoint_sha256=rec['checkpoint_sha256'],fold=f,patient_overlap=0));del net;gc.collect();torch.cuda.empty_cache();print('N3_PEER_DONE',f,n[:3],flush=True)
        pp=E/f'peers_fold{f}.npz'
        if reuse:shutil.copy2(recovery/'peers_fold0.npz',pp)
        else:np.savez_compressed(pp,study_ids=ids,peer_sum=peer_sum.astype(np.float32),k=k)
        save(E/f'peers_fold{f}.json',dict(sources=sources,sha256=sha(pp),train_images=len(ds),train_studies=len(ids),patient_overlap=0,train_only=True,reused_verified_failed_job_peer_cache=reuse))
        for arm,beta in [('control',0.),('aware',.5)]:
            guard();out=E/arm/f'fold{f}'/'t02';out.mkdir(parents=True);cfg=dict(base_cfg,pretrained=False,init_from=base_rec['checkpoint'],lr=1e-5,epochs=1,h_stop_epoch=1,warmup_epochs=0,n_beta=beta,n_peers=str(pp.relative_to(R)),n_peers_sha256=sha(pp),n_init_sha256=base_rec['checkpoint_sha256'])
            cp=out/'config.json';save(cp,cfg)
            if arm=='aware':
                cc=json.load(open(E/'control'/f'fold{f}/t02/config.json'));assert {key for key in set(cfg)|set(cc) if cfg.get(key)!=cc.get(key)}=={'n_beta'}
            t=time.time();print('N3_TRAIN_START',f,arm,flush=True)
            with (out/'driver.log').open('w') as log:
                subprocess.run([sys.executable,'-u','tests/gpt_n_ensemble_train.py','--config',str(cp),'--out',str(out),'--run-id',f'N3_t02_f{f}_{arm}','--data-split',str(R/'tests/gpt_oof3_20261029.json'),'--data-dir',str(Path.home()/'projects/cxr-data/extracted'),'--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320')],stdout=log,stderr=subprocess.STDOUT,check=True)
            d=np.load(out/'val_pred.npz');assert int(d['best_epoch'])==1;sums=np.zeros((len(d['study_ids']),10),np.float64);ind=d['img_sidx'];np.add.at(sums,ind,d['img_probs'].astype(float));counts=np.bincount(ind,minlength=len(sums));assert (counts>0).all();np.savez_compressed(out/'heldout.npz',study_ids=d['study_ids'],y=d['labels'],probs=(sums/counts[:,None]).astype(np.float32))
            ck=out/'epoch_01.pth';rec=dict(arm=arm,fold=f,member=target,checkpoint=str(ck.relative_to(R)),checkpoint_sha256=sha(ck),prediction_sha256=sha(out/'heldout.npz'),config_sha256=sha(cp),initial_state_sha256=(out/'h_initial_sha.txt').read_text(),order_sha256=(out/'h_order_sha.txt').read_text(),train_images=json.load(open(out/'h_protocol.json'))['train_images'],minutes=(time.time()-t)/60,job=os.environ['SLURM_JOB_ID'])
            assert json.load(open(out/'n_initial_verified.json'))['exact_all_tensors']
            if arm=='aware':
                cc=json.load(open(E/'control'/f'fold{f}/t02/complete.json'))
                for key in ['initial_state_sha256','order_sha256','train_images']:assert rec[key]==cc[key],key
            save(out/'complete.json',rec);print('N3_TRAIN_COMPLETE',f,arm,rec['minutes'],flush=True)
    evaluate(table,names,target)
if __name__=='__main__':
    try:main()
    except BaseException:
        (O/f'N3_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc());raise
