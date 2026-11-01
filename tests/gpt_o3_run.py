"""Paired full-data attempted-step transfer experiment; no new OOF or test CSV."""
import gc
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import torch
import yaml
from gpt_o3_train import R, H
from gpt_o3_policy import DEADLINE, full_config, worth_deployment_review, O1_SUMMARY_SHA, ATTEMPTS
import gpt_n_runtime_audit as runtime
from gpt_n_cached_audit import save, fuse
from gpt_h_evaluate import sha
from gpt_m_valid_metrics import evaluate
from src.dataset import CXRCache, CXRDataset, load_label_map
from src.train import build_model, _load_ckpt, study_labels_from

runtime.DEADLINE = H.DEADLINE = DEADLINE
B = R/'results/gpt_20261101_o'
OUT = B/'budget_full'
N = R/'results/gpt_20261031_n'
M = R/'results/gpt_20261031_m'
ORIGINAL = R/'experiments/batch_20261024_b/configs/k04_convnext_s_320_e25_s42_full.yaml'


def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(4);H.guard()
    assert json.load(open(B/'REGRESSION_PASS.json'))['status']=='PASS'
    prior=B/'spectral_full/summary.json'
    assert sha(prior)==O1_SUMMARY_SHA
    assert json.load(open(B/'O1_FINAL_REVIEW.json'))['decision']=='HOLD'
    assert json.load(open(B/'window/FINISHED.json'))['status']=='NOT_TRAINED_PIXEL_GATE'
    prior_control=json.load(open(prior))['training']['control']
    assert time.time()+45*60 < DEADLINE, 'Reserve complete paired training and validation'
    subprocess.run([sys.executable,'tests/test_gpt_o3_protocol.py'],check=True)
    OUT.mkdir()
    source_paths=['src/train.py','tests/gpt_h_train.py','tests/gpt_n4_train.py',
                  'tests/gpt_o_train.py','tests/gpt_o_policy.py',
                  'tests/gpt_o3_train.py','tests/gpt_o3_policy.py','tests/gpt_o3_run.py',
                  'tests/test_gpt_o3_protocol.py','tests/gpt_n_runtime_audit.py',
                  'tests/gpt_m_valid_metrics.py','ops/perclass_w02.json',
                  'tests/gpt_o3_configs/stop_only.json','tests/gpt_o3_configs/align_lr.json']
    manifest={p:sha(R/p) for p in source_paths}
    for p in source_paths:subprocess.run(['git','ls-files','--error-unmatch',p],check=True,stdout=subprocess.DEVNULL)
    save(OUT/'source_manifest.json',manifest)
    original=yaml.safe_load(ORIGINAL.read_text());records={}
    for arm in ['stop_only','align_lr']:
        H.guard();cfgpath=R/f'tests/gpt_o3_configs/{arm}.json';cfg=json.load(open(cfgpath))
        assert cfg==yaml.safe_load(cfgpath.read_text())==full_config(original,arm)
        d=OUT/arm;d.mkdir();start=time.time()
        print('O3_FULL_START',arm,flush=True)
        with (d/'driver.log').open('w') as log:
            subprocess.run([sys.executable,'-u','tests/gpt_o3_train.py','--config',str(cfgpath),
                            '--out',str(d),'--run-id','O3_'+arm,'--data-split',
                            str(R/'tests/gpt_oof3_20261029.json'),'--data-dir',
                            str(Path.home()/'projects/cxr-data/extracted'),'--cache-dir',
                            str(Path.home()/'projects/cxr-cache/v1_320')],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        proto=json.load(open(d/'h_protocol.json'));assert proto['train_images']==30344
        ck=d/'epoch_05.pth';assert ck.exists()
        rec=dict(checkpoint=str(ck.relative_to(R)),checkpoint_sha256=sha(ck),config_sha256=sha(cfgpath),
                 initial_sha256=(d/'h_initial_sha.txt').read_text(),order_sha256=(d/'h_order_sha.txt').read_text(),
                 protocol=proto,
                 optimizer_audit=json.load(open(d/'o3_optimizer_audit.json')),minutes=(time.time()-start)/60)
        assert rec['optimizer_audit']['attempted_batches']==ATTEMPTS and rec['optimizer_audit']['unique_train_images_seen']==30344
        save(d/'complete.json',rec);records[arm]=rec
        print('O3_FULL_TRAIN_COMPLETE',arm,rec['minutes'],flush=True)
    for key in ['initial_sha256','order_sha256']:assert records['stop_only'][key]==records['align_lr'][key],key
    for p,digest in manifest.items():assert sha(R/p)==digest,p
    table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
    names=sorted({n for row in table.values() for n in row});assert len(names)==7
    target=next(n for n in names if n.startswith('k04_'))
    audit=json.load(open(M/'legacy_audit/summary.json'))['models']
    norm=json.load(open(M/'deploy/seven_global_int8/model/candidate.json'))['norm']
    cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320')
    labels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv')
    ds=CXRDataset(cache,'valid',labels,None,False,norm['mean'],norm['std'])
    assert len(ds)==1422 and len(ds.study_list)==859
    ids=np.asarray(ds.study_list);y=study_labels_from(ds)
    raw=np.load(M/'deploy/raw_valid_resume_predictions.npz');np.testing.assert_array_equal(ids,raw['study_ids']);np.testing.assert_array_equal(y,raw['y']);groups=raw['groups']
    old=np.load(N/'runtime_audit/full_fp32_cache32.npz');np.testing.assert_array_equal(ids,old['study_ids'])
    members={};replacements={};sources=[];reproduction={}
    for n in names+['stop_only','align_lr','prior_control']:
        H.guard();is_new=n in records or n=='prior_control';record=prior_control if n=='prior_control' else records.get(n)
        p=R/record['checkpoint'] if is_new else R/audit[n]['source']
        expected=record['checkpoint_sha256'] if is_new else audit[n]['source_sha256'];assert sha(p)==expected
        ck=torch.load(p,map_location='cpu',weights_only=False);net=build_model(ck['config']['model'],10,False,size=320);_load_ckpt(net,ck['model']);net.cuda().eval();del ck
        probs=runtime.predict(net,ds,32)
        if is_new:replacements[n]=probs
        else:members[n]=probs;reproduction[n]=float(np.abs(probs-old[n]).max())
        sources.append(dict(member=n,checkpoint=str(p.relative_to(R)),sha256=expected))
        del net;gc.collect();torch.cuda.empty_cache();print('O3_VALID_MEMBER_COMPLETE',n,flush=True)
    base=fuse(members,table);fused={arm:fuse(dict(members,**{target:p}),table) for arm,p in replacements.items()}
    reports={arm+'_vs_original':evaluate(y,base,p,groups) for arm,p in fused.items()}
    for arm in ['stop_only','align_lr']:reports[arm+'_vs_prior_control']=evaluate(y,fused['prior_control'],fused[arm],groups)
    reports['align_lr_vs_stop_only']=evaluate(y,fused['stop_only'],fused['align_lr'],groups)
    eligible=[arm for arm in ['stop_only','align_lr'] if worth_deployment_review(reports[arm+'_vs_original'],reports[arm+'_vs_prior_control'])]
    result=dict(reports=reports,training=records,sources=sources,source_manifest_verified=True,
                initialization_and_order_matched=True,common_norm=norm,batch_size=32,gpu=torch.cuda.get_device_name(),
                prior_N2_member_max_abs_diff=reproduction,prior_summary_sha256=sha(prior),
                deployment_review_eligible=eligible,no_test_access=True,no_test_csv=True,recommend_submission=False,
                caveat='Full-data transfer experiment. Historical H OOF reused unchanged; no new OOF gain. Repeated official valid and two prospective candidates remain exploratory. Historical H successful steps unknown.')
    np.savez_compressed(OUT/'full_fusion_valid.npz',study_ids=ids,y=y,groups=groups,baseline=base,
                        **fused,**{'replacement_'+k:v for k,v in replacements.items()},**members)
    save(OUT/'summary.json',result);save(OUT/'FINISHED.json',dict(summary_sha256=sha(OUT/'summary.json'),job=os.environ['SLURM_JOB_ID']))
    if eligible:save(OUT/'DEPLOYMENT_REVIEW_READY.json',dict(summary_sha256=sha(OUT/'summary.json'),candidates=eligible,approval=False))
    print('O3_FULL_FUSION_RESULT',json.dumps({k:{a:r[a] for a in ['delta','equal_patient_delta']} for k,r in reports.items()}),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        (B/f'O3_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc());raise
