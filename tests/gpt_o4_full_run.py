"""Paired full30344 transfer of the reviewed O4 gradient recipe; no test CSV."""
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
from gpt_o4_full_train import R, H
from gpt_o4_full_policy import DEADLINE, full_config, check_review, production_gate
import gpt_n_runtime_audit as runtime
from gpt_n_cached_audit import save, fuse
from gpt_h_evaluate import sha
from gpt_m_valid_metrics import evaluate
from src.dataset import CXRCache, CXRDataset, load_label_map
from src.train import build_model, _load_ckpt, study_labels_from

runtime.DEADLINE = H.DEADLINE = DEADLINE
B = R/'results/gpt_20261101_o'
OUT = B/'pcgrad_full'
N = R/'results/gpt_20261031_n'
M = R/'results/gpt_20261031_m'
ORIGINAL = R/'experiments/batch_20261024_b/configs/k04_convnext_s_320_e25_s42_full.yaml'


def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(4);H.guard()
    assert json.load(open(B/'REGRESSION_PASS.json'))['status']=='PASS'
    prior=B/'pcgrad/evaluation/summary.json'
    evidence=json.load(open(prior));review=json.load(open(B/'pcgrad/PRODUCTION_REVIEW.json'))
    check_review(evidence,sha(prior),review)
    assert json.load(open(B/'pcgrad/FINISHED.json'))['summary_sha256']==sha(prior)
    rows=json.load(open(B/'pcgrad/paired_complete.json'));assert len(rows)==6
    for row in rows:
        assert sha(R/row['checkpoint'])==row['checkpoint_sha256']
        assert row['patient_overlap']==0
    for path,digest in json.load(open(B/'pcgrad/source_manifest.json')).items():assert sha(R/path)==digest,path
    needed=max(row['minutes'] for row in rows)*2*1.6*1.1+15
    assert time.time()+needed*60 < DEADLINE, ('Insufficient paired production/deployment reserve',needed)
    subprocess.run([sys.executable,'tests/test_gpt_o4_full_policy.py'],check=True)
    OUT.mkdir()
    source_paths=['src/train.py','src/dataset.py','tests/gpt_h_train.py','tests/gpt_n4_train.py',
                  'tests/gpt_o_train.py','tests/gpt_o_policy.py','tests/gpt_o4_train.py','tests/gpt_o4_pcgrad.py',
                  'tests/gpt_o4_full_train.py','tests/gpt_o4_full_policy.py','tests/gpt_o4_full_run.py',
                  'tests/test_gpt_o4_full_policy.py','tests/gpt_n_runtime_audit.py',
                  'tests/gpt_m_valid_metrics.py','ops/perclass_w02.json',
                  'tests/gpt_o4_full_configs/split_bce.json','tests/gpt_o4_full_configs/pcgrad.json']
    manifest={p:sha(R/p) for p in source_paths}
    for p in source_paths:subprocess.run(['git','ls-files','--error-unmatch',p],check=True,stdout=subprocess.DEVNULL)
    save(OUT/'source_manifest.json',manifest)
    original=yaml.safe_load(ORIGINAL.read_text());records={}
    for arm,project in [('split_bce',False),('pcgrad',True)]:
        H.guard();cfgpath=R/f'tests/gpt_o4_full_configs/{arm}.json';cfg=json.load(open(cfgpath))
        assert cfg==yaml.safe_load(cfgpath.read_text())==full_config(original,project)
        d=OUT/arm;d.mkdir();start=time.time()
        print('O4_FULL_START',arm,flush=True)
        with (d/'driver.log').open('w') as log:
            subprocess.run([sys.executable,'-u','tests/gpt_o4_full_train.py','--config',str(cfgpath),
                            '--out',str(d),'--run-id','O4full_'+arm,'--data-split',
                            str(R/'tests/gpt_oof3_20261029.json'),'--data-dir',
                            str(Path.home()/'projects/cxr-data/extracted'),'--cache-dir',
                            str(Path.home()/'projects/cxr-cache/v1_320')],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        proto=json.load(open(d/'h_protocol.json'));assert proto['train_images']==30344
        ck=d/'epoch_07.pth';assert ck.exists()
        rec=dict(checkpoint=str(ck.relative_to(R)),checkpoint_sha256=sha(ck),config_sha256=sha(cfgpath),
                 initial_sha256=(d/'h_initial_sha.txt').read_text(),order_sha256=(d/'h_order_sha.txt').read_text(),
                 protocol=proto,loss_audit=json.load(open(d/'o4_first_loss.json')),
                 optimizer_audit=json.load(open(d/'o4_gradient_audit.json')),minutes=(time.time()-start)/60)
        assert proto['official_valid_patient_overlap']==0
        assert rec['optimizer_audit']['attempted']==6636
        assert bool(rec['optimizer_audit']['projected_batches'])==project
        save(d/'complete.json',rec);records[arm]=rec
        print('O4_FULL_TRAIN_COMPLETE',arm,rec['minutes'],flush=True)
    for key in ['initial_sha256','order_sha256']:assert records['split_bce'][key]==records['pcgrad'][key],key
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
    for n in names+['split_bce','pcgrad']:
        H.guard();is_new=n in records
        p=R/records[n]['checkpoint'] if is_new else R/audit[n]['source']
        expected=records[n]['checkpoint_sha256'] if is_new else audit[n]['source_sha256'];assert sha(p)==expected
        ck=torch.load(p,map_location='cpu',weights_only=False);net=build_model(ck['config']['model'],10,False,size=320);_load_ckpt(net,ck['model']);net.cuda().eval();del ck
        probs=runtime.predict(net,ds,32)
        if is_new:replacements[n]=probs
        else:members[n]=probs;reproduction[n]=float(np.abs(probs-old[n]).max())
        sources.append(dict(member=n,checkpoint=str(p.relative_to(R)),sha256=expected))
        del net;gc.collect();torch.cuda.empty_cache();print('O4_VALID_MEMBER_COMPLETE',n,flush=True)
    base=fuse(members,table);fused={arm:fuse(dict(members,**{target:p}),table) for arm,p in replacements.items()}
    reports={arm+'_vs_original':evaluate(y,base,p,groups) for arm,p in fused.items()}
    reports['pcgrad_vs_split_bce']=evaluate(y,fused['split_bce'],fused['pcgrad'],groups)
    eligible=production_gate(reports['pcgrad_vs_original'],reports['pcgrad_vs_split_bce'])
    result=dict(reports=reports,training=records,sources=sources,source_manifest_verified=True,
                initialization_and_order_matched=True,common_norm=norm,batch_size=32,gpu=torch.cuda.get_device_name(),
                prior_N2_member_max_abs_diff=reproduction,prior_summary_sha256=sha(prior),
                deployment_review_eligible=eligible,no_test_access=True,no_test_csv=True,recommend_submission=False,
                caveat='Selected exploratory paired OOF branch; official valid repeatedly reused. Raw deployment, real file bytes and latency review still required; no online guarantee.')
    np.savez_compressed(OUT/'full_fusion_valid.npz',study_ids=ids,y=y,groups=groups,baseline=base,
                        split_bce=fused['split_bce'],pcgrad=fused['pcgrad'],
                        replacement_split_bce=replacements['split_bce'],replacement_pcgrad=replacements['pcgrad'],**members)
    save(OUT/'summary.json',result);save(OUT/'FINISHED.json',dict(summary_sha256=sha(OUT/'summary.json'),job=os.environ['SLURM_JOB_ID']))
    if eligible:save(OUT/'DEPLOYMENT_REVIEW_READY.json',dict(summary_sha256=sha(OUT/'summary.json'),approval=False))
    print('O4_FULL_FUSION_RESULT',json.dumps({k:{a:r[a] for a in ['delta','equal_patient_delta']} for k,r in reports.items()}),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        (B/f'O4_FULL_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc());raise
