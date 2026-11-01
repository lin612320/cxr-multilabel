"""Paired full30344 transfer of the reviewed P1 hidden-feature mixing recipe; no test CSV."""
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
from gpt_p_full_train import R, H
from gpt_p_full_policy import DEADLINE, full_config, check_review, production_gate
import gpt_n_runtime_audit as runtime
from gpt_n_cached_audit import save, fuse
from gpt_h_evaluate import sha
from gpt_m_valid_metrics import evaluate
from src.dataset import CXRCache, CXRDataset, load_label_map
from src.train import build_model, _load_ckpt, study_labels_from

runtime.DEADLINE = H.DEADLINE = DEADLINE
B = R/'results/gpt_20261101_p'
OUT = B/'manifold_full'
N = R/'results/gpt_20261031_n'
M = R/'results/gpt_20261031_m'
ORIGINAL = R/'experiments/batch_20261024_b/configs/k04_convnext_s_320_e25_s42_full.yaml'


def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(4);H.guard()
    assert json.load(open(R/'results/gpt_20261101_o/REGRESSION_PASS.json'))['status']=='PASS'
    prior=B/'manifold/evaluation/summary.json'
    evidence=json.load(open(prior));review=json.load(open(B/'manifold/PRODUCTION_REVIEW.json'))
    check_review(evidence,sha(prior),review)
    assert json.load(open(B/'manifold/FINISHED.json'))['summary_sha256']==sha(prior)
    rows=json.load(open(B/'manifold/paired_complete.json'));assert len(rows)==6
    assert [(row['arm'],row['fold']) for row in rows]==[(a,f) for a in ['identity','manifold'] for f in range(3)]
    for row in rows:
        assert sha(R/row['checkpoint'])==row['checkpoint_sha256']
        pred=B/f"manifold/{row['arm']}/fold{row['fold']}/k04/heldout.npz"
        config=R/f"tests/gpt_p_configs/{row['arm']}_f{row['fold']}.json"
        assert sha(pred)==row['prediction_sha256'] and sha(config)==row['config_sha256']
        assert row['patient_overlap']==0
    for path,digest in json.load(open(B/'manifold/source_manifest.json')).items():assert sha(R/path)==digest,path
    needed=max(40,max(row['minutes'] for row in rows)*2*1.6*1.1+15)
    assert time.time()+needed*60 < DEADLINE, ('Insufficient paired production/deployment reserve',needed)
    subprocess.run([sys.executable,'tests/test_gpt_p_full_policy.py'],check=True)
    OUT.mkdir()
    source_paths=['src/train.py','src/dataset.py','tests/gpt_h_train.py','tests/gpt_n4_train.py',
                  'tests/gpt_o_train.py','tests/gpt_o_policy.py','tests/gpt_p_train.py','tests/gpt_p_mix.py','tests/gpt_p_policy.py',
                  'tests/gpt_p_full_train.py','tests/gpt_p_full_policy.py','tests/gpt_p_full_run.py',
                  'tests/test_gpt_p_full_policy.py','tests/gpt_n_runtime_audit.py',
                  'tests/gpt_m_valid_metrics.py','ops/perclass_w02.json',
                  'tests/gpt_p_full_configs/identity.json','tests/gpt_p_full_configs/manifold.json']
    manifest={p:sha(R/p) for p in source_paths}
    for p in source_paths:subprocess.run(['git','ls-files','--error-unmatch',p],check=True,stdout=subprocess.DEVNULL)
    save(OUT/'source_manifest.json',manifest)
    original=yaml.safe_load(ORIGINAL.read_text());records={}
    for arm,project in [('identity',False),('manifold',True)]:
        H.guard();cfgpath=R/f'tests/gpt_p_full_configs/{arm}.json';cfg=json.load(open(cfgpath))
        assert cfg==yaml.safe_load(cfgpath.read_text())==full_config(original,project)
        d=OUT/arm;d.mkdir();start=time.time()
        print('P1_FULL_START',arm,flush=True)
        with (d/'driver.log').open('w') as log:
            subprocess.run([sys.executable,'-u','tests/gpt_p_full_train.py','--config',str(cfgpath),
                            '--out',str(d),'--run-id','P1full_'+arm,'--data-split',
                            str(R/'tests/gpt_oof3_20261029.json'),'--data-dir',
                            str(Path.home()/'projects/cxr-data/extracted'),'--cache-dir',
                            str(Path.home()/'projects/cxr-cache/v1_320')],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        proto=json.load(open(d/'h_protocol.json'));assert proto['train_images']==30344
        ck=d/'epoch_07.pth';assert ck.exists()
        rec=dict(checkpoint=str(ck.relative_to(R)),checkpoint_sha256=sha(ck),config_sha256=sha(cfgpath),
                 initial_sha256=(d/'h_initial_sha.txt').read_text(),order_sha256=(d/'h_order_sha.txt').read_text(),
                 protocol=proto,setup=json.load(open(d/'p_setup.json')),
                 optimizer_audit=json.load(open(d/'p_training_audit.json')),minutes=(time.time()-start)/60)
        assert proto['official_valid_patient_overlap']==0
        assert rec['optimizer_audit']['attempted_batches']==6636
        assert bool(rec['optimizer_audit']['mixed_batches'])==project
        rec['checkpoint_file_bytes']=ck.stat().st_size
        save(d/'complete.json',rec);records[arm]=rec
        print('P1_FULL_TRAIN_COMPLETE',arm,rec['minutes'],flush=True)
    for key in ['initial_sha256','order_sha256']:assert records['identity'][key]==records['manifold'][key],key
    assert records['identity']['optimizer_audit']['private_rng_event_sha256']==records['manifold']['optimizer_audit']['private_rng_event_sha256']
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
    for n in names+['identity','manifold']:
        H.guard();is_new=n in records
        p=R/records[n]['checkpoint'] if is_new else R/audit[n]['source']
        expected=records[n]['checkpoint_sha256'] if is_new else audit[n]['source_sha256'];assert sha(p)==expected
        ck=torch.load(p,map_location='cpu',weights_only=False);net=build_model(ck['config']['model'],10,False,size=320);_load_ckpt(net,ck['model']);net.cuda().eval();del ck
        probs=runtime.predict(net,ds,32)
        if is_new:replacements[n]=probs
        else:
            np.testing.assert_array_equal(probs,old[n])
            members[n]=probs;reproduction[n]=0.0
        sources.append(dict(member=n,checkpoint=str(p.relative_to(R)),sha256=expected,file_bytes=p.stat().st_size))
        del net;gc.collect();torch.cuda.empty_cache();print('P1_VALID_MEMBER_COMPLETE',n,flush=True)
    base=fuse(members,table);fused={arm:fuse(dict(members,**{target:p}),table) for arm,p in replacements.items()}
    reports={arm+'_vs_original':evaluate(y,base,p,groups) for arm,p in fused.items()}
    reports['manifold_vs_identity']=evaluate(y,fused['identity'],fused['manifold'],groups)
    eligible=production_gate(reports['manifold_vs_original'],reports['manifold_vs_identity'])
    result=dict(reports=reports,training=records,sources=sources,source_manifest_verified=True,
                initialization_and_order_matched=True,private_mix_draws_matched=True,common_norm=norm,batch_size=32,gpu=torch.cuda.get_device_name(),
                prior_N2_member_max_abs_diff=reproduction,prior_summary_sha256=sha(prior),
                deployment_review_eligible=eligible,no_test_access=True,no_test_csv=True,recommend_submission=False,
                caveat='Selected exploratory paired OOF branch; official valid repeatedly reused. Raw deployment, deployed total file bytes and latency review still required. Training checkpoint bytes are not deployed model size; no online guarantee.')
    np.savez_compressed(OUT/'full_fusion_valid.npz',study_ids=ids,y=y,groups=groups,baseline=base,
                        identity=fused['identity'],manifold=fused['manifold'],
                        replacement_identity=replacements['identity'],replacement_manifold=replacements['manifold'],**members)
    save(OUT/'summary.json',result);save(OUT/'FINISHED.json',dict(summary_sha256=sha(OUT/'summary.json'),job=os.environ['SLURM_JOB_ID']))
    if eligible:save(OUT/'DEPLOYMENT_REVIEW_READY.json',dict(summary_sha256=sha(OUT/'summary.json'),approval=False))
    print('P1_FULL_FUSION_RESULT',json.dumps({k:{a:r[a] for a in ['delta','equal_patient_delta']} for k,r in reports.items()}),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException:
        (B/f'P1_FULL_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc());raise
