"""Round Q: four fixed full-data runs, matched controls and original seven-member fusion."""
import gc,json,os,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import yaml
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from gpt_q_policy import DEADLINE,TRAIN_CUTOFF,ORIGINALS,STOPS,PAIRS,guard,full_config,evidence_grade
import gpt_n_runtime_audit as runtime
from gpt_n_cached_audit import save,fuse
from gpt_h_evaluate import sha
from gpt_m_valid_metrics import evaluate
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model,_load_ckpt,study_labels_from
runtime.DEADLINE=DEADLINE
B=R/'results/gpt_20261101_q';OUT=B/'full_screen'
M=R/'results/gpt_20261031_m';N=R/'results/gpt_20261031_n'

def manifest_check(manifest):
    for p,s in manifest.items():assert sha(R/p)==s,p

def predict_checkpoint(path,expected,ds):
    guard();assert sha(path)==expected
    ck=torch.load(path,map_location='cpu',weights_only=False)
    net=build_model(ck['config']['model'],10,False,size=320)
    _load_ckpt(net,ck['model']);del ck
    net.cuda().eval();p=runtime.predict(net,ds,32)
    del net;gc.collect();torch.cuda.empty_cache();return p

def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    torch.set_num_threads(4);guard();OUT.mkdir()
    own=['gpt_q_policy.py','gpt_q_train.py','gpt_q_mechanisms.py','test_gpt_q_mechanisms.py','gpt_q_smoke.py','gpt_q_full_run.py']
    sources=['src/train.py','src/dataset.py','tests/gpt_h_train.py','tests/gpt_n_runtime_audit.py',
             'tests/gpt_n_cached_audit.py','tests/gpt_h_evaluate.py','tests/gpt_m_valid_metrics.py',
             'ops/perclass_w02.json','tests/gpt_oof3_20261029.json','results/gpt_20261101_q/ROUND_Q_PROTOCOL_CN.txt']
    sources += ['tests/'+p for p in own]+list(ORIGINALS.values())
    sources += [f'tests/gpt_q_configs/{m}_{v}.json' for m,v in PAIRS]
    manifest={p:sha(R/p) for p in sources}
    for p in sources:
        subprocess.run(['git','-c','user.name=Codex','-c','user.email=codex@openai.com','ls-files','--error-unmatch',p],check=True,stdout=subprocess.DEVNULL)
    save(OUT/'source_manifest.json',manifest)
    subprocess.run([sys.executable,'tests/test_gpt_q_mechanisms.py'],check=True)
    subprocess.run([sys.executable,'tests/gpt_q_smoke.py','--out',str(OUT/'smoke.json')],check=True)
    smoke=json.load(open(OUT/'smoke.json'));assert smoke['status']=='PASS'
    schedules=json.load(open(N/'runtime_audit/summary.json'))['schedule_audit']
    timing_estimates={}
    for m,v in PAIRS:
        steps=next(x for x in schedules if x['member'].startswith(m+'_') and x['fold']==-1)['actual_batches_per_epoch']
        timing_estimates[m+'_'+v]=sum(steps)*float(smoke['timing'][m+'_'+v]['seconds_per_step'])*1.35/60+3
    admission=dict(estimated_train_and_validation_minutes=timing_estimates,
                   additional_baseline_and_io_minutes=8, deployment_reserve_minutes=45,
                   checked_epoch=time.time(),train_cutoff_epoch=TRAIN_CUTOFF,compute_guard_epoch=DEADLINE)
    save(OUT/'timing_admission.json',admission)
    assert time.time()+(sum(timing_estimates.values())+8)*60<TRAIN_CUTOFF,'Measured full screen cannot preserve deployment window'
    table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
    names=sorted({n for row in table.values() for n in row});assert len(names)==7
    targets={m:next(n for n in names if n.startswith(m+'_')) for m in STOPS}
    audit=json.load(open(M/'legacy_audit/summary.json'))['models']
    norm=json.load(open(M/'deploy/seven_global_int8/model/candidate.json'))['norm']
    assert norm==dict(mean=.492905,std=.293502),norm
    cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320')
    ds=CXRDataset(cache,'valid',load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv'),None,False,norm['mean'],norm['std'])
    assert len(ds)==1422 and len(ds.study_list)==859
    ids=np.asarray(ds.study_list);y=study_labels_from(ds)
    old=np.load(N/'runtime_audit/full_fp32_cache32.npz')
    raw=np.load(M/'deploy/raw_valid_resume_predictions.npz')
    for a in (old,raw):np.testing.assert_array_equal(ids,a['study_ids']);np.testing.assert_array_equal(y,a['y'])
    groups=raw['groups'];members={};baseline_sources=[]
    for n in names:
        p=R/audit[n]['source'];s=audit[n]['source_sha256']
        members[n]=predict_checkpoint(p,s,ds)
        np.testing.assert_array_equal(members[n],old[n])
        baseline_sources.append(dict(member=n,checkpoint=str(p.relative_to(R)),sha256=s))
        print('Q_ORIGINAL_REPRODUCED',n,flush=True)
    baseline=fuse(members,table)
    save(OUT/'baseline_sources.json',baseline_sources)
    np.savez_compressed(OUT/'baseline_same_device.npz',study_ids=ids,y=y,groups=groups,baseline=baseline,**members)
    records={};replacements={};fusions={};reports={}
    # Scheduling estimate uses actual grouped full-data batch counts already audited in N2.
    for member,variant in PAIRS:
        guard();key=member+'_'+variant
        cfgpath=R/f'tests/gpt_q_configs/{key}.json';cfg=json.load(open(cfgpath))
        original=yaml.safe_load((R/ORIGINALS[member]).read_text())
        assert cfg==yaml.safe_load(cfgpath.read_text())==full_config(original,member,variant)
        sched=next(x for x in schedules if x['member']==targets[member] and x['fold']==-1)
        assert sched['stop_epoch']==STOPS[member]
        assert time.time()+max(15,timing_estimates[key])*60<TRAIN_CUTOFF,'No new train too close to deployment reserve'
        d=OUT/key;d.mkdir();started=time.time();print('Q_FULL_TRAIN_START',key,flush=True)
        with (d/'driver.log').open('w') as log:
            subprocess.run([sys.executable,'-u','tests/gpt_q_train.py','--config',str(cfgpath),'--out',str(d),
                            '--run-id','Q_'+key,'--data-split',str(R/'tests/gpt_oof3_20261029.json'),
                            '--data-dir',str(Path.home()/'projects/cxr-data/extracted'),
                            '--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320')],stdout=log,stderr=subprocess.STDOUT,check=True)
        proto=json.load(open(d/'h_protocol.json'));assert proto['train_images']==30344
        assert proto.get('official_valid_patient_overlap',proto.get('patient_overlap'))==0
        oa=json.load(open(d/'q_optimizer_audit.json'))
        assert oa['attempted_batches']==sum(sched['actual_batches_per_epoch'])
        assert oa['successful_optimizer_calls']+oa['amp_skipped_calls']==oa['attempted_batches']
        ck=d/('epoch_%02d.pth'%STOPS[member]);assert ck.exists()
        rec=dict(member=targets[member],short=member,variant=variant,checkpoint=str(ck.relative_to(R)),
                 checkpoint_sha256=sha(ck),prediction_sha256=sha(d/'val_pred.npz'),config_sha256=sha(cfgpath),
                 initial_sha256=(d/'h_initial_sha.txt').read_text(),order_sha256=(d/'h_order_sha.txt').read_text(),
                 protocol=proto,optimizer_audit=oa,loss_audit=json.load(open(d/'q_loss_audit.json')),
                 minutes=(time.time()-started)/60,job=os.environ['SLURM_JOB_ID'])
        if variant!='control':
            for k in ('initial_sha256','order_sha256'):assert rec[k]==records[member+'_control'][k],k
        records[key]=rec;save(d/'complete.json',rec);manifest_check(manifest)
        p=predict_checkpoint(ck,rec['checkpoint_sha256'],ds);replacements[key]=p
        fusions[key]=fuse(dict(members,**{targets[member]:p}),table)
        reports[key+'_vs_original']=evaluate(y,baseline,fusions[key],groups)
        if variant!='control':reports[key+'_vs_control']=evaluate(y,fusions[member+'_control'],fusions[key],groups)
        save(OUT/'partial_reports.json',dict(completed=list(records),reports=reports,not_final=True))
        np.savez_compressed(d/'heldout_official.npz',study_ids=ids,y=y,groups=groups,prob=p,fusion=fusions[key])
        print('Q_FULL_TRAIN_AND_FUSION_DONE',key,rec['minutes'],json.dumps(reports[key+'_vs_original']),flush=True)
    # Only this fixed joint replacement was predeclared; no coefficient or class-member search.
    for key,w,g in [('joint_candidate','w02_prior_ls','g04_lion'),('joint_control','w02_control','g04_control')]:
        fusions[key]=fuse(dict(members,**{targets['w02']:replacements[w],targets['g04']:replacements[g]}),table)
        reports[key+'_vs_original']=evaluate(y,baseline,fusions[key],groups)
    reports['joint_candidate_vs_control']=evaluate(y,fusions['joint_control'],fusions['joint_candidate'],groups)
    grades={key:evidence_grade(reports[key+'_vs_original'],reports[key+'_vs_control']) for key in ('w02_prior_ls','g04_lion','joint_candidate')}
    result=dict(status='COMPLETE',reports=reports,evidence_grades=grades,training=records,
                baseline_sources=baseline_sources,original_N2_reproduction_exact=True,
                source_manifest_sha256=sha(OUT/'source_manifest.json'),initialization_and_order_matched=True,
                common_norm=norm,gpu=torch.cuda.get_device_name(),job=os.environ['SLURM_JOB_ID'],
                no_test_access=True,no_csv=True,requires_separate_deployment_validation=True,
                caveat='Predeclared full-data exploratory screen; repeated official valid, no online claim. Controls and candidate mechanisms have not yet been independently confirmed in patient OOF.')
    np.savez_compressed(OUT/'full_fusion_valid.npz',study_ids=ids,y=y,groups=groups,baseline=baseline,
                        **fusions,**{'replacement_'+k:v for k,v in replacements.items()},**members)
    manifest_check(manifest);save(OUT/'summary.json',result)
    save(OUT/'FINISHED.json',dict(status='COMPLETE',job=os.environ['SLURM_JOB_ID'],summary_sha256=sha(OUT/'summary.json')))
    print('Q_FULL_SCREEN_COMPLETE',json.dumps(grades),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        B.mkdir(exist_ok=True);(B/f'Q_FULL_FAILURE_{os.environ.get("SLURM_JOB_ID","unknown")}.txt').write_text(traceback.format_exc());raise
