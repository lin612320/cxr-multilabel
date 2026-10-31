"""Prepare full-data replacement weights only after an explicit evidence review file.

This does not generate or recommend a competition CSV. Deployment review follows.
"""
import argparse,os,sys,json,time,subprocess,hashlib
from pathlib import Path
import torch
import yaml
from gpt_l_train import R,SPEC,DEADLINE
from gpt_h_run import digest

CONFIGS={
    'w02':'experiments/batch_20261108_a/configs/w02_convnextbase_full_e10_grouped_hflip_s7.yaml',
    'k04':'experiments/batch_20261024_b/configs/k04_convnext_s_320_e25_s42_full.yaml',
}
ENDPOINTS={'w02':6,'k04':7}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--review',required=True);args=ap.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4)
    review_path=Path(args.review).resolve();review=json.load(open(review_path))
    assert review['decision']=='RUN_FULL30344_REVIEW_NOT_SUBMISSION'
    family=review['family'];candidate=review['candidate'];assert family in ('mixstyle','l2')
    evidence=R/('results/gpt_20261031_l/evaluation/summary.json' if family=='mixstyle' else 'results/gpt_20261031_l/l2/evaluation/summary.json')
    assert digest(evidence)==review['evidence_sha256']
    e=json.load(open(evidence));assert e['baseline_exact_match'] and candidate in e['promising_for_full_training']
    v=e['candidates'][candidate]
    assert v['mean_fold_delta']>=.001 and min(v['fold_deltas'])>0 and v['bootstrap']['mean_fold_macro_ci95'][0]>0 and v['equal_patient_pooled_delta']>=0
    if family=='mixstyle':
        options={'mixstyle_replace_w02':['w02'],'mixstyle_replace_k04':['k04'],'mixstyle_cumulative_w02_k04':['w02','k04']}
        shorts=options[candidate];recipe='mixstyle'
    else:
        assert candidate in ('paired_bce','rdrop');shorts=['k04'];recipe=candidate
    assert review['members']==shorts
    O=R/'results/gpt_20261031_l/production'/candidate;O.mkdir(parents=True,exist_ok=True)
    assert not (O/'STARTED.json').exists(),'Never overwrite partial production; audit first'
    # Historical fold runtimes scale by full training size; reserve inference time.
    h=R/'results/gpt_20261030_h/baseline/fold0'
    need=sum(json.load(open(h/s/'complete.json'))['minutes'] for s in shorts)*1.6*(1.8 if family=='l2' else 1.2)*60
    assert time.time()+need+15*60<DEADLINE,'Insufficient time for production plus official validation'
    (O/'STARTED.json').write_text(json.dumps(dict(review_sha256=digest(review_path),at=time.time(),job=os.environ['SLURM_JOB_ID'],recipe=recipe),indent=2))
    rows=[]
    for short in shorts:
        original=R/CONFIGS[short];cfg=yaml.safe_load(original.read_text())
        assert cfg['valid_official'] and cfg['pretrained'] and not cfg.get('init_from')
        assert cfg['epochs']=={'w02':10,'k04':25}[short]
        cfg.update(h_stop_epoch=ENDPOINTS[short],h_patient_power=0.,save_all_epochs=True)
        if family=='mixstyle':cfg['l_mixstyle']=SPEC
        else:cfg['l2_alpha']=0. if candidate=='paired_bce' else 1.
        out=O/short;out.mkdir()
        config=R/f'tests/gpt_l_production_configs/{recipe}_{short}.json'
        assert config.exists(), 'Prepare and git-track the exact production config before launching'
        text=config.read_text();assert yaml.safe_load(text)==json.loads(text)==cfg
        tracked=subprocess.check_output(['git','ls-files','--error-unmatch',str(config.relative_to(R))],text=True)
        assert tracked.strip()==str(config.relative_to(R))
        (out/'config_snapshot.json').write_text(text)
        with (out/'driver.log').open('w') as log:
            subprocess.run([sys.executable,'-u','tests/gpt_l_production_train.py',recipe,'--config',str(config),'--out',str(out),
                '--run-id',f'L_FULL_{candidate}_{short}','--data-dir',str(Path.home()/'projects/cxr-data/extracted'),
                '--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320')],stdout=log,stderr=subprocess.STDOUT,check=True)
        report=json.load(open(out/'h_protocol.json'));assert report['train_images']==30344
        audit=json.load(open(out/('l_training_integrity.json' if recipe=='mixstyle' else 'l2_training_integrity.json')));assert all(audit.values())
        ckpt=out/f'epoch_{ENDPOINTS[short]:02d}.pth';assert ckpt.exists()
        rec=dict(short=short,recipe=recipe,train_images=30344,original_config=CONFIGS[short],original_config_sha256=digest(original),
            config_sha256=digest(config),checkpoint=str(ckpt.relative_to(R)),checkpoint_sha256=digest(ckpt),
            initial_sha256=(out/'h_initial_sha.txt').read_text(),order_sha256=(out/'h_order_sha.txt').read_text(),
            job=os.environ['SLURM_JOB_ID'],status='TRAINED_PENDING_FULL_FUSION_DEPLOY_REVIEW')
        (out/'complete.json').write_text(json.dumps(rec,indent=2));rows.append(rec)
    (O/'TRAINING_COMPLETE.json').write_text(json.dumps(rows,indent=2));print('L_FULL_TRAINING_COMPLETE',rows,flush=True)

if __name__=='__main__':main()
