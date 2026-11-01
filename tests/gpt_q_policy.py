"""Frozen Round Q production-first recipes. No validation-dependent hyperparameters."""
from datetime import datetime
import time
DEADLINE = datetime.fromisoformat('2026-11-01T19:35:00+08:00').timestamp()
TRAIN_CUTOFF = datetime.fromisoformat('2026-11-01T18:45:00+08:00').timestamp()
ORIGINALS = {
 'w02':'experiments/batch_20261108_a/configs/w02_convnextbase_full_e10_grouped_hflip_s7.yaml',
 'g04':'experiments/batch_20261021_b/configs/g04_densenet201_320_e10_s42_full.yaml',
}
STOPS = {'w02':6,'g04':4}
PAIRS = [('w02','control'),('w02','prior_ls'),('g04','control'),('g04','lion')]
def guard():
    assert time.time()<DEADLINE,'ROUND_Q_COMPUTE_DEADLINE'
def full_config(original,member,variant):
    assert member in STOPS and variant in ('control','prior_ls','lion')
    c=dict(original)
    assert c['epochs']==10 and c['loss']=='bce' and c['pos_weight']=='auto'
    assert c['pretrained'] is True and not c.get('init_from')
    assert c['model']=={'w02':'convnext_base','g04':'densenet201'}[member]
    assert c['seed']=={'w02':7,'g04':42}[member]
    c.update(valid_official=True,fold=0,h_stop_epoch=STOPS[member],h_patient_power=0.,
             q_member=member,q_variant=variant,q_smoothing=.05 if variant=='prior_ls' else 0.,
             q_deadline='2026-11-01T19:35:00+08:00',norm_mean=.492905,norm_std=.293502)
    if variant=='lion':
        c['lr']=float(c['lr'])/3
        c['weight_decay']=float(c['weight_decay'])*3
    return c
def evidence_grade(report,vs_control):
    strong=(report['delta']>=.001 and report['equal_patient_delta']>=0 and
            report['bootstrap']['macro_ci95'][0]>0 and vs_control['delta']>0 and
            vs_control['equal_patient_delta']>=0 and vs_control['bootstrap']['macro_ci95'][0]>0)
    positive=report['delta']>0 and vs_control['delta']>0 and report['equal_patient_delta']>=0
    return 'STRONG_OFFLINE_EXPLORATORY' if strong else ('POSITIVE_EXPLORATORY' if positive else 'WEAK_OR_NEGATIVE_EXPLORATORY')
