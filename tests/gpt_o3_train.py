"""Full dataset, paired fixed attempted-step endpoint, audited partial epoch."""
import hashlib
import json
import os
from collections import Counter
import numpy as np
import torch
import gpt_h_train as H
from gpt_o_train import StepAudit
from gpt_o3_policy import DEADLINE,ATTEMPTS,NATIVE_STEPS,REFERENCE_STEPS

R=H.R
H.DEADLINE=DEADLINE


def setup(tr,va,cfg,out,device):
    H.guard();assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    assert cfg['valid_official'] and cfg['pretrained'] and not cfg.get('init_from')
    assert cfg['loss']=='bce' and cfg['pos_weight']=='auto' and cfg['h_patient_power']==0
    assert cfg['epochs']==25 and cfg['h_stop_epoch']==5 and cfg['o3_attempts']==ATTEMPTS
    assert not cfg.get('grouped_batch') and cfg.get('grad_accum',1)==1
    assert len(tr)==30344 and len(tr.study_list)==18513 and len(va)==1422 and len(va.study_list)==859
    assert not set(tr.study_list)&set(va.study_list)
    for key in ('mixup','cutmix','mixup_alpha','cutmix_alpha','study_equal','mil','supcon_weight',
                'view_consistency','ema_decay','swa_epochs','distill_alpha','merge_official_valid','resample'):
        assert not cfg.get(key),key
    meta=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz');gm=dict(zip(meta['study_ids'],meta['groups']))
    valid=np.load(R/'results/gpt_20261031_m/deploy/raw_valid_resume_predictions.npz');vg=dict(zip(valid['study_ids'],valid['groups']))
    overlap=len({gm[s] for s in tr.study_list}&{vg[s] for s in va.study_list});assert overlap==0
    (out/'h_protocol.json').write_text(json.dumps(dict(train_images=len(tr),train_studies=len(tr.study_list),
        valid_images=len(va),valid_studies=len(va.study_list),patient_overlap=overlap,
        schedule_epochs=25,schedule_reference_steps=cfg['o3_schedule_reference_steps'],
        attempted_step_endpoint=ATTEMPTS,partial_final_epoch=5,last_epoch_batches=639,
        historical_h_successful_updates_unknown=True,source_sha256=H.SOURCE_SHA,job=os.environ['SLURM_JOB_ID']),indent=2))
    return torch.ones(len(tr.study_list),device=device)


def prepare(model,opt,cfg,out,native_steps):
    assert native_steps==NATIVE_STEPS and cfg['o3_native_steps']==NATIVE_STEPS
    assert H.state_digest(model)==json.load(open(R/'results/gpt_20261030_h/baseline/fold0/k04/complete.json'))['initial_state_sha256']
    return StepAudit(opt),Counter()


def finish(model,out,cfg,audit,gstep):
    a,seen=audit
    assert gstep==ATTEMPTS and len(seen)==30344 and sum(seen.values())==ATTEMPTS*32
    assert 0<a.calls<=gstep and all(p.requires_grad for p in model.parameters())
    assert H.state_digest(model)!=(out/'h_initial_sha.txt').read_text()
    report=dict(attempted_batches=gstep,successful_optimizer_calls=a.calls,amp_skipped_calls=gstep-a.calls,
        zero_lr_calls=a.zero_lr,nonzero_lr_calls=a.calls-a.zero_lr,successful_lr_sum_by_group=a.lr_sum,
        unique_train_images_seen=len(seen),sample_visits=sum(seen.values()),visit_count_histogram=dict(Counter(seen.values())),
        all_parameters_trainable=True,model_updated=True,native_batches_per_epoch=NATIVE_STEPS,
        schedule_reference_steps=cfg['o3_schedule_reference_steps'],partial_final_epoch=5,last_epoch_batches=639)
    (out/'o3_optimizer_audit.json').write_text(json.dumps(report,indent=2))
    print('O3_ACTUAL_TRAINING_AUDIT',report,flush=True)


def adapted_source():
    s=H.adapted_source()
    replacements=[
        ('    steps_per_epoch = max(len(tr_loader), 1)',
         '    native_steps_per_epoch = max(len(tr_loader), 1)\n    steps_per_epoch = int(cfg["o3_schedule_reference_steps"])'),
        ('    gstep = 0',
         '    o3_audit = o3_prepare(model,opt,cfg,out_dir,native_steps_per_epoch)\n    gstep = 0'),
        ('        for batch in tr_loader:\n            h_guard()',
         '        for batch in tr_loader:\n            if gstep >= int(cfg["o3_attempts"]):\n                break\n            o3_audit[1].update(batch["idx"].tolist())\n            h_guard()'),
        ('    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())',
         '    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())\n    o3_finish(model,out_dir,cfg,o3_audit,gstep)')]
    for old,new in replacements:
        assert s.count(old)==1,(old,s.count(old));s=s.replace(old,new)
    return s


if __name__=='__main__':
    torch.set_num_threads(4)
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=setup,h_guard=H.guard,
            h_weighted_bce=H.weighted_bce,h_hashlib=hashlib,h_state_digest=H.state_digest,
            o3_prepare=prepare,o3_finish=finish)
    exec(compile(adapted_source(),str(R/'src/train.py')+'[O3_budget_transfer]','exec'),ns)
