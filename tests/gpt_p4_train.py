"""Original fixed-endpoint trainer plus fixed backbone unitwise gradient clipping, no source mutation."""
import hashlib,json
import torch
import gpt_h_train as H
from gpt_o_train import StepAudit
from gpt_p4_agc import AdaptiveClipper,RECIPE
from gpt_p4_policy import DEADLINE

R=H.R
H.DEADLINE=DEADLINE


def setup(tr,va,cfg,out,device):
    assert cfg['p4_recipe']==RECIPE and cfg['model']=='convnext_small' and cfg['seed']==42
    assert cfg['epochs']==25 and cfg['h_stop_epoch']==7 and cfg['h_patient_power']==0
    assert cfg['loss']=='bce' and cfg['pos_weight']=='auto' and cfg['pretrained'] and not cfg.get('init_from')
    for key in ('p_recipe','p_mix','p2_recipe','p3_recipe','o5_recipe','n4_lambda','l2_alpha','n6_recipe','o4_recipe'):
        assert not cfg.get(key),key
    return H.setup(tr,va,cfg,out,device)


def prepare(model,opt,cfg,out):
    before=H.state_digest(model);cpu=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state().clone()
    gc=AdaptiveClipper(model);audit=StepAudit(opt)
    assert H.state_digest(model)==before
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state())
    assert all(p.requires_grad for p in model.parameters())
    assert not any(n.endswith('classifier.2.weight') for n,_ in gc.weights)
    (out/'p4_setup.json').write_text(json.dumps(dict(initial_state_sha256=before,
        setup_state_rng_unchanged=True,all_original_parameters_trainable=True,
        **gc.report()),indent=2))
    return gc,audit


def finish(gc,audit,attempts,out):
    assert gc.calls==attempts and 0<audit.calls<=attempts and gc.first_finite is not None
    report=gc.report()
    report.update(attempted_batches=attempts,successful_optimizer_calls=audit.calls,
        amp_skips=attempts-audit.calls,zero_lr_calls=audit.zero_lr,
        successful_lr_sum=audit.lr_sum,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    (out/'p4_training_audit.json').write_text(json.dumps(report,indent=2))
    print('P4_TRAINING_AUDIT',report,flush=True)


def adapted_source():
    s=H.adapted_source()
    pairs=[('    gstep = 0','    p4_gc,p4_audit = p4_prepare(model,opt,cfg,out_dir)\n    gstep = 0'),
           ('            scaler.unscale_(opt)','            scaler.unscale_(opt)\n            p4_gc.apply()'),
           ('    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())',
            '    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())\n    p4_finish(p4_gc,p4_audit,gstep,out_dir)')]
    for old,new in pairs:
        assert s.count(old)==1,(old,s.count(old))
        s=s.replace(old,new)
    return s


if __name__=='__main__':
    torch.set_num_threads(4)
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=setup,h_guard=H.guard,
            h_weighted_bce=H.weighted_bce,h_hashlib=hashlib,h_state_digest=H.state_digest,
            p4_prepare=prepare,p4_finish=finish)
    exec(compile(adapted_source(),str(R/'src/train.py')+'[P4_AGC]','exec'),ns)
