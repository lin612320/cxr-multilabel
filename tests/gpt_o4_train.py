"""Matched two-backward BCE control and fixed shared-backbone PCGrad."""
import hashlib
import json
import torch
import gpt_h_train as H
from gpt_o_policy import DEADLINE
from gpt_o_train import StepAudit
from gpt_o4_pcgrad import parameter_groups, task_losses, backward, RECIPE

R = H.R
H.DEADLINE = DEADLINE
STATE = {}


def setup(tr, va, cfg, out, device):
    assert cfg['o4_recipe'] == RECIPE and cfg['o4_project'] in (False, True)
    assert cfg['model'] == 'convnext_small' and cfg['pretrained'] and not cfg.get('init_from')
    assert cfg['h_stop_epoch'] == 7 and cfg['epochs'] == 25 and cfg['h_patient_power'] == 0
    assert cfg['loss'] == 'bce' and cfg['pos_weight'] == 'auto'
    assert cfg.get('grad_accum', 1) == 1 and not cfg.get('grouped_batch')
    for key in ('label_smoothing', 'mixup', 'cutmix', 'n4_lambda', 'o2_window', 'l2_alpha'):
        assert not cfg.get(key), key
    return H.setup(tr, va, cfg, out, device)


def prepare(model, opt, cfg, out):
    params, shared = parameter_groups(model)
    assert all(p.requires_grad for p in model.parameters())
    assert not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    STATE.clear()
    STATE.update(params=params, shared=shared, audit=StepAudit(opt), attempted=0,
                 finite=0, conflicts=0, projected=0, cosine_sum=0., cosine_n=0)
    (out/'o4_protocol.json').write_text(json.dumps(dict(recipe=RECIPE, project=cfg['o4_project'],
        loss_weights='c8 1/10; other nine each 1/10; original pos_weight=auto retained',
        shared_parameters=sum(p.numel() for p,s in zip(params,shared) if s),
        new_linear_head_excluded=True, forwards_per_batch=1, backwards_per_batch=2,
        no_added_rng=True, unchanged_inference=True), indent=2))


def train_backward(model, logits, targets, pos_weight, loss, scaler, cfg, out, step):
    if step == 0:
        a,b = task_losses(logits,targets,pos_weight)
        assert torch.allclose(a+b,loss.float(),rtol=2e-6,atol=2e-7)
        (out/'o4_first_loss.json').write_text(json.dumps(dict(original_bce=float(loss.detach()),
            split_sum=float((a+b).detach()), c8_loss=float(a.detach()), other_loss=float(b.detach()))))
    result = backward(logits, targets, pos_weight, scaler, STATE['params'], STATE['shared'], cfg['o4_project'])
    STATE['attempted'] += 1
    STATE['finite'] += int(result['finite_shared_statistics'])
    STATE['conflicts'] += int(result['conflict'])
    STATE['projected'] += int(result['projected'])
    if result['cosine'] is not None:
        STATE['cosine_sum'] += result['cosine']; STATE['cosine_n'] += 1


def finish(model,out,cfg,gstep):
    a=STATE['audit']; assert STATE['attempted']==gstep and 0<a.calls<=gstep
    assert all(p.requires_grad for p in model.parameters())
    assert H.state_digest(model)!=(out/'h_initial_sha.txt').read_text()
    if cfg['o4_project']:
        assert STATE['projected']>0
    else:
        assert STATE['projected']==0
    report=dict(attempted=gstep, successful_optimizer_calls=a.calls, amp_skips=gstep-a.calls,
        zero_lr_calls=a.zero_lr, successful_lr_sum=a.lr_sum, finite_shared_batches=STATE['finite'],
        conflicting_batches=STATE['conflicts'], projected_batches=STATE['projected'],
        mean_cosine=STATE['cosine_sum']/max(STATE['cosine_n'],1),
        all_parameters_trainable=True,model_updated=True,head_excluded=True,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    (out/'o4_gradient_audit.json').write_text(json.dumps(report,indent=2))
    print('O4_GRADIENT_AUDIT',report,flush=True)


def adapted_source():
    s=H.adapted_source()
    pairs=[('    gstep = 0','    o4_prepare(model,opt,cfg,out_dir)\n    gstep = 0'),
      ('            scaler.scale(loss).backward()',
       '            o4_backward(model,logits,y_a,pos_weight,loss,scaler,cfg,out_dir,gstep)'),
      ('    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())',
       '    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())\n    o4_finish(model,out_dir,cfg,gstep)')]
    for old,new in pairs:
        assert s.count(old)==1,(old,s.count(old));s=s.replace(old,new)
    return s


if __name__=='__main__':
    torch.set_num_threads(4)
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=setup,h_guard=H.guard,
        h_weighted_bce=H.weighted_bce,h_hashlib=hashlib,h_state_digest=H.state_digest,
        o4_prepare=prepare,o4_backward=train_backward,o4_finish=finish)
    exec(compile(adapted_source(),str(R/'src/train.py')+'[O4_grouped_PCGrad]','exec'),ns)
