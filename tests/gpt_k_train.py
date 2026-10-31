"""Fixed ConvNeXt layer-wise LR decay, otherwise identical to H control."""
import hashlib
import json
from datetime import datetime
import torch
import gpt_h_train as H

R=H.R
DEADLINE=datetime.fromisoformat('2026-10-31T13:10:00+08:00').timestamp()
H.DEADLINE=DEADLINE

def layer_id(name):
    if name.startswith('classifier.'):
        return 13
    parts=name.split('.')
    if len(parts)<3 or parts[0]!='features':
        raise ValueError('Unsupported parameter name: '+name)
    feature=int(parts[1])
    fixed={0:0,1:1,2:2,3:2,4:3,6:12,7:12}
    if feature==5:
        block=int(parts[2])
        assert 0<=block<27
        return 3+block//3
    assert feature in fixed, name
    return fixed[feature]

def parameter_groups(model,lr,head_mult,decay=.8):
    assert 0<decay<=1
    groups={};names={};seen=set()
    for name,p in model.named_parameters():
        assert p.requires_grad, name
        lid=layer_id(name)
        scale=head_mult if lid==13 else decay**(12-lid)
        assert id(p) not in seen
        seen.add(id(p))
        if lid not in groups:
            groups[lid]={'params':[],'lr':lr*scale,'layer_id':lid,'lr_scale':scale}
            names[lid]=[]
        groups[lid]['params'].append(p);names[lid].append(name)
    assert seen=={id(p) for p in model.parameters()}
    assert set(groups)==set(range(14)), sorted(groups)
    return [groups[i] for i in sorted(groups)], names

def make_optimizer(model,cfg,out):
    assert cfg['model'] in ('convnext_small','convnext_base')
    assert cfg['k_layer_decay']==.8
    groups,names=parameter_groups(model,float(cfg['lr']),float(cfg['head_lr_mult']),cfg['k_layer_decay'])
    report=dict(layer_decay=cfg['k_layer_decay'],all_parameters_trainable=True,
                one_group_per_parameter=True,weight_decay_unchanged=cfg['weight_decay'],
                groups=[dict(layer_id=g['layer_id'],lr=g['lr'],scale=g['lr_scale'],
                             parameter_count=sum(p.numel() for p in g['params']),names=names[g['layer_id']]) for g in groups])
    (out/'k_optimizer_protocol.json').write_text(json.dumps(report,indent=2))
    print('K_LR_GROUPS',[(g['layer_id'],g['lr']) for g in groups],flush=True)
    return torch.optim.AdamW(groups,weight_decay=float(cfg['weight_decay']))

def setup(tr,va,cfg,out,device):
    assert cfg['k_layer_decay']==.8 and cfg['h_patient_power']==0
    for key in ('mixup','cutmix','i_probe_epochs','j_robust'):
        assert not cfg.get(key), key
    return H.setup(tr,va,cfg,out,device)

def finish(model,opt,out):
    changed=H.state_digest(model)!=(out/'h_initial_sha.txt').read_text()
    assert changed and all(p.requires_grad for p in model.parameters())
    factors=[g['lr']/g['initial_lr'] for g in opt.param_groups]
    assert max(factors)-min(factors)<1e-12
    (out/'k_training_integrity.json').write_text(json.dumps(dict(all_parameters_trainable=True,
        model_updated=True,scheduler_preserved_group_ratios=True)))
    (out/'k_final_lrs.json').write_text(json.dumps([dict(layer=g['layer_id'],lr=g['lr'],initial_lr=g['initial_lr']) for g in opt.param_groups],indent=2))

def adapted_source():
    s=H.adapted_source()
    old='''    opt = torch.optim.AdamW([
        {"params": base_params, "lr": lr},
        {"params": head_params, "lr": lr * float(cfg.get("head_lr_mult", 10.0))},
    ], weight_decay=wd)'''
    assert s.count(old)==1
    s=s.replace(old,'    opt = k_make_optimizer(model, cfg, out_dir)')
    old='    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())'
    assert s.count(old)==1
    return s.replace(old,'    k_finish(model, opt, out_dir)\n'+old)

if __name__=='__main__':
    torch.set_num_threads(4)
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=setup,h_guard=H.guard,
            h_weighted_bce=H.weighted_bce,h_hashlib=hashlib,h_state_digest=H.state_digest,
            k_make_optimizer=make_optimizer,k_finish=finish)
    exec(compile(adapted_source(),str(R/'src/train.py')+'[round_K_adapter]','exec'),ns)
