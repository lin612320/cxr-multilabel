"""Fixed-budget one-epoch head warmup, then normal end-to-end training."""
import hashlib,json,time
from datetime import datetime
from pathlib import Path
import torch
import gpt_h_train as H

R=H.R
DEADLINE=datetime.fromisoformat('2026-10-31T01:10:00+08:00').timestamp()
H.DEADLINE=DEADLINE
PREFIX=('head','classifier','fc','proj')

def is_head(name):
    return name.split('.')[0] in PREFIX

def digest_part(model,head):
    h=hashlib.sha256()
    for n,t in sorted(model.state_dict().items()):
        if is_head(n)==head:
            h.update(n.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def stage(model,cfg,epoch,out):
    probe=int(cfg['i_probe_epochs']);assert probe in (0,1)
    if epoch==1:
        model._i_initial_back=digest_part(model,False)
        model._i_initial_head=digest_part(model,True)
    if probe and epoch==probe+1:
        assert digest_part(model,False)==model._i_initial_back,'Frozen backbone/buffers changed'
        assert digest_part(model,True)!=model._i_initial_head,'Head did not learn'
        (out/'probe_integrity.json').write_text(json.dumps(dict(backbone_including_buffers_unchanged=True,head_changed=True,probe_epochs=probe),indent=2))
    frozen=epoch<=probe
    for n,p in model.named_parameters():p.requires_grad_(is_head(n) or not frozen)
    model.train()
    if frozen:
        model.eval()
        for n,m in model.named_children():
            if is_head(n):m.train()
    assert any(p.requires_grad for p in model.parameters())
    print('I_STAGE',epoch,'head_only' if frozen else 'full_network',flush=True)

def finish(model,out):
    assert all(p.requires_grad for p in model.parameters())
    assert digest_part(model,False)!=model._i_initial_back,'Backbone never updated after unfreezing'
    (out/'unfreeze_integrity.json').write_text(json.dumps(dict(all_parameters_trainable=True,backbone_changed_after_unfreezing=True)))

def adapted_source():
    s=H.adapted_source()
    old='        model.train()';assert s.count(old)==1
    s=s.replace(old,'        i_stage(model, cfg, epoch, out_dir)')
    old='    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())';assert s.count(old)==1
    return s.replace(old,'    i_finish(model, out_dir)\n'+old)

if __name__=='__main__':
    torch.set_num_threads(4)
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=H.setup,h_guard=H.guard,
            h_weighted_bce=H.weighted_bce,h_hashlib=hashlib,h_state_digest=H.state_digest,
            i_stage=stage,i_finish=finish)
    exec(compile(adapted_source(),str(R/'src/train.py')+'[round_I_adapter]','exec'),ns)
