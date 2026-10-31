"""Fixed Lookahead k5 alpha.5 around unchanged AdamW; no extra loss."""
import hashlib,json
from datetime import datetime
import torch
import gpt_h_train as H
R=H.R
DEADLINE=datetime.fromisoformat('2026-11-01T00:35:00+08:00').timestamp()
H.DEADLINE=DEADLINE

class Lookahead:
    def __init__(self, model, optimizer, k=5, alpha=.5):
        assert k>=1 and 0<alpha<=1
        assert not optimizer.defaults.get('fused')
        self.params=list(model.parameters()); self.slow=[p.detach().clone() for p in self.params]
        self.k=k; self.alpha=alpha; self.steps=0; self.syncs=0; self.zero_lr_steps=0; self.finalized=False
        assert {id(p) for g in optimizer.param_groups for p in g['params']}=={id(p) for p in self.params}
        self.hook=optimizer.register_step_post_hook(self.post_step)

    @torch.no_grad()
    def synchronize(self):
        for p,s in zip(self.params,self.slow):
            s.add_(p-s,alpha=self.alpha); p.copy_(s)
        self.syncs+=1

    def post_step(self,opt,args,kwargs):
        assert not self.finalized
        self.steps+=1
        if all(g['lr']==0 for g in opt.param_groups):self.zero_lr_steps+=1
        if self.steps%self.k==0:self.synchronize()

    def finalize(self):
        assert not self.finalized
        tail=self.steps%self.k
        if tail:self.synchronize()
        self.finalized=True
        assert all(torch.equal(p,s) for p,s in zip(self.params,self.slow))
        return dict(successful_optimizer_calls=self.steps,zero_lr_calls=self.zero_lr_steps,
                    nonzero_lr_calls=self.steps-self.zero_lr_steps,synchronizations=self.syncs,
                    final_partial_cycle=tail,slow_equals_model=True)

def prepare(model,opt,cfg,out):
    assert cfg['model']=='convnext_small' and cfg['pretrained'] and not cfg.get('init_from')
    assert cfg['n6_k']==5 and cfg['n6_alpha']==.5 and cfg['h_patient_power']==0
    assert cfg['loss']=='bce' and cfg['pos_weight']=='auto'
    assert not any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    initial=H.state_digest(model)
    baseline=json.load(open(R/f"results/gpt_20261030_h/baseline/fold{cfg['fold']}/k04/complete.json"))
    assert initial==baseline['initial_state_sha256']
    cpu=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state().clone()
    a=Lookahead(model,opt)
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state())
    report=dict(initial_state_sha256=initial,initialization_exact_H=True,rng_unchanged=True,
                k=5,alpha=.5,all_parameters_including_head=True,adamw_state_retained=True,
                inherited_loss_and_schedule=True,final_partial_cycle_policy='synchronize once at fixed final epoch')
    (out/'n6_optimizer_audit.json').write_text(json.dumps(report,indent=2))
    return a

def finalize(a,cfg,out,epoch,attempts):
    if epoch!=cfg['h_stop_epoch']:return
    report=a.finalize();report['attempted_batches']=attempts
    report['amp_skipped_calls']=attempts-a.steps
    assert 0<a.steps<=attempts
    (out/'n6_training_integrity.json').write_text(json.dumps(report,indent=2))
    print('N6_OPTIMIZER_AUDIT',report,flush=True)

def adapted_source():
    s=H.adapted_source()
    edits=[('    gstep = 0','    n6_optimizer = n6_prepare(model,opt,cfg,out_dir)\n    gstep = 0'),
           ('        ev = evaluate(model, va_loader, device, va_labels, str(cfg.get("agg", "max")))',
            '        n6_finalize(n6_optimizer,cfg,out_dir,epoch,gstep)\n        ev = evaluate(model, va_loader, device, va_labels, str(cfg.get("agg", "max")))')]
    for old,new in edits:
        assert s.count(old)==1,(old,s.count(old));s=s.replace(old,new)
    return s

if __name__=='__main__':
    torch.set_num_threads(4)
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=H.setup,h_guard=H.guard,
            h_weighted_bce=H.weighted_bce,h_hashlib=hashlib,h_state_digest=H.state_digest,
            n6_prepare=prepare,n6_finalize=finalize)
    exec(compile(adapted_source(),str(R/'src/train.py')+'[N6_Lookahead]','exec'),ns)
