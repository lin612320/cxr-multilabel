"""Fixed logit L2 regularizer, original H trainer and provenance unchanged."""
import hashlib,json,sys
from datetime import datetime
import torch
import gpt_h_train as H

R=H.R
DEADLINE=datetime.fromisoformat('2026-11-01T00:35:00+08:00').timestamp()
H.DEADLINE=DEADLINE

def spectral_penalty(logits, coefficient):
    assert coefficient >= 0
    return 0.5 * coefficient * logits.float().square().mean()

def regularize(base,logits,cfg,out,step):
    assert cfg['loss']=='bce' and cfg['pos_weight']=='auto' and cfg['h_patient_power']==0
    coefficient=float(cfg['n4_lambda']);assert coefficient==0.01
    penalty=spectral_penalty(logits,coefficient)
    if step==0:
        report=dict(coefficient=coefficient,formula='BCE(pos_weight=auto) + lambda/2 * mean(logits.float()**2)',
            first_bce=float(base.detach()),first_penalty=float(penalty.detach()),
            logit_rms=float(logits.detach().float().square().mean().sqrt()),
            original_weight_decay_retained=float(cfg['weight_decay']),no_additional_rng=True)
        assert torch.isfinite(base+penalty)
        (out/'n4_loss_audit.json').write_text(json.dumps(report,indent=2))
        print('N4_ACTUAL_LOSS',report,flush=True)
    return base+penalty

def finish(model,out):
    report=dict(all_parameters_trainable=all(p.requires_grad for p in model.parameters()),
                model_updated=H.state_digest(model)!=(out/'h_initial_sha.txt').read_text())
    assert all(report.values())
    (out/'n4_training_integrity.json').write_text(json.dumps(report,indent=2))

def adapted_source():
    s=H.adapted_source()
    old='                    loss = loss_gt'
    assert s.count(old)==1
    s=s.replace(old,'                    loss = n4_regularize(loss_gt,logits,cfg,out_dir,gstep)')
    old='    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())'
    assert s.count(old)==1
    return s.replace(old,old+'\n    n4_finish(model,out_dir)')

if __name__=='__main__':
    torch.set_num_threads(4)
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=H.setup,h_guard=H.guard,
            h_weighted_bce=H.weighted_bce,h_hashlib=hashlib,h_state_digest=H.state_digest,
            n4_regularize=regularize,n4_finish=finish)
    exec(compile(adapted_source(),str(R/'src/train.py')+'[N4_spectral]','exec'),ns)
