"""One-variable native BCE positive-weight ablation, with H provenance guards."""
import hashlib,json,sys
from datetime import datetime
import torch
import gpt_h_train as H

R=H.R
DEADLINE=datetime.fromisoformat('2026-10-31T17:20:00+08:00').timestamp()
H.DEADLINE=DEADLINE

def verify_loss(criterion,pos_weight,cfg,out):
    assert cfg['loss']=='bce' and cfg['pos_weight']==1.0 and cfg['h_patient_power']==0
    assert isinstance(criterion,torch.nn.BCEWithLogitsLoss)
    assert torch.equal(pos_weight,torch.ones(10,device=pos_weight.device))
    assert torch.equal(criterion.pos_weight,pos_weight)
    (out/'l3_loss_audit.json').write_text(json.dumps(dict(pos_weight=pos_weight.cpu().tolist(),native_bce=True)))

def finish(model,out):
    check=dict(all_parameters_trainable=all(p.requires_grad for p in model.parameters()),
               model_updated=H.state_digest(model)!=(out/'h_initial_sha.txt').read_text())
    assert all(check.values())
    (out/'l3_training_integrity.json').write_text(json.dumps(check,indent=2))

def adapted_source():
    s=H.adapted_source()
    old='        criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_weight)'
    assert s.count(old)==1
    s=s.replace(old,old+'\n        l3_verify_loss(criterion,pos_weight,cfg,out_dir)')
    old='    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())'
    assert s.count(old)==1
    return s.replace(old,old+'\n    l3_finish(model,out_dir)')

if __name__=='__main__':
    torch.set_num_threads(4)
    setup=H.setup
    if '--full' in sys.argv:
        sys.argv.remove('--full')
        from gpt_l_production_train import full_setup
        setup=full_setup
        H.DEADLINE=DEADLINE
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=setup,h_guard=H.guard,
            h_weighted_bce=H.weighted_bce,h_hashlib=hashlib,h_state_digest=H.state_digest,
            l3_verify_loss=verify_loss,l3_finish=finish)
    exec(compile(adapted_source(),str(R/'src/train.py')+'[L3_unweighted_BCE]','exec'),ns)
