"""Round J: fixed binary BCE/GCE hybrid; no label edits or outer-fold fitting."""
import hashlib,json
from datetime import datetime
import torch
import torch.nn.functional as F
import gpt_h_train as H
R=H.R
DEADLINE=datetime.fromisoformat('2026-10-31T11:35:00+08:00').timestamp()
H.DEADLINE=DEADLINE

class HybridLoss(torch.nn.Module):
    def __init__(self,pos_weight=None,q=.7,alpha=.5):
        super().__init__()
        assert 0<q<=1 and 0<=alpha<=1
        self.q,self.alpha=q,alpha
        self.register_buffer('pos_weight',pos_weight)
    def forward(self,logits,labels):
        z,y=logits.float(),labels.float()
        if self.alpha==0:
            return F.binary_cross_entropy_with_logits(z,y,pos_weight=self.pos_weight)
        # Labels are hard binary; mixup/cutmix are prohibited by setup.
        ce=F.binary_cross_entropy_with_logits(z,y,reduction='none')
        gce=-torch.expm1(-self.q*ce)/self.q
        w=1 if self.pos_weight is None else 1+y*(self.pos_weight-1)
        return (w*((1-self.alpha)*ce+self.alpha*gce)).mean()

def setup(tr,va,cfg,out,device):
    assert cfg['j_robust']=={'q':.7,'alpha':.5}
    assert cfg['h_patient_power']==0
    for key in ('mixup','cutmix','i_probe_epochs'):
        assert not cfg.get(key),key
    weights=H.setup(tr,va,cfg,out,device)
    (out/'j_protocol.json').write_text(json.dumps(dict(recipe=cfg['j_robust'],label_edits=False,
        all_epochs_full_network=True,gradient_multiplier='0.5+0.5*exp(-0.7*binary_CE)',
        no_outer_fitting=True,deadline='2026-10-31T11:35:00+08:00'),indent=2))
    return weights

def finish(model,out):
    assert all(p.requires_grad for p in model.parameters())
    changed=H.state_digest(model)!=(out/'h_initial_sha.txt').read_text()
    assert changed
    (out/'j_training_integrity.json').write_text(json.dumps(dict(all_parameters_trainable=True,model_updated=True)))

def adapted_source():
    s=H.adapted_source()
    old='        criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_weight)'
    assert s.count(old)==1
    s=s.replace(old,'        criterion: nn.Module = j_HybridLoss(pos_weight=pos_weight, **cfg["j_robust"])')
    old='    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())'
    assert s.count(old)==1
    return s.replace(old,'    j_finish(model, out_dir)\n'+old)

if __name__=='__main__':
    torch.set_num_threads(4)
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=setup,h_guard=H.guard,
            h_weighted_bce=H.weighted_bce,h_hashlib=hashlib,h_state_digest=H.state_digest,
            j_HybridLoss=HybridLoss,j_finish=finish)
    exec(compile(adapted_source(),str(R/'src/train.py')+'[round_J_adapter]','exec'),ns)
