"""One fixed continuation epoch; only beta differs between paired arms."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
import gpt_h_train as H
from gpt_n_runtime_audit import DEADLINE,guard
from gpt_h_evaluate import sha
R=H.R;H.DEADLINE=DEADLINE;CONTEXT={}

def study_objective(logits,labels,sidx,pos_weight,peer_sum,k,beta):
    assert beta in (0.,.5)
    ids,inv=torch.unique(sidx,sorted=True,return_inverse=True)
    q=torch.zeros((len(ids),10),device=logits.device,dtype=torch.float32).index_add(0,inv,logits.float().sigmoid())
    count=torch.bincount(inv,minlength=len(ids));q=q/count[:,None]
    yy=torch.stack([labels[sidx==i][0].float() for i in ids])
    assert all(torch.equal(labels[sidx==i],yy[j].expand_as(labels[sidx==i])) for j,i in enumerate(ids))
    def bce(p):
        p=p.clamp(1e-7,1-1e-7)
        return -(pos_weight*yy*p.log()+(1-yy)*torch.log1p(-p))
    individual=bce(q)
    if beta==0:return individual.mean()
    peers=peer_sum[ids].detach();active=k>1
    mixture=(q+peers)/k
    combined=k*bce(mixture)
    return torch.where(active,(1-beta)*individual+beta*combined,individual).mean()

def assert_recipe(cfg):
    assert cfg['n_beta'] in (0.,.5) and cfg['epochs']==cfg['h_stop_epoch']==1
    assert float(cfg['lr'])==1e-5 and cfg['warmup_epochs']==0 and cfg['h_patient_power']==0
    assert cfg['grouped_batch'] and cfg['model']=='efficientnet_v2_s'

def setup(tr,va,cfg,out,device):
    weights=H.setup(tr,va,cfg,out,device)
    assert_recipe(cfg)
    p=R/cfg['n_peers'];assert sha(p)==cfg['n_peers_sha256'];d=np.load(p)
    np.testing.assert_array_equal(np.asarray(tr.study_list),d['study_ids'])
    assert cfg['n_init_sha256']==sha(R/cfg['init_from'])
    CONTEXT.update(peer_sum=torch.tensor(d['peer_sum'],device=device),k=torch.tensor(d['k'],device=device),beta=cfg['n_beta'])
    (out/'n_objective_audit.json').write_text(json.dumps(dict(beta=cfg['n_beta'],peer_sha=cfg['n_peers_sha256'],checkpoint_sha=cfg['n_init_sha256'],train_images=len(tr),patient_overlap=0,only_peer_train_predictions=True,weights_frozen_except_t02=True),indent=2))
    return weights

def loss(logits,labels,sidx,pos_weight):
    return study_objective(logits,labels,sidx,pos_weight,**CONTEXT)

def initial(model,cfg,out):
    saved=torch.load(R/cfg['init_from'],map_location='cpu',weights_only=False)['model']
    assert set(saved)==set(model.state_dict())
    for k,v in model.state_dict().items():assert torch.equal(v.detach().cpu(),saved[k]),k
    (out/'n_initial_verified.json').write_text(json.dumps(dict(exact_all_tensors=True,checkpoint_sha256=cfg['n_init_sha256'])))

def adapted_source():
    s=H.adapted_source();old='if cfg["h_patient_power"] else criterion(logits, y_a))';assert s.count(old)==1
    s=s.replace(old,'if cfg["h_patient_power"] else n_loss(logits, y_a, sidx_b, pos_weight))')
    old='    (out_dir / "h_initial_sha.txt").write_text(h_state_digest(model))';assert s.count(old)==1
    return s.replace(old,old+'\n    n_initial(model,cfg,out_dir)')
if __name__=='__main__':
    torch.set_num_threads(4)
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=setup,h_guard=guard,h_weighted_bce=H.weighted_bce,h_hashlib=hashlib,h_state_digest=H.state_digest,n_loss=loss,n_initial=initial)
    exec(compile(adapted_source(),str(R/'src/train.py')+'[Round_N_ensemble]','exec'),ns)
