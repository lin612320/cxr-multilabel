"""Full30344 counterpart of the preregistered paired continuation; no release."""
import csv,hashlib,json,os,sys
from pathlib import Path
import numpy as np
import torch
import gpt_n_ensemble_train as N
from gpt_n_runtime_audit import guard,R
from gpt_h_evaluate import sha

def setup(tr,va,cfg,out,device):
    guard();N.assert_recipe(cfg)
    assert cfg['valid_official'] and not cfg['pretrained'] and cfg['init_from']
    assert len(tr)==30344 and len(tr.study_list)==18513 and len(va.study_list)==859
    assert not set(tr.study_list)&set(va.study_list)
    data=Path.home()/'projects/cxr-data/extracted/cxr_first'
    def patients(split):
        with (data/(split+'.csv')).open(newline='') as f:return {row['Subject_id'] for row in csv.DictReader(f)}
    assert not patients('train')&patients('valid')
    for k in ('mil','study_equal','supcon_weight','view_consistency','ema_decay','swa_last_n','distill_from','merge_official_valid','resample','mixup','cutmix'):assert not cfg.get(k),k
    p=R/cfg['n_peers'];assert sha(p)==cfg['n_peers_sha256'] and sha(R/cfg['init_from'])==cfg['n_init_sha256'];a=np.load(p);np.testing.assert_array_equal(a['study_ids'],np.asarray(tr.study_list))
    N.CONTEXT.update(peer_sum=torch.tensor(a['peer_sum'],device=device),k=torch.tensor(a['k'],device=device),beta=cfg['n_beta'])
    report=dict(train_images=30344,train_studies=18513,valid_studies=859,patient_overlap=0,source_checkpoint_sha256=cfg['n_init_sha256'],peer_sha256=sha(p),beta=cfg['n_beta'],epochs=1,job=os.environ['SLURM_JOB_ID'])
    (out/'h_protocol.json').write_text(json.dumps(report,indent=2));(out/'n_objective_audit.json').write_text(json.dumps(report,indent=2));return torch.ones(len(tr.study_list),device=device)
if __name__=='__main__':
    torch.set_num_threads(4)
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=setup,h_guard=guard,h_weighted_bce=N.H.weighted_bce,h_hashlib=hashlib,h_state_digest=N.H.state_digest,n_loss=N.loss,n_initial=N.initial)
    exec(compile(N.adapted_source(),str(R/'src/train.py')+'[Round_N_full30344]','exec'),ns)
