"""Original full30344 initialization and fixed O4 training, never fold continuation."""
import hashlib,json,torch
import gpt_o4_train as O
from gpt_o_train import full_setup

R,H=O.R,O.H


def setup(tr,va,cfg,out,device):
    assert cfg['o4_recipe']=='c8_vs_rest_shared_pcgrad' and cfg['o4_project'] in (False,True)
    assert cfg['model']=='convnext_small' and cfg['seed']==42
    assert cfg['loss']=='bce' and cfg['pos_weight']=='auto' and cfg['h_patient_power']==0
    assert cfg.get('grad_accum',1)==1 and not cfg.get('grouped_batch')
    w=full_setup(tr,va,cfg,out,device)
    assert json.load(open(out/'h_protocol.json'))['official_valid_patient_overlap']==0
    return w


def prepare(model,opt,cfg,out):
    ref=json.load(open(R/'results/gpt_20261030_h/baseline/fold0/k04/complete.json'))
    assert H.state_digest(model)==ref['initial_state_sha256']
    O.prepare(model,opt,cfg,out)


if __name__=='__main__':
    torch.set_num_threads(4)
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=setup,h_guard=H.guard,
        h_weighted_bce=H.weighted_bce,h_hashlib=hashlib,h_state_digest=H.state_digest,
        o4_prepare=prepare,o4_backward=O.train_backward,o4_finish=O.finish)
    exec(compile(O.adapted_source(),str(R/'src/train.py')+'[O4_full_PCGrad]','exec'),ns)
