"""Paired full30344 P1 training from original ImageNet, not fold continuation."""
import hashlib
import json
import torch
import gpt_p_train as P
from gpt_o_train import full_setup
from gpt_p_full_policy import DEADLINE, RECIPE

R, H = P.R, P.H
H.DEADLINE = DEADLINE


def setup(tr, va, cfg, out, device):
    assert cfg['p_recipe'] == RECIPE and isinstance(cfg['p_mix'], bool)
    assert cfg['model'] == 'convnext_small' and cfg['seed'] == 42
    assert cfg['loss'] == 'bce' and cfg['pos_weight'] == 'auto'
    assert cfg.get('grad_accum', 1) == 1 and not cfg.get('grouped_batch')
    assert not cfg.get('o5_recipe') and not cfg.get('n4_lambda')
    w = full_setup(tr, va, cfg, out, device)
    assert json.loads((out/'h_protocol.json').read_text())['official_valid_patient_overlap'] == 0
    return w


def prepare(model, opt, cfg, out):
    ref = json.loads((R/'results/gpt_20261030_h/baseline/fold0/k04/complete.json').read_text())
    assert H.state_digest(model) == ref['initial_state_sha256']
    return P.prepare(model, opt, cfg, out)


if __name__ == '__main__':
    torch.set_num_threads(4)
    ns = dict(__name__='__main__', __file__=str(R/'src/train.py'),
              h_setup=setup, h_guard=H.guard, h_weighted_bce=H.weighted_bce,
              h_hashlib=hashlib, h_state_digest=H.state_digest,
              p_prepare=prepare, p_finish=P.finish)
    exec(compile(P.adapted_source(), str(R/'src/train.py')+'[P1_full_hidden_mix]', 'exec'), ns)
