"""Original full30344 initialization with the identical fixed multilabel self-challenge intervention."""
import hashlib
import json
import torch
import gpt_p3_train as O
from gpt_o_train import full_setup
from gpt_p3_full_policy import RECIPE

R, H = O.R, O.H
assert RECIPE == O.RECIPE


def setup(tr, va, cfg, out, device):
    assert cfg['p3_recipe'] == RECIPE and cfg['model'] == 'convnext_small'
    assert cfg['seed'] == 42 and cfg['loss'] == 'bce' and cfg['pos_weight'] == 'auto'
    assert cfg['h_patient_power'] == 0 and cfg.get('grad_accum', 1) == 1
    assert not cfg.get('grouped_batch')
    w = full_setup(tr, va, cfg, out, device)
    assert json.load(open(out/'h_protocol.json'))['official_valid_patient_overlap'] == 0
    return w


def prepare(model, opt, cfg, out):
    ref = json.load(open(R/'results/gpt_20261101_o/spectral_full/control/complete.json'))
    assert H.state_digest(model) == ref['initial_sha256']
    return O.prepare(model, opt, cfg, out)


if __name__ == '__main__':
    torch.set_num_threads(4)
    ns = dict(__name__='__main__', __file__=str(R/'src/train.py'), h_setup=setup,
              h_guard=H.guard, h_weighted_bce=H.weighted_bce, h_hashlib=hashlib,
              h_state_digest=H.state_digest, p3_prepare=prepare, p3_finish=O.finish)
    exec(compile(O.adapted_source(), str(R/'src/train.py')+'[P3_full_RSC_multilabel]', 'exec'), ns)
