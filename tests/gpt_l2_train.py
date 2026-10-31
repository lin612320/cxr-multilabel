"""Two stochastic forwards: matched BCE control vs Bernoulli R-Drop.

Adaptation of Liang et al., NeurIPS 2021, arxiv:2106.14448.
The second forward restores global RNG state so H data order stays unchanged.
"""
import hashlib
import json
from datetime import datetime
import torch
from torchvision.ops import StochasticDepth
import gpt_h_train as H

R = H.R
DEADLINE = datetime.fromisoformat('2026-10-31T17:20:00+08:00').timestamp()
H.DEADLINE = DEADLINE
AUDIT = {}


def bernoulli_symmetric_kl(a, b):
    a, b = a.float(), b.float()
    return (.5 * (a.sigmoid() - b.sigmoid()) * (a - b)).mean()


def second_forward(model, x, seed):
    devices = [x.device.index] if x.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        return model(x)


def paired_forward(model, x, cfg, step):
    a = model(x)
    b = second_forward(model, x, int(cfg['seed']) + 910000 + step)
    AUDIT['paired_steps'] += 1
    if step == 0:
        difference = float((a.detach().float() - b.detach().float()).abs().max())
        assert difference > 0, 'No stochastic distinction between the two forwards'
        AUDIT['first_pair_max_abs'] = difference
    return a, b


def paired_loss(a, b, labels, criterion, alpha):
    assert alpha in (0., 1.)
    return .5 * (criterion(a, labels) + criterion(b, labels)) + alpha * bernoulli_symmetric_kl(a, b)


def prepare(model, cfg, out):
    assert cfg['model'] == 'convnext_small'
    assert not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    sd = [m.p for m in model.modules() if isinstance(m, StochasticDepth)]
    assert sd and max(sd) > 0
    AUDIT.clear(); AUDIT.update(paired_steps=0)
    (out/'l2_protocol.json').write_text(json.dumps(dict(alpha=cfg['l2_alpha'],
        two_pass_bce=True, stochastic_depth_probabilities=sd, no_batchnorm=True,
        second_forward_rng='fork_rng seed=seed+910000+step; restore after forward',
        added_parameters=0, inference_passes=1), indent=2))


def setup(tr, va, cfg, out, device):
    assert cfg['l2_alpha'] in (0., 1.) and cfg['h_patient_power'] == 0
    for key in ('l_mixstyle', 'k_layer_decay', 'i_probe_epochs', 'j_robust'):
        assert not cfg.get(key), key
    return H.setup(tr, va, cfg, out, device)


def finish(model, out):
    assert AUDIT['paired_steps'] > 0 and AUDIT['first_pair_max_abs'] > 0
    assert all(p.requires_grad for p in model.parameters())
    assert H.state_digest(model) != (out/'h_initial_sha.txt').read_text()
    (out/'l2_training_integrity.json').write_text(json.dumps(dict(
        all_parameters_trainable=True, model_updated=True,
        stochastic_pair_executed=True, unchanged_deploy_architecture=True), indent=2))
    AUDIT['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated()
    (out/'l2_forward_audit.json').write_text(json.dumps(AUDIT, indent=2))


def adapted_source():
    s = H.adapted_source()
    replacements = [
        ('    gstep = 0', '    l2_prepare(model, cfg, out_dir)\n    gstep = 0'),
        ('                else:\n                    logits = model(x)\n                if mil_on:',
         '                else:\n                    logits, l2_other = l2_forward(model, x, cfg, gstep)\n                if mil_on:'),
        ('                    loss_gt = (h_weighted_bce(logits, y_a, pos_weight, h_weights[sidx_b])\n                               if cfg["h_patient_power"] else criterion(logits, y_a))',
         '                    loss_gt = l2_loss(logits, l2_other, y_a, criterion, cfg["l2_alpha"])'),
        ('    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())',
         '    l2_finish(model, out_dir)\n    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())'),
    ]
    for old, new in replacements:
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    return s


if __name__ == '__main__':
    torch.set_num_threads(4)
    ns = dict(__name__='__main__', __file__=str(R/'src/train.py'), h_setup=setup,
              h_guard=H.guard, h_weighted_bce=H.weighted_bce, h_hashlib=hashlib,
              h_state_digest=H.state_digest, l2_prepare=prepare, l2_forward=paired_forward,
              l2_loss=paired_loss, l2_finish=finish)
    exec(compile(adapted_source(), str(R/'src/train.py')+'[round_L2_adapter]', 'exec'), ns)
