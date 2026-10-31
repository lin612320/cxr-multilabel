"""Fixed L2-SP backbone penalty. Original H initialization, order and schedule."""
import hashlib
import json
from datetime import datetime
import torch
import gpt_h_train as H

R = H.R
DEADLINE = datetime.fromisoformat('2026-11-01T00:35:00+08:00').timestamp()
H.DEADLINE = DEADLINE


class StartingPoint:
    def __init__(self, model):
        head = model.classifier[-1]
        assert isinstance(head, torch.nn.Linear) and head.out_features == 10
        excluded = {id(p) for p in head.parameters()}
        self.head_names = [n for n, p in model.named_parameters() if id(p) in excluded]
        self.params = [(n, p) for n, p in model.named_parameters() if id(p) not in excluded]
        assert len(self.head_names) == 2 and self.params
        self.reference = {n: p.detach().float().clone() for n, p in self.params}

    def penalty(self, coefficient):
        assert coefficient >= 0
        # SUM over inherited parameters, explicitly not a parameter-wise mean.
        return sum((p.float() - self.reference[n]).square().sum()
                   for n, p in self.params) * (0.5 * coefficient)

    def digest(self):
        h = hashlib.sha256()
        for n, a in self.reference.items():
            h.update(n.encode()); h.update(a.cpu().contiguous().numpy().tobytes())
        return h.hexdigest()


def prepare(model, cfg, out):
    assert cfg['model'] == 'convnext_small' and cfg['pretrained'] is True
    assert not cfg.get('init_from') and float(cfg['n5_lambda']) == .01
    assert cfg['loss'] == 'bce' and cfg['pos_weight'] == 'auto'
    assert cfg['h_patient_power'] == 0 and not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    initial = H.state_digest(model)
    baseline = json.load(open(R/f"results/gpt_20261030_h/baseline/fold{cfg['fold']}/k04/complete.json"))
    assert initial == baseline['initial_state_sha256']
    cpu = torch.get_rng_state().clone(); cuda = torch.cuda.get_rng_state().clone()
    anchor = StartingPoint(model)
    assert torch.equal(cpu, torch.get_rng_state()) and torch.equal(cuda, torch.cuda.get_rng_state())
    assert float(anchor.penalty(.01).detach()) == 0
    anchor.initial_digest = anchor.digest()
    report = dict(initial_state_sha256=initial, anchor_sha256=anchor.initial_digest,
                  anchored_parameters=sum(p.numel() for _, p in anchor.params),
                  anchored_tensors=len(anchor.params), excluded_head_names=anchor.head_names,
                  initialization_exact_H=True, rng_unchanged=True,
                  formula='original BCE + 0.01/2 * SUM((inherited_parameter - original_pretrained_parameter)^2)',
                  original_adamw_weight_decay_retained=float(cfg['weight_decay']))
    (out/'n5_anchor_audit.json').write_text(json.dumps(report, indent=2))
    return anchor


def regularize(base, anchor, cfg, out, step):
    penalty = anchor.penalty(float(cfg['n5_lambda']))
    if step in (0, 50):
        report = dict(step=step, bce=float(base.detach()), penalty=float(penalty.detach()), coefficient=.01)
        assert torch.isfinite(base+penalty)
        if step == 0: assert report['penalty'] == 0
        if step == 50: assert report['penalty'] > 0
        (out/f'n5_loss_step{step:03d}.json').write_text(json.dumps(report, indent=2))
        print('N5_ACTUAL_LOSS', report, flush=True)
    return base + penalty


def finish(model, anchor, out):
    report = dict(anchor_unchanged=anchor.digest() == anchor.initial_digest,
                  all_parameters_trainable=all(p.requires_grad for p in model.parameters()),
                  model_updated=H.state_digest(model) != (out/'h_initial_sha.txt').read_text(),
                  final_penalty=float(anchor.penalty(.01).detach()))
    assert all(report[k] for k in ('anchor_unchanged','all_parameters_trainable','model_updated'))
    assert 0 < report['final_penalty'] < float('inf')
    (out/'n5_training_integrity.json').write_text(json.dumps(report, indent=2))


def adapted_source():
    s = H.adapted_source()
    replacements = [
        ('    gstep = 0', '    n5_anchor = n5_prepare(model,cfg,out_dir)\n    gstep = 0'),
        ('                    loss = loss_gt', '                    loss = n5_regularize(loss_gt,n5_anchor,cfg,out_dir,gstep)'),
        ('    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())',
         '    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())\n    n5_finish(model,n5_anchor,out_dir)'),
    ]
    for old, new in replacements:
        assert s.count(old) == 1
        s = s.replace(old,new)
    return s


if __name__ == '__main__':
    torch.set_num_threads(4)
    ns = dict(__name__='__main__', __file__=str(R/'src/train.py'), h_setup=H.setup,
              h_guard=H.guard, h_weighted_bce=H.weighted_bce, h_hashlib=hashlib,
              h_state_digest=H.state_digest, n5_prepare=prepare,
              n5_regularize=regularize, n5_finish=finish)
    exec(compile(adapted_source(), str(R/'src/train.py')+'[N5_L2SP]', 'exec'), ns)
