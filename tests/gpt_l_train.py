"""Train-only shallow feature style mixing; fixed H control otherwise.

Method: Zhou et al., ICLR 2021, https://arxiv.org/abs/2104.02008.
Independent random streams preserve the original augmentation and data order.
"""
import hashlib
import json
from datetime import datetime
import numpy as np
import torch
import gpt_h_train as H

R = H.R
DEADLINE = datetime.fromisoformat('2026-10-31T17:20:00+08:00').timestamp()
H.DEADLINE = DEADLINE
SPEC = dict(p=.5, alpha=.1, eps=1e-6, feature_indices=[1, 3])


class StyleHook:
    def __init__(self, seed, p=.5, alpha=.1, eps=1e-6):
        self.rng = np.random.default_rng(seed)
        self.p, self.alpha, self.eps = p, alpha, eps
        self.train_calls = self.mixed_calls = self.eval_calls = 0

    @staticmethod
    def mix(x, lam, perm, eps=1e-6):
        # FP32 statistics avoid half-precision variance overflow.
        v = x.float()
        mean = v.mean((2, 3), keepdim=True).detach()
        std = (v.var((2, 3), keepdim=True, unbiased=True) + eps).sqrt().detach()
        mixed_mean = lam * mean + (1 - lam) * mean[perm]
        mixed_std = lam * std + (1 - lam) * std[perm]
        return (((v - mean) / std) * mixed_std + mixed_mean).to(x.dtype)

    def __call__(self, module, inputs, output):
        if not module.training:
            self.eval_calls += 1
            return output
        self.train_calls += 1
        assert output.ndim == 4 and output.shape[-1] * output.shape[-2] > 1
        if len(output) < 2 or self.rng.random() >= self.p:
            return output
        lam = torch.as_tensor(self.rng.beta(self.alpha, self.alpha, (len(output), 1, 1, 1)),
                              device=output.device, dtype=torch.float32)
        perm = torch.as_tensor(self.rng.permutation(len(output)), device=output.device)
        self.mixed_calls += 1
        return self.mix(output, lam, perm, self.eps)


def attach(model, cfg, out):
    assert cfg['model'] in ('convnext_small', 'convnext_base')
    assert cfg['l_mixstyle'] == SPEC and cfg['h_patient_power'] == 0
    before = H.state_digest(model)
    hooks = []
    for index in SPEC['feature_indices']:
        hook = StyleHook(int(cfg['seed']) + 71000 + index, SPEC['p'], SPEC['alpha'], SPEC['eps'])
        handle = model.features[index].register_forward_hook(hook)
        hooks.append((index, hook, handle))
    assert H.state_digest(model) == before
    (out / 'l_style_protocol.json').write_text(json.dumps(dict(spec=SPEC,
        independent_rng=True, added_parameters=0, inference_identity=True,
        attached_initial_state_sha256=before), indent=2))
    return hooks


def setup(tr, va, cfg, out, device):
    assert cfg['l_mixstyle'] == SPEC
    for key in ('k_layer_decay', 'i_probe_epochs', 'j_robust'):
        assert not cfg.get(key), key
    return H.setup(tr, va, cfg, out, device)


def finish(model, hooks, out):
    stats = [dict(feature=index, train_calls=h.train_calls, mixed_calls=h.mixed_calls,
                  eval_calls=h.eval_calls) for index, h, _ in hooks]
    assert all(s['mixed_calls'] > 0 and s['eval_calls'] > 0 for s in stats)
    before = H.state_digest(model)
    for _, _, handle in hooks:
        handle.remove()
    assert H.state_digest(model) == before
    assert all(p.requires_grad for p in model.parameters())
    assert before != (out / 'h_initial_sha.txt').read_text()
    (out / 'l_training_integrity.json').write_text(json.dumps(dict(
        all_parameters_trainable=True, model_updated=True, hooks_removed_before_export=True,
        added_parameters_zero=True, training_mix_executed=True, evaluation_bypassed=True), indent=2))
    (out / 'l_style_counts.json').write_text(json.dumps(stats, indent=2))


def adapted_source():
    s = H.adapted_source()
    for old, new in [
        ('    gstep = 0', '    l_hooks = l_attach(model, cfg, out_dir)\n    gstep = 0'),
        ('    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())',
         '    l_finish(model, l_hooks, out_dir)\n    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())'),
    ]:
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    return s


if __name__ == '__main__':
    torch.set_num_threads(4)
    ns = dict(__name__='__main__', __file__=str(R/'src/train.py'), h_setup=setup,
              h_guard=H.guard, h_weighted_bce=H.weighted_bce, h_hashlib=hashlib,
              h_state_digest=H.state_digest, l_attach=attach, l_finish=finish)
    exec(compile(adapted_source(), str(R/'src/train.py')+'[round_L_adapter]', 'exec'), ns)
