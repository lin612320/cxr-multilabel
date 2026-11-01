"""Fixed removal of training stochastic depth; inference and learned tensors unchanged."""
import torch
from torchvision.ops import StochasticDepth

RECIPE = 'k04_stochastic_depth_off_epoch7'


def disable_depth(model, require_convnext_small=True):
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, StochasticDepth)]
    before = [float(m.p) for _, m in layers]
    if require_convnext_small:
        assert len(layers) == 36 and abs(max(before)-.4) < 1e-9
        assert all(abs(p-.4*i/35) < 1e-9 for i, p in enumerate(before))
        assert not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    assert layers
    for _, m in layers:
        m.p = 0.0
    return dict(names=[n for n, _ in layers], original_probabilities=before,
                new_probabilities=[float(m.p) for _, m in layers],
                mode='Only StochasticDepth.p changed; no global eval or parameter freezing')


def assert_depth_off(model):
    layers = [m for m in model.modules() if isinstance(m, StochasticDepth)]
    assert len(layers) == 36 and all(m.p == 0 for m in layers)
    assert all(p.requires_grad for p in model.parameters())

