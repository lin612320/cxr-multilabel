"""Fixed pre-AdamW gradient centralization for Conv2d/Linear weights only."""
import torch

RECIPE = 'k04_conv_linear_gradient_centralization_epoch7'


class GradientCentralizer:
    def __init__(self, model, enabled=True):
        self.enabled = enabled
        self.weights = [(n+'.weight', m.weight) for n,m in model.named_modules()
                        if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))]
        assert self.weights and len({id(p) for _,p in self.weights}) == len(self.weights)
        assert all(p.requires_grad and p.ndim >= 2 for _,p in self.weights)
        self.calls = 0
        self.first_finite = None

    @torch.no_grad()
    def apply(self):
        self.calls += 1
        if not self.enabled:
            return
        gs = [p.grad for _,p in self.weights]
        assert all(g is not None and not g.is_sparse and g.dtype == torch.float32 for g in gs)
        audit = self.first_finite is None
        if audit:
            audit = bool(torch.stack([torch.isfinite(g).all() for g in gs]).all())
        removed = []; before = []
        for g in gs:
            dims = tuple(range(1,g.ndim))
            mean = g.mean(dim=dims,keepdim=True)
            if audit:
                removed.append(mean.square().sum()*(g.numel()/mean.numel()))
                before.append(g.square().sum())
            g.sub_(mean)
        if audit:
            energy = torch.stack(before).sum()
            removed_energy = torch.stack(removed).sum()
            residual = torch.stack([g.mean(tuple(range(1,g.ndim))).abs().max() for g in gs]).max()
            values = torch.stack([energy,removed_energy,residual]).cpu().tolist()
            self.first_finite = dict(attempt=self.calls,original_gradient_squared_norm=values[0],
                removed_squared_norm=values[1],max_residual_slice_mean=values[2],
                removed_energy_fraction=values[1]/max(values[0],1e-30))
            assert values[0] > 0 and values[1] > 0 and values[1] <= values[0]*1.00001

    def report(self):
        return dict(recipe=RECIPE,enabled=self.enabled,attempted_projection_calls=self.calls,
                    weight_names=[n for n,_ in self.weights],weight_count=len(self.weights),
                    weight_elements=sum(p.numel() for _,p in self.weights),
                    first_finite=self.first_finite,stage='after AMP unscale, before original clip5 and AdamW',
                    biases_norms_layerscale_excluded=True,new_linear_head_included=True,
                    adaptive_update_and_decoupled_weight_decay_not_projected=True)
