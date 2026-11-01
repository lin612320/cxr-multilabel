"""Fixed unitwise AGC on backbone Conv2d/Linear weights, before original clip5/AdamW."""
import torch
RECIPE = 'k04_backbone_agc_lambda0.01_eps0.001_epoch7'

class AdaptiveClipper:
    def __init__(self,model,enabled=True):
        self.enabled=enabled;self.clipping=.01;self.eps=.001
        heads=[m.weight for n,m in model.named_modules() if n.endswith('classifier.2') and isinstance(m,torch.nn.Linear)]
        assert len(heads)==1 and heads[0].shape[0]==10
        self.weights=[(n+'.weight',m.weight) for n,m in model.named_modules()
            if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear)) and m.weight is not heads[0]]
        assert self.weights and len({id(p) for _,p in self.weights})==len(self.weights)
        assert all(p.requires_grad and p.ndim>=2 for _,p in self.weights)
        self.calls=0;self.first_finite=None;self.totals=None

    @torch.no_grad()
    def apply(self):
        self.calls+=1
        if not self.enabled:return
        gs=[p.grad for _,p in self.weights]
        assert all(g is not None and not g.is_sparse and g.dtype==torch.float32 for g in gs)
        audit=self.first_finite is None
        if audit:audit=bool(torch.stack([torch.isfinite(g).all() for g in gs]).all())
        counts=[];energies=[];errors=[]
        for (_,p),g in zip(self.weights,gs):
            dims=tuple(range(1,g.ndim))
            pn=p.norm(2,dim=dims,keepdim=True).clamp_min(self.eps)
            gn=g.norm(2,dim=dims,keepdim=True)
            limit=pn*self.clipping
            finite=torch.isfinite(gn)
            clipped=finite & (gn>limit)
            factor=torch.where(clipped,limit/gn.clamp_min(1e-6),torch.ones_like(gn))
            if audit:energies.append(g.square().sum())
            g.mul_(factor)
            counts.append(torch.stack([finite.sum(),clipped.sum()]).to(torch.float64))
            if audit:errors.append((g.norm(2,dim=dims,keepdim=True)-limit).clamp_min(0).max())
        values=torch.stack(counts).sum(0)
        if self.totals is None:self.totals=torch.zeros_like(values)
        self.totals.add_(values)
        if audit:
            before=torch.stack(energies).sum()
            after=torch.stack([g.square().sum() for g in gs]).sum()
            a=torch.stack([before,after,torch.stack(errors).max(),values[1].float()]).cpu().tolist()
            self.first_finite=dict(attempt=self.calls,before_squared_norm=a[0],after_squared_norm=a[1],
                max_norm_cap_excess=a[2],clipped_units=int(a[3]))
            assert a[1]<=a[0]*1.00001 and a[2]<1e-5

    def report(self):
        vals=self.totals.cpu().tolist() if self.totals is not None else [0,0]
        return dict(recipe=RECIPE,enabled=self.enabled,clipping=self.clipping,epsilon=self.eps,
            attempted_clipping_calls=self.calls,weight_names=[n for n,_ in self.weights],
            weight_count=len(self.weights),weight_elements=sum(p.numel() for _,p in self.weights),
            finite_unit_visits=int(vals[0]),clipped_unit_visits=int(vals[1]),first_finite=self.first_finite,
            new_linear_head_excluded=True,biases_norms_layerscale_excluded=True,
            stage='after AMP unscale, before original global clip5 and AdamW',
            nonfinite_units_preserved_for_original_AMP_skip=True,
            adaptive_update_and_decoupled_weight_decay_not_bounded=True,
            counts_include_attempts_not_only_successful_optimizer_steps=True)
