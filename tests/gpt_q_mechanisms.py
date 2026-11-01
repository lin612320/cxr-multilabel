"""Fixed Round Q mechanisms; no architecture, global RNG, or inference changes."""
import hashlib
import json
import math
import numpy as np
import torch
from torch.optim import Optimizer


def train_image_prior(labels):
    """Count hard labels from training images only (not unique-study weighting)."""
    y = np.asarray(labels)
    if y.ndim != 2 or y.shape[1] != 10 or y.shape[0] == 0:
        raise ValueError('Expected nonempty training image by ten-class labels')
    if not np.isfinite(y).all() or not np.logical_or(y == 0, y == 1).all():
        raise ValueError('Prior must use unchanged binary training labels')
    return y.astype(np.float64).mean(axis=0).astype(np.float32)


def prior_targets(labels, prior, epsilon):
    if not 0 <= float(epsilon) < 1:
        raise ValueError('epsilon outside [0,1)')
    if float(epsilon) == 0:
        return labels
    return labels * (1.0-float(epsilon)) + prior.to(labels) * float(epsilon)


class PriorSmoothedBCE(torch.nn.Module):
    def __init__(self, criterion, prior, epsilon=0.05, audit_path=None, audit=None):
        super().__init__()
        self.criterion = criterion
        self.register_buffer('prior', prior.detach().clone())
        self.epsilon = float(epsilon)
        self.calls = 0
        self.audit_path, self.audit = audit_path, dict(audit or {})

    def forward(self, logits, labels):
        target = prior_targets(labels, self.prior, self.epsilon)
        value = self.criterion(logits, target)
        if self.calls == 0 and self.audit_path is not None:
            with torch.no_grad():
                native = self.criterion(logits, labels)
                self.audit.update(first_native_bce=float(native), first_training_loss=float(value.detach()),
                                  first_target_min=float(target.min()), first_target_max=float(target.max()))
            self.audit_path.write_text(json.dumps(self.audit, indent=2))
        self.calls += 1
        return value


class Lion(Optimizer):
    """Unfused Lion: sign(beta1*m+(1-beta1)*g), then beta2 momentum.

    Decoupled weight decay is applied only to parameters with gradients.
    Standard Optimizer hooks allow GradScaler to audit successful calls.
    LR and WD are already transformed in the fixed config, never here.
    """
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        if not math.isfinite(lr) or lr < 0 or not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError('Invalid Lion lr/weight_decay')
        if len(betas) != 2 or any(not 0 <= b < 1 for b in betas):
            raise ValueError('Invalid Lion betas')
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group['betas']
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError('Lion does not support sparse gradients')
                state = self.state[p]
                if not state:
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                m = state['exp_avg']
                p.mul_(1.0-group['lr']*group['weight_decay'])
                update = m.mul(beta1).add_(g, alpha=1.0-beta1).sign_()
                p.add_(update, alpha=-group['lr'])
                m.mul_(beta2).add_(g, alpha=1.0-beta2)
        return loss


class StepAudit:
    def __init__(self, opt):
        assert not opt.defaults.get('fused')
        self.calls = self.zero_lr = 0
        self.lr_sum = [0.0] * len(opt.param_groups)
        self.handle = opt.register_step_post_hook(self.after_step)

    def after_step(self, opt, args, kwargs):
        self.calls += 1
        self.zero_lr += int(all(g['lr'] == 0 for g in opt.param_groups))
        for i, group in enumerate(opt.param_groups):
            self.lr_sum[i] += float(group['lr'])


def optimizer_factory(params, weight_decay, cfg):
    if cfg['q_variant'] == 'lion':
        return Lion(params, betas=(0.9, 0.99), weight_decay=weight_decay)
    return torch.optim.AdamW(params, weight_decay=weight_decay)


def criterion_factory(criterion, tr, cfg, out, device):
    prior = train_image_prior(tr.labels)
    epsilon = float(cfg.get('q_smoothing', 0.0))
    assert epsilon == (0.05 if cfg['q_variant'] == 'prior_ls' else 0.0)
    hard = np.ascontiguousarray(tr.labels, dtype=np.float32)
    report = dict(q_member=cfg['q_member'], q_variant=cfg['q_variant'], epsilon=epsilon,
                  prior_source='training image hard-label counts only', train_images=len(tr),
                  prior=prior.tolist(), hard_labels_sha256=hashlib.sha256(hard.tobytes()).hexdigest(),
                  prior_sha256=hashlib.sha256(prior.tobytes()).hexdigest(),
                  pos_weight_source='original compute_pos_weight on unchanged hard training labels',
                  pos_weight=criterion.pos_weight.detach().cpu().tolist(),
                  control_returns_original_criterion=epsilon == 0,
                  additional_forward=False, additional_rng=False)
    (out/'q_loss_audit.json').write_text(json.dumps(report, indent=2))
    if epsilon == 0:
        return criterion
    return PriorSmoothedBCE(criterion, torch.as_tensor(prior, device=device), epsilon,
                            out/'q_loss_audit.json', report)
