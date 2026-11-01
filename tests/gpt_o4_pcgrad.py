"""Two fixed tasks: c8 and the other nine labels, shared parameters only.

Yu et al., NeurIPS 2020, https://arxiv.org/abs/2001.06782.
This is a grouped-label adaptation, not a published CXR result.
"""
import torch
import torch.nn.functional as F

RECIPE = 'c8_vs_rest_shared_pcgrad'


def task_losses(logits, targets, pos_weight):
    element = F.binary_cross_entropy_with_logits(logits.float(), targets.float(),
                                                 pos_weight=pos_weight, reduction='none')
    a = element[:, 7].sum() / element.numel()
    b = torch.cat((element[:, :7], element[:, 8:]), dim=1).sum() / element.numel()
    return a, b


def parameter_groups(model):
    heads = [m for m in model.modules() if isinstance(m, torch.nn.Linear) and m.out_features == 10]
    assert len(heads) == 1
    head_ids = {id(p) for p in heads[0].parameters()}
    params = tuple(p for p in model.parameters() if p.requires_grad)
    shared = tuple(id(p) not in head_ids for p in params)
    assert sum(not x for x in shared) == 2 and any(shared)
    return params, shared


def merge(a, b, shared, project):
    """Return scaled gradients; common GradScaler scale cancels in projection."""
    assert len(a) == len(b) == len(shared) and project in (False, True)
    x = torch.cat([g.reshape(-1).float() for g, use in zip(a, shared) if use])
    y = torch.cat([g.reshape(-1).float() for g, use in zip(b, shared) if use])
    dot, aa, bb = torch.dot(x, y), torch.dot(x, x), torch.dot(y, y)
    vals = torch.stack((dot, aa, bb)).detach().cpu().tolist()
    finite = all(__import__('math').isfinite(v) for v in vals)
    conflict = finite and vals[0] < 0 and vals[1] > 0 and vals[2] > 0
    ca = vals[0] / vals[1] if conflict and project else 0.
    cb = vals[0] / vals[2] if conflict and project else 0.
    # Original per-task vectors in BOTH projections; no in-place or sequential bias.
    result = tuple((ga + gb - cb * gb - ca * ga) if use and project and conflict else ga + gb
                   for ga, gb, use in zip(a, b, shared))
    cosine = vals[0] / (vals[1] * vals[2])**.5 if finite and vals[1] > 0 and vals[2] > 0 else None
    return result, dict(finite_shared_statistics=finite, conflict=conflict,
                        projected=bool(project and conflict), cosine=cosine)


def backward(logits, targets, pos_weight, scaler, params, shared, project):
    first, other = task_losses(logits, targets, pos_weight)
    a = torch.autograd.grad(scaler.scale(first), params, retain_graph=True)
    b = torch.autograd.grad(scaler.scale(other), params)
    combined, info = merge(a, b, shared, project)
    for p, g in zip(params, combined):
        assert p.grad is None, 'Only grad_accum=1 is supported'
        p.grad = g
    return info
