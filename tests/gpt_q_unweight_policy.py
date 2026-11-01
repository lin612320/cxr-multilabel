"""Fixed training-prior-inspired study-score transform; pure NumPy only.

This is a preregistered score transform, not a claim that a finite network or
an image-mean score is a calibrated study posterior. No labels are accepted by
the transform or fusion functions. Production weights are defined from current
official TRAIN image hard labels; H weights use its respective training fold.
Equivalence to old checkpoint loss weights requires a separate provenance
review and is not presumed by this implementation.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

MEMBERS = {
    'g04': 'g04_densenet201_320_e10_s42_full',
    'i05': 'i05_efficientnetv2s_full_e6_grouped_hflip_s7',
    'k01': 'k01_convnext_t_320_e25_s7_full',
    'k04': 'k04_convnext_s_320_e25_s42_full',
    'm02': 'm02_convnext_t_ssl_320_e10_s42_full',
    't02': 't02_efficientnetv2s_full_e8_grouped_hflip_s7',
    'w02': 'w02_convnextbase_full_e10_grouped_hflip_s7',
}
_ROWS = (
    ('k01', 't02', 'w02'), ('g04', 'i05'), ('g04', 'k01', 'k04'),
    ('k04', 't02', 'w02'), ('g04', 'k01', 'm02', 'w02'),
    ('k04', 'm02', 't02', 'w02'), ('g04', 'm02', 'w02'),
    ('i05', 'k04', 'm02', 't02'), ('g04', 'w02'), ('g04', 'k01', 'w02'),
)
ORIGINAL_TABLE = {f'c{i + 1}': [MEMBERS[n] for n in row]
                  for i, row in enumerate(_ROWS)}
RECIPE = 'original7_studymean_train_prior_inverse_fixed_table'


def _probabilities(value):
    p = np.asarray(value, dtype=np.float64)
    assert p.ndim == 2 and p.shape[1] == 10 and p.shape[0] > 0, p.shape
    assert np.isfinite(p).all(), 'nonfinite probability'
    assert ((p >= 0.) & (p <= 1.)).all(), 'probability outside [0,1]'
    return p


def unweight(p_study, pos_weight):
    """Map already aggregated study means by p / (p + w * (1-p)).

    Do not call on images and then aggregate: that is a different recipe.
    No epsilon or clipping is applied, including to exact 0/1 endpoints.
    """
    p = _probabilities(p_study)
    w = np.asarray(pos_weight, dtype=np.float64)
    assert w.shape == (10,) and np.isfinite(w).all() and (w > 0.).all(), w
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        denominator = p + w[None, :] * (1. - p)
        result = p / denominator
    assert np.isfinite(result).all() and ((result >= 0.) & (result <= 1.)).all()
    return result


def pos_weight_from_counts(n_images, positive_counts):
    """Reconstruct train.compute_pos_weight's float32 capped result.

    The caller must supply image hard-label counts from the preregistered
    current official TRAIN (production) or respective H training fold (OOF),
    never validation/study counts or a guessed full-dataset size. Equality
    to an old checkpoint's actual historical weight is a separate question.
    """
    assert isinstance(n_images, (int, np.integer)) and n_images > 0
    pos = np.asarray(positive_counts, dtype=np.float64)
    assert pos.shape == (10,) and np.isfinite(pos).all()
    assert ((pos >= 0) & (pos <= n_images) & (pos == np.floor(pos))).all()
    weight = ((float(n_images) - pos) / np.maximum(pos, 1.)).astype(np.float32)
    weight = np.minimum(weight, np.float32(20.)).astype(np.float64)
    # A class positive in every training image would give weight zero, for
    # which the registered inverse is undefined; fail rather than invent eps.
    assert np.isfinite(weight).all() and (weight > 0.).all()
    return weight


def validate_original_table(table):
    assert isinstance(table, Mapping)
    assert set(table) == set(ORIGINAL_TABLE), 'must retain all 10 original rows'
    for c, row in ORIGINAL_TABLE.items():
        assert list(table[c]) == row, ('original table/order changed', c)
    return sorted(MEMBERS.values())


def assert_member_rank_unchanged(before, after):
    """Verify exact ties and strict between-value order, without labels.

    Monotonicity is exact in real arithmetic. Floating-point collisions are
    possible in extreme inputs; those are rejected, not hidden with AUC tol.
    Equal per-class ranking proves unchanged ROC AUC for every possible label
    assignment (including tied predictions and exact 0/1 endpoints).
    """
    p, q = _probabilities(before), _probabilities(after)
    assert p.shape == q.shape
    for c in range(10):
        order = np.argsort(p[:, c], kind='stable')
        pp, qq = p[order, c], q[order, c]
        ties = pp[1:] == pp[:-1]
        assert np.all(qq[1:][ties] == qq[:-1][ties]), ('tie split', c)
        assert np.all(qq[1:][~ties] > qq[:-1][~ties]), ('order/tie changed', c)
    return True


def fuse_study_members(members, table, pos_weights=None):
    """Original equal-weight per-class fusion, with optional fixed inverse.

    Inputs must already be aligned to identical ordered study IDs by caller.
    Output remains float64: do not cast to float32 before ranking or runtime
    reference comparison. The unchanged-table reference uses pos_weights=None.
    """
    names = validate_original_table(table)
    assert set(members) == set(names), 'must provide exactly the original seven'
    if pos_weights is not None:
        assert set(pos_weights) == set(names), 'registered per-member weights required'
    arrays = {}
    shape = None
    for name in names:
        p = _probabilities(members[name])
        shape = p.shape if shape is None else shape
        assert p.shape == shape, 'unaligned shapes'
        if pos_weights is not None:
            transformed = unweight(p, pos_weights[name])
            assert_member_rank_unchanged(p, transformed)
            arrays[name] = transformed
        else:
            arrays[name] = p
    return np.stack([
        np.mean([arrays[name][:, c] for name in table[f'c{c + 1}']],
                axis=0, dtype=np.float64)
        for c in range(10)
    ], axis=1)
