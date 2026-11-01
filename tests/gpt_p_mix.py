"""Fixed hidden-state interpolation; original model and global RNG are untouched."""
import hashlib
import numpy as np
import torch

RECIPE = 'k04_features5_manifold_alpha2_p0.5_epoch7'


def interpolate(value, permutation, weight):
    return weight * value + (1.0 - weight) * value.index_select(0, permutation)


class FeatureMixer:
    def __init__(self, model, enabled, seed=20261101):
        assert isinstance(enabled, bool)
        assert hasattr(model, 'features') and len(model.features) == 8
        self.model = model
        self.enabled = enabled
        self.rng = np.random.default_rng(seed)
        self.active = False
        self.batches = self.selected = self.mixed = self.hook_calls = 0
        self.event_hash = hashlib.sha256()
        self.weight_sum = 0.0
        self.permutation = None
        self.handle = model.features[5].register_forward_hook(self.hook)

    def begin(self, labels):
        assert self.model.training and labels.ndim == 2 and labels.shape[1] == 10
        selected = bool(self.rng.random() < .5)
        weight = float(self.rng.beta(2.0, 2.0))
        permutation = self.rng.permutation(len(labels)).astype(np.int64)
        self.event_hash.update(np.asarray([selected, weight], np.float64).tobytes())
        self.event_hash.update(permutation.tobytes())
        self.permutation = torch.from_numpy(permutation).to(labels.device)
        self.weight = weight
        self.active = self.enabled and selected
        self.hook_calls = 0
        self.batches += 1
        self.selected += int(selected)
        self.mixed += int(self.active)
        self.weight_sum += weight
        self.labels = interpolate(labels, self.permutation, weight) if self.active else labels

    def hook(self, module, inputs, output):
        if not module.training:
            return output
        assert self.permutation is not None, 'Training forward requires begin(labels)'
        assert output.ndim == 4 and output.shape[0] == len(self.permutation)
        assert output.shape[1] == 384, output.shape
        self.hook_calls += 1
        assert self.hook_calls == 1
        return interpolate(output, self.permutation, self.weight) if self.active else output

    def targets(self):
        assert self.hook_calls == 1
        return self.labels

    def report(self):
        return dict(recipe=RECIPE, enabled=self.enabled, layer='features.5', alpha=2.0,
                    probability=.5, batches=self.batches, selected_batches=self.selected,
                    mixed_batches=self.mixed, mean_sampled_lambda=self.weight_sum/max(1,self.batches),
                    private_rng_event_sha256=self.event_hash.hexdigest(), seed=20261101,
                    inference_identity=True, global_rng_not_used=True,
                    labels='same convex combination as features; original auto pos_weight retained')

    def remove(self):
        self.handle.remove()
