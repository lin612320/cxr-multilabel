"""Fixed classifier-input inverted dropout with an isolated device RNG.

This adapter owns no model parameters/buffers. It hooks only the existing
ConvNeXt-base ten-class Linear input, after LayerNorm and Flatten. All counters
describe attempted training forwards, including any later AMP-skipped update.
"""
import hashlib
import math

import torch

RECIPE = 'w02_classifier_input_dropout_p0.2_epoch6'


def _tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class ClassifierInputDropout:
    def __init__(self, model, p=.2, seed=20261101, require_cuda=True):
        self.p = float(p)
        assert math.isfinite(self.p) and 0 <= self.p < 1
        assert isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed < 2**63
        self.seed, self.model = seed, model
        assert isinstance(model.classifier, torch.nn.Sequential) and len(model.classifier) == 3
        assert isinstance(model.classifier[1], torch.nn.Flatten)
        assert isinstance(model.classifier[0], torch.nn.LayerNorm)
        assert tuple(model.classifier[0].normalized_shape) == (1024,)
        self.target = model.classifier[2]
        assert isinstance(self.target, torch.nn.Linear)
        assert (self.target.in_features, self.target.out_features) == (1024, 10)
        params = tuple(model.parameters())
        assert params and all(x.requires_grad for x in params)
        devices = {x.device for x in params}
        assert len(devices) == 1
        self.device = next(iter(devices))
        assert all(x.device == self.device for x in model.buffers())
        assert self.target.weight.device == self.device
        if require_cuda:
            assert self.device.type == 'cuda', 'Production masks require the same CUDA device as the model'
        assert self.device.type in ('cpu', 'cuda')

        cpu = torch.get_rng_state().clone()
        cuda = torch.cuda.get_rng_state(self.device).clone() if self.device.type == 'cuda' else None
        keys_before = tuple(model.state_dict().keys())
        param_ids = tuple(id(x) for x in params)
        buffer_ids = tuple(id(x) for x in model.buffers())
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed)
        assert self.generator.device == self.device
        self.initial_private_rng_sha256 = _tensor_sha(self.generator.get_state())
        self.calls = self.eval_calls = self.mask_draw_calls = self.training_examples = 0
        self.total_elements = 0
        self.shapes = {}
        self.first_mask_sha256 = self.first_mask_shape = None
        self.closed = False
        # Device-side reductions only while training: no per-step .item(), no
        # parameter loop/sync, and no global RNG draw. First bool mask is copied
        # once for provenance; final accumulated statistics are copied once.
        self.dropped_per_channel = torch.zeros(1024, dtype=torch.int64, device=self.device)
        self.nonfinite_counts = torch.zeros(2, dtype=torch.int64, device=self.device)
        self.handle = self.target.register_forward_pre_hook(self._pre_hook)
        self.setup_state_dict_keys_unchanged = tuple(model.state_dict().keys()) == keys_before
        self.setup_parameter_identities_unchanged = tuple(id(x) for x in model.parameters()) == param_ids
        self.setup_buffer_identities_unchanged = tuple(id(x) for x in model.buffers()) == buffer_ids
        self.setup_global_cpu_rng_unchanged = torch.equal(cpu, torch.get_rng_state())
        self.setup_global_cuda_rng_unchanged = (torch.equal(cuda, torch.cuda.get_rng_state(self.device))
                                                if cuda is not None else None)
        assert self.setup_state_dict_keys_unchanged and self.setup_parameter_identities_unchanged
        assert self.setup_buffer_identities_unchanged and self.setup_global_cpu_rng_unchanged
        assert cuda is None or self.setup_global_cuda_rng_unchanged

    @property
    def training_calls(self):
        return self.calls

    def _pre_hook(self, module, inputs):
        assert not self.closed and module is self.target
        if not self.model.training or not module.training:
            self.eval_calls += 1
            return None  # Original input object is untouched during inference.
        assert isinstance(inputs, tuple) and len(inputs) == 1
        x = inputs[0]
        assert isinstance(x, torch.Tensor) and x.is_floating_point()
        assert x.ndim == 2 and x.shape[1] == 1024 and x.shape[0] > 0
        assert x.device == self.device
        self.calls += 1
        self.training_examples += int(x.shape[0])
        self.total_elements += x.numel()
        shape = str(tuple(x.shape))
        self.shapes[shape] = self.shapes.get(shape, 0) + 1
        if self.p == 0:
            # No RNG draw, multiply, copy or cast: p0 is a strict identity for
            # outputs, gradients and optimizer states, not a tolerance claim.
            return None
        keep = torch.rand(x.shape, dtype=torch.float32, device=self.device,
                          generator=self.generator) >= self.p
        self.mask_draw_calls += 1
        self.dropped_per_channel.add_((~keep).sum(dim=0))
        if self.first_mask_sha256 is None:
            # A boolean keep-mask is finite by construction. No input finite
            # test controls whether/dropout when a mask is drawn.
            self.first_mask_sha256 = _tensor_sha(keep)
            self.first_mask_shape = list(keep.shape)
        output = x * (keep.to(dtype=x.dtype) * (1.0 / (1.0 - self.p)))
        self.nonfinite_counts[0].add_((~torch.isfinite(x.detach())).sum())
        self.nonfinite_counts[1].add_((~torch.isfinite(output.detach())).sum())
        return (output,)

    def close(self):
        if not self.closed:
            self.handle.remove()
            self.closed = True

    def report(self):
        counts = self.dropped_per_channel.detach().cpu().tolist()
        nonfinite = self.nonfinite_counts.detach().cpu().tolist()
        dropped = int(sum(counts))
        assert 0 <= dropped <= self.total_elements
        return dict(recipe=RECIPE, hook_target='classifier.2 input after LayerNorm and Flatten',
                    input_shape='B,1024', p=self.p, inverted_scale=1.0 / (1.0 - self.p),
                    private_seed=self.seed, generator_device=str(self.generator.device),
                    training_calls=self.calls, eval_calls=self.eval_calls, mask_draw_calls=self.mask_draw_calls,
                    training_examples=self.training_examples, total_elements=self.total_elements,
                    dropped_elements=dropped, kept_elements=self.total_elements - dropped,
                    drop_fraction=dropped / self.total_elements if self.total_elements else None,
                    dropped_elements_per_channel=counts, observed_training_shapes=self.shapes,
                    first_finite_mask_sha256=self.first_mask_sha256, first_mask_shape=self.first_mask_shape,
                    first_mask_dtype='bool', mask_finite_by_construction=True,
                    nonfinite_input_elements=int(nonfinite[0]), nonfinite_output_elements=int(nonfinite[1]),
                    finite_statistics_apply_only_when_p_positive=True,
                    initial_private_rng_sha256=self.initial_private_rng_sha256,
                    final_private_rng_sha256=_tensor_sha(self.generator.get_state()),
                    setup_global_cpu_rng_unchanged=self.setup_global_cpu_rng_unchanged,
                    setup_global_cuda_rng_unchanged=self.setup_global_cuda_rng_unchanged,
                    setup_state_dict_keys_unchanged=self.setup_state_dict_keys_unchanged,
                    setup_parameter_identities_unchanged=self.setup_parameter_identities_unchanged,
                    setup_buffer_identities_unchanged=self.setup_buffer_identities_unchanged,
                    all_original_parameters_trainable=all(x.requires_grad for x in self.model.parameters()),
                    no_new_parameters_or_state_dict_buffers=True, eval_identity=True,
                    hook_closed=self.closed, no_additional_backbone_forward=True,
                    global_stochastic_depth_rng_draws_unchanged_by_private_mask_generation=True,
                    identical_training_trajectory_claimed=False,
                    counters_are_attempted_forwards_not_successful_optimizer_updates=True,
                    resume_from_intermediate_checkpoint_supported=False)


# Short alias for smoke callers; same implementation, no alternative recipe.
HeadDropout = ClassifierInputDropout
