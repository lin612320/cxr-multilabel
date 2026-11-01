"""Same historical H training, one fixed deterministic image-domain transformation."""
import hashlib
import json
import numpy as np
import torch
import gpt_h_train as H
from gpt_o_policy import DEADLINE
from gpt_o2_window import RECIPE, window, wrap_cache

R = H.R
H.DEADLINE = DEADLINE


def install(tr, va, cfg, out):
    assert cfg['o2_window'] == RECIPE and cfg['model'] == 'convnext_small'
    assert cfg['h_stop_epoch'] == 7 and cfg['epochs'] == 25
    assert cfg['h_patient_power'] == 0 and not cfg.get('n4_lambda')
    old = tr.cache
    rng = torch.get_rng_state().clone()
    sample = old.image(tr.indices[0]).copy()
    original_hash = hashlib.sha256(sample.tobytes()).hexdigest()
    tr.cache, va.cache = wrap_cache(tr.cache), wrap_cache(va.cache)
    np.testing.assert_array_equal(tr.cache.image(tr.indices[0]), window(sample))
    np.testing.assert_array_equal(old.image(tr.indices[0]), sample)
    assert torch.equal(rng, torch.get_rng_state())
    report = dict(recipe=RECIPE, train_and_valid_same_transform=True,
                  original_cache_unmodified=True, rng_unchanged=True,
                  first_original_sha256=original_hash,
                  first_transformed_sha256=hashlib.sha256(window(sample).tobytes()).hexdigest(),
                  original_global_normalization_and_augmentation_retained=True)
    (out/'o2_input_audit.json').write_text(json.dumps(report, indent=2))


def finish(model, out):
    report = dict(all_parameters_trainable=all(p.requires_grad for p in model.parameters()),
                  model_updated=H.state_digest(model)!=(out/'h_initial_sha.txt').read_text())
    assert all(report.values())
    (out/'o2_training_integrity.json').write_text(json.dumps(report, indent=2))


def adapted_source():
    s = H.adapted_source()
    edits = [
        ('    h_weights = h_setup(tr, va, cfg, out_dir, device)',
         '    h_weights = h_setup(tr, va, cfg, out_dir, device)\n    o2_install(tr,va,cfg,out_dir)'),
        ('    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())',
         '    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())\n    o2_finish(model,out_dir)')]
    for old, new in edits:
        assert s.count(old) == 1
        s = s.replace(old, new)
    return s


if __name__ == '__main__':
    torch.set_num_threads(4)
    ns = dict(__name__='__main__', __file__=str(R/'src/train.py'),
              h_setup=H.setup, h_guard=H.guard, h_weighted_bce=H.weighted_bce,
              h_hashlib=hashlib, h_state_digest=H.state_digest,
              o2_install=install, o2_finish=finish)
    exec(compile(adapted_source(), str(R/'src/train.py')+'[O2_window]', 'exec'), ns)
