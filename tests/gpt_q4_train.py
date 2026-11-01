"""Q4 fixed w02 classifier-input dropout; otherwise the exact Q control trainer."""
import hashlib
import json
from datetime import datetime
from types import SimpleNamespace

import torch

import gpt_q_train as Q
from gpt_q4_mechanism import ClassifierInputDropout, RECIPE

H, R = Q.H, Q.R
HARD_DEADLINE = datetime.fromisoformat('2026-11-01T18:15:00+08:00').timestamp()


def validate_config(cfg):
    Q.validate_config(cfg)
    assert cfg['q_member'] == 'w02' and cfg['q_variant'] == 'control'
    assert cfg['q4_recipe'] == RECIPE
    assert float(cfg['q4_dropout']) == .2 and cfg['q4_private_seed'] == 20261101
    assert cfg['valid_official'] is True
    assert cfg['h_stop_epoch'] == 6 and cfg['epochs'] == 10 and cfg['q_smoothing'] == 0
    deadline = datetime.fromisoformat(cfg['q_deadline'])
    assert deadline.tzinfo is not None and deadline.timestamp() <= HARD_DEADLINE
    assert not cfg.get('resume') and not cfg.get('resume_from')


def setup(tr, va, cfg, out, device):
    validate_config(cfg)
    value = Q.setup(tr, va, cfg, out, device)
    path = out / 'h_protocol.json'
    protocol = json.loads(path.read_text())
    protocol.update(q4_recipe=RECIPE, q4_dropout=.2, q4_private_seed=20261101,
                    q4_hook_target='classifier.2 input after LayerNorm+Flatten, B1024',
                    q4_private_generator_device='same CUDA device as model',
                    q4_eval_identity=True, q4_original_stochastic_depth_unchanged=True,
                    q4_training_trajectory_identity_claimed=False)
    path.write_text(json.dumps(protocol, indent=2))
    return value


def prepare(model, opt, cfg, out):
    validate_config(cfg)
    original = Q.prepare(model, opt, cfg, out)
    state_before = H.state_digest(model)
    sd_before = [(name, float(module.p)) for name, module in model.named_modules()
                 if type(module).__name__ == 'StochasticDepth']
    assert len(sd_before) == 36
    adapter = ClassifierInputDropout(model, p=.2, seed=20261101, require_cuda=True)
    try:
        assert H.state_digest(model) == state_before
        assert sd_before == [(name, float(module.p)) for name, module in model.named_modules()
                             if type(module).__name__ == 'StochasticDepth']
        report = adapter.report()
        report.update(initial_state_sha256=state_before, setup_state_values_unchanged=True,
                      original_Q_control_prepare_passed=True,
                      original_stochastic_depth_count=len(sd_before), original_stochastic_depth=sd_before,
                      q_variant_retained_as_control=True, original_optimizer_and_criterion_factories=True)
        (out / 'q4_setup.json').write_text(json.dumps(report, indent=2))
        return SimpleNamespace(step=original, dropout=adapter)
    except BaseException:
        adapter.close()
        original.handle.remove()
        raise


def finish(audit, attempts, out):
    audit.dropout.close()
    report = audit.dropout.report()
    report.update(attempted_batches=attempts, training_calls_match_attempts=report['training_calls'] == attempts,
                  global_rng_note='Private masks do not advance global CPU/CUDA generators; backbone/drop-path retain their native global draws. Parameters and gradients follow a different trajectory.')
    (out / 'q4_mask_audit.json').write_text(json.dumps(report, indent=2))
    try:
        # Preserve the real optimizer/AMP record even if the final hook-count
        # assertion discovers an execution error.
        Q.finish(audit.step, attempts, out)
        assert report['training_calls'] == attempts == 5777
        assert report['mask_draw_calls'] == attempts
        assert report['first_finite_mask_sha256'] is not None
        assert report['hook_closed'] and report['all_original_parameters_trainable']
        assert report['setup_global_cpu_rng_unchanged'] and report['setup_global_cuda_rng_unchanged']
    finally:
        audit.step.handle.remove()
    print('Q4_MASK_AUDIT', report, flush=True)


def adapted_source():
    # Use the already audited Q control source adaptation verbatim. Only the
    # injected setup/prepare/finish function bindings differ in the namespace.
    return Q.adapted_source()


if __name__ == '__main__':
    torch.set_num_threads(4)
    ns = dict(__name__='__main__', __file__=str(R / 'src/train.py'), h_setup=setup,
              h_guard=H.guard, h_weighted_bce=H.weighted_bce, h_hashlib=hashlib,
              h_state_digest=H.state_digest, q_criterion_factory=Q.criterion_factory,
              q_optimizer_factory=Q.optimizer_factory, q_prepare=prepare, q_finish=finish)
    exec(compile(adapted_source(), str(R / 'src/train.py') + '[Q4_fixed_head_dropout]', 'exec'), ns)
