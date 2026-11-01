"""Original BCE/AdamW trajectory with only training stochastic-depth probabilities zeroed."""
import hashlib
import json
import torch
import gpt_h_train as H
from gpt_o_policy import DEADLINE
from gpt_o_train import StepAudit
from gpt_o5_depth import RECIPE, disable_depth, assert_depth_off

R = H.R
H.DEADLINE = DEADLINE


def setup(tr, va, cfg, out, device):
    assert cfg['o5_recipe'] == RECIPE and cfg['model'] == 'convnext_small'
    assert cfg['epochs'] == 25 and cfg['h_stop_epoch'] == 7 and cfg['seed'] == 42
    assert cfg['h_patient_power'] == 0 and cfg['loss'] == 'bce' and cfg['pos_weight'] == 'auto'
    assert cfg['pretrained'] and not cfg.get('init_from')
    assert cfg.get('grad_accum', 1) == 1 and not cfg.get('grouped_batch')
    return H.setup(tr, va, cfg, out, device)


def prepare(model, opt, cfg, out):
    assert cfg['o5_recipe'] == RECIPE
    before = H.state_digest(model)
    cpu = torch.get_rng_state().clone(); cuda = torch.cuda.get_rng_state().clone()
    modes = {n: m.training for n, m in model.named_modules()}
    protocol = disable_depth(model)
    assert H.state_digest(model) == before
    assert torch.equal(cpu, torch.get_rng_state()) and torch.equal(cuda, torch.cuda.get_rng_state())
    assert modes == {n: m.training for n, m in model.named_modules()}
    assert_depth_off(model)
    protocol.update(recipe=RECIPE, parameter_state_unchanged=True, configuration_rng_unchanged=True,
                    module_modes_unchanged=True, all_parameters_trainable=True,
                    training_rng_caveat='Disabled stochastic-depth draws are absent during training; input order must still match H.',
                    interpretation='Removes residual-drop regularization and its stochastic gradient rescaling; not variance-only intervention.')
    (out/'o5_depth_protocol.json').write_text(json.dumps(protocol, indent=2))
    return StepAudit(opt)


def finish(model, audit, attempts, out):
    assert_depth_off(model)
    assert 0 < audit.calls <= attempts
    assert H.state_digest(model) != (out/'h_initial_sha.txt').read_text()
    report = dict(attempted_batches=attempts, successful_optimizer_calls=audit.calls,
                  amp_skips=attempts-audit.calls, zero_lr_calls=audit.zero_lr,
                  successful_lr_sum=audit.lr_sum, all_depth_probabilities_zero=True,
                  all_parameters_trainable=True, model_updated=True,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    (out/'o5_optimizer_audit.json').write_text(json.dumps(report, indent=2))
    print('O5_TRAINING_AUDIT', report, flush=True)


def adapted_source():
    s = H.adapted_source()
    pairs = [('    gstep = 0', '    o5_audit = o5_prepare(model,opt,cfg,out_dir)\n    gstep = 0'),
             ('    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())',
              '    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())\n    o5_finish(model,o5_audit,gstep,out_dir)')]
    for old, new in pairs:
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    return s


if __name__ == '__main__':
    torch.set_num_threads(4)
    ns = dict(__name__='__main__', __file__=str(R/'src/train.py'), h_setup=setup,
              h_guard=H.guard, h_weighted_bce=H.weighted_bce, h_hashlib=hashlib,
              h_state_digest=H.state_digest, o5_prepare=prepare, o5_finish=finish)
    exec(compile(adapted_source(), str(R/'src/train.py')+'[O5_depth_off]', 'exec'), ns)

