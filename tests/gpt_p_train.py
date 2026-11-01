"""Original BCE/AdamW with fixed train-only features.5 interpolation and identity control."""
import hashlib
import json
import torch
import gpt_h_train as H
from gpt_o_train import StepAudit
from gpt_p_mix import FeatureMixer, RECIPE
from gpt_p_policy import DEADLINE

R = H.R
H.DEADLINE = DEADLINE


def setup(tr, va, cfg, out, device):
    assert cfg['p_recipe'] == RECIPE and isinstance(cfg['p_mix'], bool)
    assert cfg['model'] == 'convnext_small' and cfg['seed'] == 42
    assert cfg['epochs'] == 25 and cfg['h_stop_epoch'] == 7
    assert cfg['h_patient_power'] == 0 and cfg['loss'] == 'bce' and cfg['pos_weight'] == 'auto'
    assert cfg['pretrained'] and not cfg.get('init_from')
    for key in ('mixup', 'cutmix', 'mil', 'view_dim', 'supcon_weight', 'view_consistency',
                'grouped_batch', 'n4_lambda', 'o5_recipe'):
        assert not cfg.get(key), key
    return H.setup(tr, va, cfg, out, device)


def prepare(model, opt, cfg, out):
    before = H.state_digest(model)
    cpu = torch.get_rng_state().clone(); cuda = torch.cuda.get_rng_state().clone()
    mixer = FeatureMixer(model, cfg['p_mix'])
    assert H.state_digest(model) == before
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state())
    assert all(p.requires_grad for p in model.parameters())
    (out/'p_setup.json').write_text(json.dumps(dict(recipe=RECIPE, layer='features.5',
        alpha=2.0, probability=.5, enabled=cfg['p_mix'], setup_state_rng_unchanged=True,
        all_original_parameters_trainable=True, setup_initial_sha256=before),indent=2))
    return mixer, StepAudit(opt)


def finish(mixer, audit, attempts, out):
    assert mixer.batches == attempts and 0 < audit.calls <= attempts
    if mixer.enabled: assert 0 < mixer.mixed < attempts
    else: assert mixer.mixed == 0
    report = mixer.report()
    report.update(attempted_batches=attempts, successful_optimizer_calls=audit.calls,
                  amp_skips=attempts-audit.calls, zero_lr_calls=audit.zero_lr,
                  successful_lr_sum=audit.lr_sum, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    (out/'p_training_audit.json').write_text(json.dumps(report,indent=2))
    print('P_TRAINING_AUDIT',report,flush=True)


def adapted_source():
    s = H.adapted_source()
    pairs = [
        ('    gstep = 0','    p_mixer, p_audit = p_prepare(model,opt,cfg,out_dir)\n    gstep = 0'),
        ('                    logits = model(x)',
         '                    p_mixer.begin(y_a)\n                    logits = model(x)\n                    y_a = p_mixer.targets()'),
        ('    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())',
         '    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())\n    p_finish(p_mixer,p_audit,gstep,out_dir)')]
    for old,new in pairs:
        assert s.count(old) == 1, (old,s.count(old))
        s = s.replace(old,new)
    return s


if __name__ == '__main__':
    torch.set_num_threads(4)
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=setup,
            h_guard=H.guard,h_weighted_bce=H.weighted_bce,h_hashlib=hashlib,
            h_state_digest=H.state_digest,p_prepare=prepare,p_finish=finish)
    exec(compile(adapted_source(),str(R/'src/train.py')+'[P1_hidden_mix]','exec'),ns)
