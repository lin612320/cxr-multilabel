"""Original-initialization full30344 adapter for the unchanged N6 optimizer."""
import hashlib
import json
import os
import numpy as np
import torch
import gpt_n6_train as N

R = N.R
H = N.H


def full_setup(tr, va, cfg, out, device):
    H.guard()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    assert cfg['valid_official'] is True and cfg['h_patient_power'] == 0
    assert cfg['epochs'] == 25 and cfg['h_stop_epoch'] == 7
    assert cfg['pretrained'] is True and not cfg.get('init_from')
    assert len(tr) == 30344 and len(tr.study_list) == 18513
    assert len(va) == 1422 and len(va.study_list) == 859
    assert not set(tr.study_list) & set(va.study_list)
    for k in ('mixup_alpha', 'cutmix_alpha', 'study_equal', 'mil', 'supcon_weight',
              'view_consistency', 'ema_decay', 'swa_epochs', 'distill_alpha',
              'merge_official_valid', 'resample'):
        assert not cfg.get(k), k
    meta = np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz')
    gm = dict(zip(meta['study_ids'], meta['groups']))
    vmeta = np.load(R/'results/gpt_20261031_m/deploy/raw_valid_resume_predictions.npz')
    vg = dict(zip(vmeta['study_ids'], vmeta['groups']))
    train_groups = {gm[s] for s in tr.study_list}
    valid_groups = {vg[s] for s in va.study_list}
    report = dict(train_images=len(tr), train_studies=len(tr.study_list),
                  valid_images=len(va), val_studies=len(va.study_list),
                  official_valid_patient_overlap=len(train_groups & valid_groups),
                  schedule_epochs=25, fixed_stop_epoch=7, source_sha256=H.SOURCE_SHA,
                  initialization='original ImageNet, original seed; no OOF checkpoint',
                  job=os.environ['SLURM_JOB_ID'])
    (out/'h_protocol.json').write_text(json.dumps(report, indent=2))
    print('N6_FULL_DATA_PROTOCOL', report, flush=True)
    return torch.ones(len(tr.study_list), device=device)


if __name__ == '__main__':
    torch.set_num_threads(4)
    ns = dict(__name__='__main__', __file__=str(R/'src/train.py'),
              h_setup=full_setup, h_guard=H.guard, h_weighted_bce=H.weighted_bce,
              h_hashlib=hashlib, h_state_digest=H.state_digest,
              n6_prepare=N.prepare, n6_finalize=N.finalize)
    exec(compile(N.adapted_source(), str(R/'src/train.py')+'[N6_full30344]', 'exec'), ns)
