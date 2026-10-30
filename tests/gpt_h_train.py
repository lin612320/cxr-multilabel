"""Audited adapter: original trainer, fixed historical epoch, train-only patient weights.

No validation-based checkpoint selection is consumed by the Round H evaluator.
Original schedule length is preserved even when the historical chosen epoch is earlier.
"""
import os, sys, json, hashlib, time
from pathlib import Path
from collections import Counter
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
SOURCE_SHA = '62df035432d29ceaf32088f69525eb66abfe382d9c4651f15c105469f41aca29'
DEADLINE = datetime.fromisoformat('2026-10-30T23:40:00+08:00').timestamp()

def guard():
    if time.time() >= DEADLINE:
        raise RuntimeError('ROUND_H_COMPUTE_DEADLINE')

def patient_weights(study_ids, image_study_indices, group_map, power):
    assert power in (0.0, 0.5, 1.0)
    counts = Counter(group_map[s] for s in study_ids)
    raw = np.array([counts[group_map[s]] ** -power for s in study_ids], np.float64)
    raw /= raw[np.asarray(image_study_indices)].mean()
    assert np.isfinite(raw).all() and (raw > 0).all()
    return raw.astype(np.float32)

def weighted_bce(logits, labels, pos_weight, batch_weights):
    per = F.binary_cross_entropy_with_logits(logits.float(), labels.float(),
                                             pos_weight=pos_weight, reduction='none')
    return (per * batch_weights[:, None]).mean()

def setup(tr, va, cfg, out_dir, device):
    guard()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    assert cfg['loss'] == 'bce' and not cfg['valid_official']
    for key in ('mixup_alpha', 'cutmix_alpha', 'study_equal', 'mil', 'supcon_weight',
                'view_consistency', 'ema_decay', 'swa_epochs', 'distill_alpha'):
        assert not cfg.get(key), (key, cfg.get(key))
    f = int(cfg['fold'])
    meta = np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz')
    gm = dict(zip(meta['study_ids'], meta['groups']))
    fold = json.load(open(R/'tests/gpt_oof3_20261029.json'))['folds'][f]
    assert set(tr.study_list) == set(fold['train_studies'])
    assert set(va.study_list) == set(fold['val_studies'])
    assert not {gm[s] for s in tr.study_list} & {gm[s] for s in va.study_list}
    assert len(tr) == [20022, 20392, 20274][f]
    power = float(cfg['h_patient_power'])
    w = patient_weights(tr.study_list, tr.study_idx, gm, power)
    report = dict(fold=f, patient_overlap=0, train_images=len(tr),
                  train_studies=len(tr.study_list), train_patients=len({gm[s] for s in tr.study_list}),
                  schedule_epochs=cfg['epochs'], fixed_stop_epoch=cfg['h_stop_epoch'],
                  patient_power=power, weight_min=float(w.min()), weight_max=float(w.max()),
                  image_weight_mean=float(w[np.asarray(tr.study_idx)].mean()),
                  weight_sha256=hashlib.sha256(w.tobytes()).hexdigest(),
                  train_source_sha256=SOURCE_SHA, job=os.environ['SLURM_JOB_ID'],
                  policy='n_train_studies(patient)^(-power), normalized over training images; fixed endpoint; no outer selection')
    (out_dir/'h_protocol.json').write_text(json.dumps(report, indent=2))
    print('H_DATA_PROTOCOL', report, flush=True)
    return torch.tensor(w, device=device)

def state_digest(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def adapted_source():
    path = R/'src/train.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_SHA, 'Trainer changed; re-audit required'
    s = path.read_text()
    replacements = [
        ('    tr, va = ds["train"], ds["valid"]',
         '    tr, va = ds["train"], ds["valid"]\n    h_weights = h_setup(tr, va, cfg, out_dir, device)'),
        ('    gstep = 0', '    gstep = 0\n    h_order = h_hashlib.sha256()\n    (out_dir / "h_initial_sha.txt").write_text(h_state_digest(model))'),
        ('    for epoch in range(1, epochs + 1):',
         '    for epoch in range(1, int(cfg["h_stop_epoch"]) + 1):'),
        ('        for batch in tr_loader:',
         '        for batch in tr_loader:\n            h_guard()\n            h_order.update(batch["idx"].numpy().tobytes())'),
        ('                    loss_gt = criterion(logits, y_a)',
         '                    loss_gt = (h_weighted_bce(logits, y_a, pos_weight, h_weights[sidx_b])\n                               if cfg["h_patient_power"] else criterion(logits, y_a))'),
        ('    ckpt = out_dir / "best.pth"',
         '    (out_dir / "h_order_sha.txt").write_text(h_order.hexdigest())\n    ckpt = out_dir / ("epoch_%02d.pth" % int(cfg["h_stop_epoch"]))'),
    ]
    for old, new in replacements:
        assert s.count(old) == 1, (old, s.count(old))
        s = s.replace(old, new)
    return s

if __name__ == '__main__':
    torch.set_num_threads(4)
    code = adapted_source()
    ns = dict(__name__='__main__', __file__=str(R/'src/train.py'),
              h_setup=setup, h_guard=guard, h_weighted_bce=weighted_bce,
              h_hashlib=hashlib, h_state_digest=state_digest)
    exec(compile(code, str(R/'src/train.py')+'[round_H_adapter]', 'exec'), ns)
