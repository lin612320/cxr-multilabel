"""Generate immutable paired configs from audited production checkpoint configs."""
import json, hashlib
from pathlib import Path
R = Path(__file__).resolve().parents[1]
O = R/'tests/gpt_h_configs'
O.mkdir(exist_ok=True)
audit = json.load(open(R/'results/gpt_20261030_h/preflight.json'))
table = json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
assert sum(r['checks'] for r in audit['regression']) == 57
members = audit['members']
assert {r['member'] for r in members} == {m for v in table.values() for m in v}
manifest = []
for f in range(3):
    foldcfg = json.load(open(R/f'tests/gpt_oof_fold{f}_20261029.json'))
    for m in members:
        cfg = dict(m['config'])
        cfg.update(fold=f, valid_official=False, norm_mean=foldcfg['norm_mean'],
                   norm_std=foldcfg['norm_std'], save_all_epochs=True,
                   h_stop_epoch=m['epoch'], h_patient_power=0.0)
        assert cfg['h_stop_epoch'] <= cfg['epochs'] and cfg['pretrained']
        if m['member'].startswith('m02_'):
            cfg['init_from'] = f'results/gpt_20261030_h/ssl/fold{f}/encoder.pth'
        elif cfg.get('init_from'):
            raise AssertionError('Unexpected initialization')
        short = m['member'].split('_')[0]
        for arm, power in [('baseline', 0.0), ('patient05', .5)]:
            paired = dict(cfg, h_patient_power=power)
            diff = {k for k in paired if paired[k] != cfg.get(k)}
            assert diff == (set() if arm == 'baseline' else {'h_patient_power'})
            path = O/f'{short}_f{f}_{arm}.json'
            payload = json.dumps(paired, indent=2)+'\n'
            if path.exists(): assert path.read_text() == payload
            else: path.write_text(payload)
            manifest.append(dict(member=m['member'], short=short, fold=f, arm=arm,
                                 path=str(path.relative_to(R)), config_sha256=hashlib.sha256(payload.encode()).hexdigest(),
                                 production_epoch=m['epoch'], schedule_epochs=cfg['epochs']))
protocol = dict(members=manifest, table=table, selection='historical production epoch fixed before outer evaluation',
                baseline='all seven members retrained within each patient fold; original schedule denominator retained',
                weighting='patient train-study count^(-0.5), normalized over train images, from first supervised update',
                ssl='100-epoch fold-local SSL for m02, shared initializer between paired supervised arms',
                weighted_priority=['w02','i05','k04','t02','g04','k01','m02'],
                candidate_policy='Complete all seven baseline members on all three folds first. Each completed weighted member replaces only itself in original full fusion. Also evaluate cumulative fixed priority replacements; no class-specific outer tuning.',
                submission='HOLD until full-fusion evidence, official-valid robustness, resource budget and provenance reviewed; OOF is exploratory after repeated reuse',
                compute_deadline='2026-10-30T23:20:00+08:00')
target=O/'protocol.json'
payload=json.dumps(protocol,indent=2)+'\n'
if target.exists(): assert target.read_text()==payload
else: target.write_text(payload)
print('CONFIG_PAIRS_PASS',len(manifest))
