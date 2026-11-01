from datetime import datetime

RECIPE = 'k04_backbone_agc_lambda0.01_eps0.001_epoch7'
DEADLINE = datetime.fromisoformat('2026-11-01T15:35:00+08:00').timestamp()


def fold_config(base):
    return dict(base,p4_recipe=RECIPE)


def gate(r):
    return (r['delta'] >= .001 and len(r['fold_deltas']) == 3
            and min(r['fold_deltas']) > 0 and r['equal_patient_delta'] >= 0
            and r['bootstrap']['mean_fold_macro_ci95'][0] > 0)
