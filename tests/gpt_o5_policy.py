"""Prospective O5 gate: no parameter search, no automatic submission."""
from gpt_o_policy import DEADLINE
from gpt_o5_depth import RECIPE


def fold_config(original):
    assert original['model'] == 'convnext_small' and original['pretrained']
    assert original['epochs'] == 25 and original['h_stop_epoch'] == 7
    assert original['seed'] == 42 and original['h_patient_power'] == 0
    assert original['loss'] == 'bce' and original['pos_weight'] == 'auto'
    assert original['valid_official'] is False and not original.get('init_from')
    return dict(original, o5_recipe=RECIPE)


def oof_gate(report):
    return bool(report['delta'] >= .001 and len(report['fold_deltas']) == 3
                and min(report['fold_deltas']) > 0
                and report['equal_patient_delta'] >= 0
                and report['bootstrap']['mean_fold_macro_ci95'][0] > 0)

