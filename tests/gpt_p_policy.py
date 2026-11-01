"""Round P1 fixed paired recipe, prospectively specified gates."""
from datetime import datetime
from gpt_p_mix import RECIPE

DEADLINE = datetime.fromisoformat('2026-11-01T15:35:00+08:00').timestamp()


def fold_config(original, enabled):
    assert isinstance(enabled, bool)
    assert original['model'] == 'convnext_small' and original['pretrained']
    assert original['epochs'] == 25 and original['h_stop_epoch'] == 7
    assert original['seed'] == 42 and original['h_patient_power'] == 0
    assert original['loss'] == 'bce' and original['pos_weight'] == 'auto'
    assert original['valid_official'] is False and not original.get('init_from')
    return dict(original, p_recipe=RECIPE, p_mix=enabled)


def oof_gate(main, control):
    return bool(main['delta'] >= .001 and len(main['fold_deltas']) == 3
                and min(main['fold_deltas']) > 0 and main['equal_patient_delta'] >= 0
                and main['bootstrap']['mean_fold_macro_ci95'][0] > 0
                and control['delta'] > 0 and control['equal_patient_delta'] >= 0
                and control['bootstrap']['mean_fold_macro_ci95'][0] > 0)
