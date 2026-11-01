"""Prospective full-data budget transfer, without claiming a new OOF gain."""
from math import ceil
from gpt_o_policy import DEADLINE

REFERENCE_STEPS = 633
NATIVE_STEPS = 948
ATTEMPTS = 7*REFERENCE_STEPS
O1_SUMMARY_SHA = '57cf01475493a6270b1a9851eee4de4e7c6f34569b703560e2372aebd71a3e26'


def full_config(original, arm):
    assert arm in ('stop_only','align_lr')
    assert original['model']=='convnext_small' and original['pretrained'] is True
    assert original['valid_official'] is True and original['epochs']==25
    assert original['seed']==42 and original['batch_size']==32
    assert original['loss']=='bce' and original['pos_weight']=='auto'
    assert not original.get('grouped_batch') and original.get('grad_accum',1)==1
    assert not original.get('init_from')
    return dict(original,h_stop_epoch=ceil(ATTEMPTS/NATIVE_STEPS),h_patient_power=0.,save_all_epochs=True,
                o3_attempts=ATTEMPTS,o3_native_steps=NATIVE_STEPS,
                o3_schedule_reference_steps=NATIVE_STEPS if arm=='stop_only' else REFERENCE_STEPS)


def worth_deployment_review(original, matched_full_control):
    return (original['delta']>=.001 and original['bootstrap']['macro_ci95'][0]>0
            and original['equal_patient_delta']>=0 and matched_full_control['delta']>0
            and matched_full_control['equal_patient_delta']>=0)
