"""Fail-closed approval for the fixed O4 paired full-data experiment."""
from gpt_o_policy import DEADLINE

RECIPE='k04_c8_vs_rest_pcgrad_epoch7'


def full_config(original,project):
    assert project in (False,True)
    assert original['model']=='convnext_small' and original['pretrained'] and not original.get('init_from')
    assert original['valid_official'] and original['epochs']==25 and original['seed']==42
    assert original['loss']=='bce' and original['pos_weight']=='auto'
    return dict(original,h_stop_epoch=7,h_patient_power=0.,save_all_epochs=True,
                o4_recipe='c8_vs_rest_shared_pcgrad',o4_project=project)


def oof_gate(summary):
    r=summary['reports']['pcgrad_vs_H'];c=summary['reports']['pcgrad_vs_split_bce']
    return bool(summary['full_baseline_exact'] and summary['review_ready'] and r['delta']>=.001
        and min(r['fold_deltas'])>0 and r['bootstrap']['mean_fold_macro_ci95'][0]>0
        and r['equal_patient_delta']>=0 and c['delta']>0 and c['equal_patient_delta']>=0
        and c['bootstrap']['mean_fold_macro_ci95'][0]>0)


def check_review(summary,digest,review):
    assert oof_gate(summary)
    assert review['summary_sha256']==digest
    assert review['recipe']==RECIPE and review['approve_fixed_recipe_full30344'] is True
    assert review['audited_complete_runs']==['split_bce_f0','split_bce_f1','split_bce_f2','pcgrad_f0','pcgrad_f1','pcgrad_f2']
    assert review['source_init_order_patient_hash_audit_passed'] is True


def production_gate(original,control):
    return bool(original['delta']>=.001 and original['equal_patient_delta']>=0
                and original['bootstrap']['macro_ci95'][0]>0
                and control['delta']>0 and control['equal_patient_delta']>=0
                and control['bootstrap']['macro_ci95'][0]>0)
