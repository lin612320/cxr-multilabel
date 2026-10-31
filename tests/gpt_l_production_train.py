"""Full30344 training adapter, invoked only after complete OOF evidence review."""
import hashlib,json,os,sys
import torch
import gpt_h_train as H
import gpt_l_train as L
import gpt_l2_train as L2

R=H.R

def full_setup(tr,va,cfg,out,device):
    H.guard()
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    assert cfg['valid_official'] and cfg['h_patient_power']==0
    assert len(tr)==30344 and len(tr.study_list)==18513
    assert len(va.study_list)==859 and not set(tr.study_list)&set(va.study_list)
    assert cfg['pretrained'] is True and not cfg.get('init_from')
    for key in ('mil','study_equal','supcon_weight','view_consistency','ema_decay','swa_epochs','distill_alpha','merge_official_valid','resample','mixup','cutmix'):
        assert not cfg.get(key),key
    report=dict(train_images=len(tr),train_studies=len(tr.study_list),val_studies=len(va.study_list),
        schedule_epochs=cfg['epochs'],fixed_stop_epoch=cfg['h_stop_epoch'],source_sha256=H.SOURCE_SHA,
        initialization='original ImageNet weights and original seed; no OOF checkpoint reuse',job=os.environ['SLURM_JOB_ID'])
    (out/'h_protocol.json').write_text(json.dumps(report,indent=2))
    print('L_FULL_DATA_PROTOCOL',report,flush=True)
    return torch.ones(len(tr.study_list),device=device)

if __name__=='__main__':
    recipe=sys.argv.pop(1);assert recipe in ('mixstyle','paired_bce','rdrop')
    torch.set_num_threads(4)
    ns=dict(__name__='__main__',__file__=str(R/'src/train.py'),h_setup=full_setup,h_guard=H.guard,
        h_weighted_bce=H.weighted_bce,h_hashlib=hashlib,h_state_digest=H.state_digest)
    if recipe=='mixstyle':
        code=L.adapted_source();ns.update(l_attach=L.attach,l_finish=L.finish)
    else:
        code=L2.adapted_source();ns.update(l2_prepare=L2.prepare,l2_forward=L2.paired_forward,
            l2_loss=L2.paired_loss,l2_finish=L2.finish)
    exec(compile(code,str(R/'src/train.py')+'[round_L_full30344]','exec'),ns)
