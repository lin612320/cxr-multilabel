"""Fixed BN-buffer restoration ablation; no fitting, no test statistics."""
import os,json,gc
from pathlib import Path
import numpy as np
import torch
from gpt_d_fullnetwork import R,O,RID,guard,predict,score,sha
from src.train import build_model
from src.dataset import CXRCache,CXRDataset,load_label_map
if __name__=='__main__':
    assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available(); torch.set_num_threads(4); cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); data=Path.home()/'projects/cxr-data/extracted/cxr_first'; report=[]
    for stage in ['oof','full']:
        for fold in ([0,1,2] if stage=='oof' else [0]):
            for arm in ['bce','auc']:
                guard(); src=O/'fullnetwork'/stage/('fold'+str(fold))/arm; s=json.load(open(src/'summary.json')); cfg=s['config']; source=R/cfg['source']; old=torch.load(source,map_location='cpu',weights_only=False)['model']; ck=torch.load(src/'final.pth',map_location='cpu',weights_only=False); changed=[]
                for key,value in old.items():
                    if key.endswith(('running_mean','running_var','num_batches_tracked')):
                        changed.append(dict(key=key,delta_norm=float((ck['model'][key].float()-value.float()).norm()))); ck['model'][key]=value.clone()
                assert len(changed)>0; net=build_model('efficientnet_v2_s',10,False,320); net.load_state_dict(ck['model'],strict=True); net.cuda().eval(); split='train' if stage=='oof' else 'valid'; filt=json.load(open(R/'tests/gpt_oof3_20261029.json'))['folds'][fold]['val_studies'] if stage=='oof' else None; ds=CXRDataset(cache,split,load_label_map(data/(split+'.csv')),filt,False,cfg['norm_mean'],cfg['norm_std']); p=predict(net,ds); original=np.load(src/'predictions.npz'); assert np.array_equal(original['study_ids'],np.asarray(ds.study_list)); dest=O/'bn_reset'/stage/('fold'+str(fold))/arm; dest.mkdir(parents=True,exist_ok=True); np.savez_compressed(dest/'predictions.npz',study_ids=original['study_ids'],y=original['y'],probs=p); summary={**s,**score(original['y'],p),'config':{**cfg,'bn_buffers':'restored from pre-finetune train-only checkpoint'},'ablation_job':os.environ['SLURM_JOB_ID'],'before_reset':score(original['y'],original['probs']),'buffers':changed}; ck['config']=summary['config']
                if stage=='full': torch.save(ck,dest/'final.pth'); summary['checkpoint_sha256']=sha(dest/'final.pth')
                (dest/'summary.json').write_text(json.dumps(summary,indent=2)); report.append(dict(stage=stage,fold=fold,arm=arm,before=s['macro'],after=summary['macro'],c1=summary['per_class'][0],c8=summary['per_class'][7])); print('BN_RESET',report[-1],flush=True); del net,ck,old; gc.collect(); torch.cuda.empty_cache()
    (O/'bn_reset_audit.json').write_text(json.dumps(report,indent=2))
