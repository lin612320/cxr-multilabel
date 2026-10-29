"""Post-training global-only ablation of both fixed detail arms; no refitting."""
import os,json,gc
from pathlib import Path
import numpy as np
import torch
from gpt_d_fullnetwork import R,O,guard,predict,score,sha
from src.train import build_model
from src.dataset import CXRCache,CXRDataset,load_label_map
if __name__=='__main__':
    assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available(); torch.set_num_threads(4); cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320'); data=Path.home()/'projects/cxr-data/extracted/cxr_first'; rows=[]
    for stage in ['oof','full']:
        for fold in ([0,1,2] if stage=='oof' else [0]):
            for arm in ['low','raw']:
                guard(); src=O/'detail'/stage/('fold'+str(fold))/arm; s=json.load(open(src/'summary.json')); cfg=s['config']; ck=torch.load(src/'final.pth',map_location='cpu',weights_only=False); sd={k[5:]:v for k,v in ck['model'].items() if k.startswith('base.')}; assert len(sd)>0 and 'local.weight' in ck['model']; net=build_model('efficientnet_v2_s',10,False,320); net.load_state_dict(sd,strict=True); net.cuda().eval(); split='train' if stage=='oof' else 'valid'; filt=json.load(open(R/'tests/gpt_oof3_20261029.json'))['folds'][fold]['val_studies'] if stage=='oof' else None; ds=CXRDataset(cache,split,load_label_map(data/(split+'.csv')),filt,False,cfg['norm_mean'],cfg['norm_std']); p=predict(net,ds); ref=np.load(src/'predictions.npz'); assert np.array_equal(ref['study_ids'],np.asarray(ds.study_list)); dest=O/'detail_global_only'/stage/('fold'+str(fold))/arm; dest.mkdir(parents=True,exist_ok=True); np.savez_compressed(dest/'predictions.npz',study_ids=ref['study_ids'],y=ref['y'],probs=p); report={**s,**score(ref['y'],p),'config':{**cfg,'inference_ablation':'global branch only, local head and both local views removed'},'ablation_job':os.environ['SLURM_JOB_ID'],'with_local_head':score(ref['y'],ref['probs']),'local_weight_norm':float(ck['model']['local.weight'].norm()),'ablation_source':str((src/'final.pth').relative_to(R)),'ablation_source_sha256':sha(src/'final.pth')}; report.pop('checkpoint_sha256',None)
                if stage=='full': torch.save(dict(model=sd,model_name='efficientnet_v2_s',size=320,train_images=30344,config=report['config'],source_sha256=sha(src/'final.pth')),dest/'final.pth'); report['checkpoint_sha256']=sha(dest/'final.pth')
                (dest/'summary.json').write_text(json.dumps(report,indent=2)); rows.append(dict(stage=stage,fold=fold,arm=arm,with_local_head=s['macro'],global_only=report['macro'],c1=report['per_class'][0],c8=report['per_class'][7])); print('GLOBAL_ONLY_ABLATION',rows[-1],flush=True); del net,ck,sd; gc.collect(); torch.cuda.empty_cache()
    (O/'detail_global_only_audit.json').write_text(json.dumps(rows,indent=2))
