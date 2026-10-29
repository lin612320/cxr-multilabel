"""Round B: predeclared 18 retained checkpoints, full train only; no test reads.
Official valid is reused; these are exploratory diagnostics, not independent OOF.
"""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.collect_member_probs import predict_study
from src.dataset import load_label_map
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_b/epochs'; O.mkdir(parents=True,exist_ok=True)
D=Path.home()/'projects/cxr-data/extracted'; C=Path.home()/'projects/cxr-cache'
assert torch.cuda.is_available() and os.getenv('SLURM_JOB_ID'); torch.set_num_threads(4)
z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); ids=z['study_ids'].astype(str)
y=np.stack([load_label_map(D/'cxr_first/valid.csv')[s] for s in ids])
tab=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']
base=np.column_stack([np.mean([z[m+'__probs'][:,j].astype(float) for m in tab['c'+str(j+1)]],axis=0) for j in range(10)])
assert abs(roc_auc_score(y,base)-.821252588854024)<1e-9
runs=['i04_efficientnetv2s_full_e6_grouped_hflip_s42','i05_efficientnetv2s_full_e6_grouped_hflip_s7','i08_resnet50_full_e6_grouped_hflip_s7']
rows=[]
for run in runs:
    p=R/'results/batch_20261105_a'/run
    met=json.load(open(p/'metrics.json')); prov=json.load(open(p/'provenance.json'))
    assert met['train_images']==30344 and met['val_studies']==859
    assert not prov.get('medical_pretrained_used') and not prov.get('test_peek_used')
    epochs=sorted(p.glob('epoch_*.pth')); assert len(epochs)==6
    for ck in epochs:
        state=torch.load(ck,map_location='cpu',weights_only=False); cfg=state['config']
        assert cfg['valid_official'] and not cfg.get('init_from') and not cfg.get('distill_from')
        assert cfg.get('resample')!='test_matched'; del state
        pv,_,sid,cnt,_=predict_study(ck,D,C,'valid',32,3,torch.device('cuda'))
        assert np.array_equal(sid,ids) and cnt.sum()==1422
        auc=roc_auc_score(y,pv,average=None); repl=base.copy()
        if run.startswith('i05_'):
            for j in (1,7):
                assert run in tab['c'+str(j+1)]
                repl[:,j]+=(pv[:,j].astype(float)-z[run+'__probs'][:,j].astype(float))/len(tab['c'+str(j+1)])
        row=dict(member=run,epoch=ck.name,per_class_auc=auc.tolist(),macro=float(auc.mean()),i05_global_replacement_macro=float(roc_auc_score(y,repl)),c8_single=float(auc[7]),c1_single=float(auc[0]),sha256=hashlib.sha256(ck.read_bytes()).hexdigest())
        np.savez_compressed(O/(run+'_'+ck.stem+'.npz'),valid=pv,study_ids=ids)
        rows.append(row); (O/'summary.json').write_text(json.dumps(dict(status='exploratory reused official valid; no independent OOF',job=os.getenv('SLURM_JOB_ID'),baseline_macro=float(roc_auc_score(y,base)),rows=rows),indent=2))
        print('EPOCH',row,flush=True)
print('EPOCH_SCAN_DONE',len(rows),flush=True)
