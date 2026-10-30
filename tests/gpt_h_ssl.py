"""Fold-local replay of the historical 100-epoch SimCLR recipe."""
import argparse,sys,os,random,json,hashlib,time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src import ssl_pretrain as ssl
P=argparse.ArgumentParser();P.add_argument('--fold',type=int,required=True);a=P.parse_args()
assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
torch.set_num_threads(4);torch.manual_seed(42);torch.cuda.manual_seed_all(42);np.random.seed(42);random.seed(42)
O=R/'results/gpt_20261030_h/ssl'/f'fold{a.fold}';O.mkdir(parents=True,exist_ok=True)
splitfile=R/'tests/gpt_oof3_20261029.json';fold=json.load(open(splitfile))['folds'][a.fold];cfg=json.load(open(R/f'tests/gpt_oof_fold{a.fold}_20261029.json'))
meta=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz');gm=dict(zip(meta['study_ids'],meta['groups']));train=set(fold['train_studies']);valid=set(fold['val_studies']);assert not {gm[s] for s in train}&{gm[s] for s in valid}
deadline=datetime.fromisoformat('2026-10-30T23:20:00+08:00').timestamp()
def guard():
    if time.time()>=deadline:raise RuntimeError('ROUND_H_COMPUTE_DEADLINE')
Original=ssl.TwoViewCXR
class FoldTwoView(Original):
    def __init__(self,cache,crop,mean,std,flip=False):
        super().__init__(cache,crop,cfg['norm_mean'],cfg['norm_std'],flip)
        self.idxs=[i for i in self.idxs if cache.study_of[i] in train]
        assert len(self.idxs)==[20022,20392,20274][a.fold]
        assert {cache.study_of[i] for i in self.idxs}==train
        prov=dict(fold=a.fold,train_images=len(self.idxs),train_studies=len(train),heldout_studies=len(valid),train_patients=len({gm[s] for s in train}),patient_overlap=0,split_sha256=hashlib.sha256(splitfile.read_bytes()).hexdigest(),normalization=[self.mean,self.std],seed=42,epochs=100,source='src/ssl_pretrain.py',source_sha256=hashlib.sha256((R/'src/ssl_pretrain.py').read_bytes()).hexdigest(),note='SSL baseline and weighted supervised arms share this fold-local initializer; no heldout images used')
        (O/'provenance.json').write_text(json.dumps(prov,indent=2));print('SSL_PATIENT_ISOLATION_PASS',prov,flush=True)
    def __getitem__(self,k):guard();return super().__getitem__(k)
ssl.TwoViewCXR=FoldTwoView
target=O/'encoder.pth'
assert not target.exists() and not target.with_suffix('.resume.pth').exists(),'Do not silently resume a partially reproduced initializer'
guard();sys.argv=['ssl_pretrain.py','--cache-dir',str(Path.home()/'projects/cxr-cache/v1_320'),'--model','convnext_tiny','--crop','224','--epochs','100','--batch-size','96','--workers','3','--max-hours','3.5','--out',str(target)]
ssl.main();ck=torch.load(target,map_location='cpu',weights_only=False);assert ck['epochs']==100 and not ck.get('partial',False)
with target.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
(O/'complete.json').write_text(json.dumps(dict(epochs=100,sha256=h,fold=a.fold,job=os.environ['SLURM_JOB_ID']),indent=2));print('SSL_COMPLETE',a.fold,h,flush=True)
