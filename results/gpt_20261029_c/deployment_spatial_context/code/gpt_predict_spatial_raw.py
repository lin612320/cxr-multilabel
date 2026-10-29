"""Raw-image inference for the c1-k02 + c8 spatial candidate. No training cache required."""
import sys,argparse,json,csv,hashlib
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'submit/code') if (HERE.parent/'submit/code').exists() else str(HERE))
import predict_base as base_predict
from utils import Inferencer
class SpatialInferencer(Inferencer):
    def load(self,verbose=True):
        self.fp16=False # Keep normalization and layer-scale parameters in FP32.
        super().load(verbose=verbose); assert self.device.type=='cuda','CUDA AMP required for certified numerical path'
        p=dict(np.load(self.model_dir/'spatial_head.npz',allow_pickle=False))
        self.q,self.mu,self.sd,self.w=[torch.from_numpy(p[k]).to(self.device) for k in ['query','mu','sd','weight']]; self.alpha=float(p['alpha']); self.f=[]
        self.spatial_net=self.models['i05_efficientnetv2s_full_e6_grouped_hflip_s7']['net']
        self.spatial_net.features.register_forward_hook(lambda m,i,o:self.f.append(torch.nn.functional.adaptive_avg_pool2d(o.float(),(4,4)).flatten(2).transpose(1,2).half()))
        return self
    def predict_paths(self,paths,batch_size=32,verbose=True):
        assert {m['size'] for m in self.models.values()}=={320}
        cached=torch.empty((len(paths),3,320,320),dtype=torch.float32)
        for i,path in enumerate(paths):
            cached[i]=self.make_chw(path,320)
            if i%500==0: print('PREPROCESS_ONCE',i,len(paths),flush=True)
        out={}
        for rid,m in self.models.items():
            bs=32
            out[rid]=np.concatenate([self._forward_tensor(cached[k:k+bs],m['net']) for k in range(0,len(paths),bs)])
            print('RAW_MEMBER',rid,'batch',bs,flush=True)
        return out
    @torch.no_grad()
    def _forward_tensor(self,xs,net):
        self.f.clear(); xs=xs.to(self.device,non_blocking=True).float()
        with torch.autocast('cuda',dtype=torch.float16): logits=net(xs)
        p=logits.sigmoid().float() # Match original cached member probability path exactly.
        if net is self.spatial_net:
            f=self.f[0].float(); score=f@self.w; a=torch.softmax(((f-self.mu)/self.sd)@self.q/(len(self.q)**.5),dim=-1)
            residual=self.alpha*((a*score).sum(-1)-score.mean(-1)); p[:,7]=torch.sigmoid(torch.logit(p[:,7].clamp(1e-5,1-1e-5))+residual)
        return p.cpu().numpy()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-root',type=Path,required=True); ap.add_argument('--model-dir',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--expected-csv',type=Path); ap.add_argument('--batch-size',type=int,default=32); args=ap.parse_args(); torch.set_num_threads(4)
    base_predict.Inferencer=SpatialInferencer
    original_agg=base_predict.agg_study_mean
    base_predict.agg_study_mean=lambda *a,**kw:original_agg(*a,**kw).astype(np.float32).astype(np.float64)
    original_table=base_predict.build_study_table
    def strict_table(*a,**kw):
        result=original_table(*a,**kw)
        if result[3]: raise RuntimeError('Missing official input images')
        for images in result[2]: images.sort(key=lambda p:p.stem)
        return result
    base_predict.build_study_table=strict_table
    rc=base_predict.run_predict(args.data_root,args.model_dir,args.out,None,args.batch_size,False,0,None,args.model_dir/'per_class_members.json'); assert rc==0
    raw=args.out.read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'); args.out.write_bytes(raw)
    report=dict(precision='Conv/Linear AMP FP16, normalization and layer scale FP32; sigmoid matches cached half logits',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    if args.expected_csv:
        a=list(csv.DictReader(args.out.open(newline=''))); b=list(csv.DictReader(args.expected_csv.open(newline=''))); assert len(a)==len(b)==14140
        assert all((x['Subject_id'],x['Study_id'],x['Predict_class'])==(y['Subject_id'],y['Study_id'],y['Predict_class']) for x,y in zip(a,b))
        diff=np.array([abs(float(x['Probability'])-float(y['Probability'])) for x,y in zip(a,b)])
        report.update(max_abs=float(diff.max()),changed_values=int((diff>0).sum()),expected_sha256=hashlib.sha256(args.expected_csv.read_bytes()).hexdigest()); assert diff.max()<=1.01e-6,report
    args.out.with_suffix('.reproduction.json').write_text(json.dumps(report,indent=2)); print('RAW_REPRODUCTION_DONE',report,flush=True)
if __name__=='__main__': main()
