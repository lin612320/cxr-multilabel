"""Raw-image inference with a frozen OOF study-level c8 refiner."""
import sys,argparse,json,csv,hashlib
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'submit/code') if (HERE.parent/'submit/code').exists() else str(HERE))
import predict_base as base_predict
from utils import Inferencer
from gpt_probability_refiner import refine_c8,RID
class RefinedInferencer(Inferencer):
    def load(self,verbose=True):
        self.fp16=False; super().load(verbose=verbose); assert self.device.type=='cuda'; return self
    def predict_paths(self,paths,batch_size=32,verbose=True):
        assert {m['size'] for m in self.models.values()}=={320}; cached=torch.empty((len(paths),3,320,320),dtype=torch.float32)
        for i,path in enumerate(paths):
            cached[i]=self.make_chw(path,320)
            if i%500==0: print('PREPROCESS_ONCE',i,len(paths),flush=True)
        out={}
        for rid,m in self.models.items():
            out[rid]=np.concatenate([self._forward_tensor(cached[k:k+32],m['net']) for k in range(0,len(paths),32)]); print('RAW_MEMBER',rid,flush=True)
        return out
    @torch.no_grad()
    def _forward_tensor(self,xs,net):
        with torch.autocast('cuda',dtype=torch.float16): logits=net(xs.to(self.device).float())
        return logits.sigmoid().float().cpu().numpy()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-root',type=Path,required=True); ap.add_argument('--model-dir',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--expected-csv',type=Path); args=ap.parse_args(); torch.set_num_threads(4)
    head=json.load(open(args.model_dir/'refiner.json')); base_predict.Inferencer=RefinedInferencer; original_agg=base_predict.agg_study_mean; base_predict.agg_study_mean=lambda *a,**kw:original_agg(*a,**kw).astype(np.float32).astype(np.float64)
    original_fuse=base_predict.fuse_per_class
    def corrected_fuse(d,table):
        d=dict(d); p=d[RID].copy(); p[:,7]=refine_c8(p,head); d[RID]=p; return original_fuse(d,table)
    base_predict.fuse_per_class=corrected_fuse; original_table=base_predict.build_study_table
    def strict_table(*a,**kw):
        result=original_table(*a,**kw)
        if result[3]: raise RuntimeError('Missing official input images')
        for paths in result[2]: paths.sort(key=lambda p:p.stem)
        return result
    base_predict.build_study_table=strict_table; rc=base_predict.run_predict(args.data_root,args.model_dir,args.out,None,32,False,0,None,args.model_dir/'per_class_members.json'); assert rc==0
    raw=args.out.read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'); args.out.write_bytes(raw); report=dict(kind=head['kind'],sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),actual_T4_latency='unmeasured')
    if args.expected_csv:
        a=list(csv.DictReader(args.out.open(newline=''))); b=list(csv.DictReader(args.expected_csv.open(newline=''))); assert len(a)==len(b)==14140
        assert all((x['Subject_id'],x['Study_id'],x['Predict_class'])==(y['Subject_id'],y['Study_id'],y['Predict_class']) for x,y in zip(a,b)); diff=np.array([abs(float(x['Probability'])-float(y['Probability'])) for x,y in zip(a,b)]); report.update(max_abs=float(diff.max()),changed_values=int((diff>0).sum()),expected_sha256=hashlib.sha256(args.expected_csv.read_bytes()).hexdigest()); assert diff.max()<=1.01e-6,report
    args.out.with_suffix('.reproduction.json').write_text(json.dumps(report,indent=2)); print('RAW_REPRODUCTION_DONE',report,flush=True)
if __name__=='__main__': main()
