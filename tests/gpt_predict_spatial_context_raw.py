"""Round B spatial inference plus independently trained OOF c8 context residual."""
import json
import numpy as np
import torch
import gpt_predict_spatial_raw as spatial
from gpt_probability_refiner import combine_c8,RID
class SpatialContextInferencer(spatial.SpatialInferencer):
    def load(self,verbose=True):
        super().load(verbose=verbose); head=json.load(open(self.model_dir/'refiner.json')); original_fuse=spatial.base_predict.fuse_per_class
        def corrected_fuse(d,table):
            d=dict(d); p=d[RID].copy(); p[:,7]=combine_c8(d['__original_i05'],p[:,7],head); d[RID]=p; return original_fuse(d,table)
        spatial.base_predict.fuse_per_class=corrected_fuse; return self
    def predict_paths(self,paths,batch_size=32,verbose=True):
        self.original_blocks=[]; out=super().predict_paths(paths,batch_size,verbose); out['__original_i05']=np.concatenate(self.original_blocks); return out
    @torch.no_grad()
    def _forward_tensor(self,xs,net):
        self.f.clear(); xs=xs.to(self.device,non_blocking=True).float()
        with torch.autocast('cuda',dtype=torch.float16): logits=net(xs)
        p=logits.sigmoid().float()
        if net is self.spatial_net:
            self.original_blocks.append(p.cpu().numpy().copy()); f=self.f[0].float(); score=f@self.w; a=torch.softmax(((f-self.mu)/self.sd)@self.q/(len(self.q)**.5),dim=-1); residual=self.alpha*((a*score).sum(-1)-score.mean(-1)); p[:,7]=torch.sigmoid(torch.logit(p[:,7].clamp(1e-5,1-1e-5))+residual)
        return p.cpu().numpy()
def main():
    spatial.SpatialInferencer=SpatialContextInferencer; spatial.main()
if __name__=='__main__': main()
