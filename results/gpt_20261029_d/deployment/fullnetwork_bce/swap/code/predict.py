"""Portable Round D raw JPEG inference. Fixed fusion, no cache or fitting."""
import argparse,json,csv,hashlib,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from model import build_model
from utils import crop_black,load_gray,index_images,locate_layouts,read_meta_csv,agg_study_mean,fuse_per_class,load_norm_stats
class DetailModel(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.base=build_model('efficientnet_v2_s',10,False,320); dim=self.base.classifier[-1].in_features; self.local=torch.nn.Linear(dim*2,10,bias=False); torch.nn.init.zeros_(self.local.weight); self.drop=torch.nn.Dropout(.2)
    def fuse(self,f):
        local=torch.cat([(f[:,1]+f[:,2])*.5,(f[:,1]-f[:,2]).abs()],1); return self.base.classifier(f[:,0])+self.local(self.drop(local))
    def forward(self,x):
        b,v,c,h,w=x.shape; f=self.base.avgpool(self.base.features(x.reshape(b*v,c,h,w).repeat(1,3,1,1))).flatten(1).reshape(b,v,-1); return self.fuse(f)

def crops(a):
    h,w=a.shape
    return np.stack([np.asarray(Image.fromarray(a[int(h*y0):int(h*y1),int(w*x0):int(w*x1)]).resize((320,320),Image.Resampling.LANCZOS,reducing_gap=2.0)) for x0,y0,x1,y1 in [(0.,.1,.6,.9),(.4,.1,1.,.9)]])
def load_net(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=False); kind=ck.get('kind','standard'); net=DetailModel() if kind=='detail' else build_model(ck['model_name'],10,pretrained=False,size=320); net.load_state_dict(ck['model'],strict=True); return net.to(device).eval(),kind
@torch.no_grad()
def predict_members(paths,model_dir,tab):
    mean,std=load_norm_stats(model_dir); cfg=json.load(open(model_dir/'candidate.json')); device=torch.device('cuda'); assert torch.cuda.is_available(); gray=np.empty((len(paths),320,320),np.uint8); local=np.empty((len(paths),2,320,320),np.uint8) if cfg['family']=='detail' else None
    for i,p in enumerate(paths):
        a,_=crop_black(load_gray(p)); gray[i]=np.asarray(Image.fromarray(a).resize((320,320),Image.Resampling.LANCZOS,reducing_gap=2.0))
        if local is not None: local[i]=crops(a if cfg['arm']=='raw' else gray[i])
    out={}
    for rid in sorted(set(sum(tab.values(),[]))):
        net,kind=load_net(model_dir/(rid+'.pth'),device); bs=16 if kind=='detail' else 32; parts=[]
        for k in range(0,len(paths),bs):
            a=np.concatenate([gray[k:k+bs,None],local[k:k+bs]],axis=1) if kind=='detail' else gray[k:k+bs,None]; x=torch.from_numpy(a.copy()).float()/255; x=(x-mean)/std; x=x.unsqueeze(2) if kind=='detail' else x.repeat(1,3,1,1)
            with torch.autocast('cuda',dtype=torch.float16): p=net(x.to(device)).sigmoid().float().cpu().numpy()
            parts.append(p)
        out[rid]=np.concatenate(parts); del net; torch.cuda.empty_cache(); print('RAW_MEMBER',rid,len(paths),flush=True)
    return out
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-root',type=Path,required=True); ap.add_argument('--model-dir',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--expected-csv',type=Path); args=ap.parse_args(); torch.set_num_threads(4); start=time.time(); meta,imgdir=locate_layouts(args.data_root); index=index_images(imgdir); rows=read_meta_csv(meta); groups={}; subjects={}
    for r in rows:
        s=r['Study_id']; d=r['Dicom_id']; assert d in index; groups.setdefault(s,[]).append(d); subjects[s]=r['Subject_id']
    ids=sorted(groups); paths=[]; si=[]
    for i,s in enumerate(ids):
        assert len(set(groups[s]))==len(groups[s]); paths.extend(index[d] for d in sorted(groups[s])); si.extend([i]*len(groups[s]))
    tab=json.load(open(args.model_dir/'per_class_members.json')); cfg=json.load(open(args.model_dir/'candidate.json')); probs=predict_members(paths,args.model_dir,tab); study={m:agg_study_mean(p,np.asarray(si),len(ids)).astype(np.float32).astype(float) for m,p in probs.items()}; p=fuse_per_class(study,tab); p=(1-cfg['blend'])*p+cfg['blend']*study[cfg['new_member']]; assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all(); args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\r\n'); w.writerow(['Subject_id','Study_id','Predict_class','Probability'])
        for i,s in enumerate(ids):
            for j in range(10): w.writerow([subjects[s],s,j+1,format(p[i,j],'.6f')])
    raw=args.out.read_bytes(); report=dict(studies=len(ids),images=len(paths),rows=len(ids)*10,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),seconds=time.time()-start,actual_T4_latency='unmeasured')
    if args.expected_csv:
        ref=args.expected_csv.read_bytes(); a=list(csv.DictReader(raw.decode().splitlines())); b=list(csv.DictReader(ref.decode().splitlines())); assert len(a)==len(b)==14140; assert all((x['Subject_id'],x['Study_id'],x['Predict_class'])==(y['Subject_id'],y['Study_id'],y['Predict_class']) for x,y in zip(a,b)); diff=np.array([abs(float(x['Probability'])-float(y['Probability'])) for x,y in zip(a,b)]); report.update(byte_identical=raw==ref,max_abs=float(diff.max()),changed_values=int((diff>0).sum())); assert diff.max()<=1.01e-6,report
    args.out.with_suffix('.reproduction.json').write_text(json.dumps(report,indent=2)); print('RAW_REPRODUCTION_DONE',report,flush=True)
if __name__=='__main__': main()
