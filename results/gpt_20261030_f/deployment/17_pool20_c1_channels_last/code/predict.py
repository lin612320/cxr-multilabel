"""Portable fixed-fusion inference; raw JPEGs only, no fitting or network access."""
import argparse,csv,json,hashlib,time,gc
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from model import build_model
from utils import crop_black,load_gray,index_images,locate_layouts,read_meta_csv,agg_study_mean

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def preprocess(path):
    raw,_=crop_black(load_gray(path)); return np.asarray(Image.fromarray(raw).resize((320,320),Image.Resampling.LANCZOS,reducing_gap=2.0))

@torch.no_grad()
def infer_member(net,gray,item,cfg):
    x=torch.from_numpy(gray[:,None].copy()).float()/255
    if item['kind']=='standard': x=((x-cfg['norm']['mean'])/cfg['norm']['std']).repeat(1,3,1,1)
    with torch.autocast('cuda',dtype=torch.float16):
        logits=net(x.cuda()); p=logits.sigmoid().float() if item['kind']=='standard' else logits.float().sigmoid()
    return p.cpu().numpy()
def load_member(root,item):
    path=root/item['file']; assert sha(path)==item['sha256']; ck=torch.load(path,map_location='cpu',weights_only=False)
    if item['kind']=='dino':
        from gpt_e_dino_portable import DinoClassifier
        net=DinoClassifier()
    elif item['kind']=='siglip':
        from gpt_e_siglip_portable import SiglipClassifier
        net=SiglipClassifier()
    else: net=build_model(ck['model_name'],10,pretrained=False,size=320)
    if 'quant_scales' in ck:
        for key,scale in ck['quant_scales'].items():
            q=ck['model'][key]; assert q.dtype==torch.int8 and q.ndim>=2 and len(scale)==q.shape[0]
            ck['model'][key]=q.float()*scale.reshape([len(scale)]+[1]*(q.ndim-1))
    net.load_state_dict(ck['model'],strict=True)
    if item['kind']!='standard': assert ck['train_images']==30344
    for module in net.modules():
        if isinstance(module,(torch.nn.Linear,torch.nn.Conv2d)): module.half()
    return net.to(memory_format=torch.channels_last).cuda().eval()

def fuse(predictions,cfg):
    p=np.stack(predictions,axis=2).astype(float); w=np.asarray(cfg['weights'],dtype=float)
    assert w.shape==(10,len(predictions)) and np.all(w>=0) and np.allclose(w.sum(1),1,rtol=0,atol=1e-12)
    if cfg['fusion']=='logit':
        p=np.clip(p,1e-6,1-1e-6); p=np.log(p/(1-p)); out=(p*w[None]).sum(2); out=1/(1+np.exp(-out))
    else:
        assert cfg['fusion']=='probability'; out=(p*w[None]).sum(2)
    assert np.isfinite(out).all() and ((out>=0)&(out<=1)).all(); return out

@torch.no_grad()
def infer_shared(nets,gray,cfg):
    assert all(item['kind']=='standard' for item in cfg['members'])
    x=torch.from_numpy(gray[:,None].copy()).float()/255
    x=((x-cfg['norm']['mean'])/cfg['norm']['std']).repeat(1,3,1,1).cuda().contiguous(memory_format=torch.channels_last)
    with torch.autocast('cuda',dtype=torch.float16):
        return [net(x).sigmoid().float().cpu().numpy() for net in nets]

@torch.no_grad()
def predict(gray,model_dir,cfg):
    nets=[load_member(model_dir,item) for item in cfg['members']]
    parts=[[] for _ in nets];batch=cfg.get('batch_size',1)
    assert batch==1
    for start in range(0,len(gray),batch):
        for bucket,p in zip(parts,infer_shared(nets,gray[start:start+batch],cfg)):bucket.append(p)
        if (start+1)%500==0:print('RAW_SHARED_IMAGES',start+1,flush=True)
    return [np.concatenate(bucket) for bucket in parts]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-root',type=Path,required=True); ap.add_argument('--model-dir',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--expected-csv',type=Path); a=ap.parse_args(); torch.set_num_threads(1); assert torch.cuda.is_available(); started=time.time()
    cfg=json.load(open(a.model_dir/'candidate.json')); meta,imgdir=locate_layouts(a.data_root); index=index_images(imgdir); rows=read_meta_csv(meta); groups={}; subjects={}
    for r in rows:
        s=r['Study_id']; d=r['Dicom_id']; assert d in index
        if s in subjects: assert subjects[s]==r['Subject_id']
        subjects[s]=r['Subject_id']; groups.setdefault(s,[]).append(d)
    ids=sorted(groups); paths=[]; study_index=[]
    for i,s in enumerate(ids):
        assert len(set(groups[s]))==len(groups[s]); paths.extend(index[d] for d in sorted(groups[s])); study_index.extend([i]*len(groups[s]))
    gray=np.empty((len(paths),320,320),dtype=np.uint8)
    for i,path in enumerate(paths):
        gray[i]=preprocess(path)
    raw=predict(gray,a.model_dir,cfg); study=[agg_study_mean(p,np.asarray(study_index),len(ids)).astype(np.float32).astype(float) for p in raw]; p=fuse(study,cfg); a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\r\n'); w.writerow(['Subject_id','Study_id','Predict_class','Probability'])
        for i,s in enumerate(ids):
            for j in range(10): w.writerow([subjects[s],s,j+1,format(p[i,j],'.6f')])
    content=a.out.read_bytes(); report=dict(images=len(paths),studies=len(ids),rows=len(ids)*10,sha256=sha(a.out),bytes=len(content),seconds=time.time()-started,config_sha256=sha(a.model_dir/'candidate.json'),T4_measured=False)
    if a.expected_csv:
        expected=a.expected_csv.read_bytes(); x=list(csv.DictReader(content.decode().splitlines())); y=list(csv.DictReader(expected.decode().splitlines())); assert len(x)==len(y)==14140
        assert all((u['Subject_id'],u['Study_id'],u['Predict_class'])==(v['Subject_id'],v['Study_id'],v['Predict_class']) for u,v in zip(x,y)); diff=np.array([abs(float(u['Probability'])-float(v['Probability'])) for u,v in zip(x,y)]); report.update(byte_identical=content==expected,max_abs=float(diff.max()),changed_values=int((diff>0).sum())); assert diff.max()<=1.01e-6,report
    a.out.with_suffix('.reproduction.json').write_text(json.dumps(report,indent=2)); print('RAW_REPRODUCTION_DONE',json.dumps(report),flush=True)
if __name__=='__main__': main()
