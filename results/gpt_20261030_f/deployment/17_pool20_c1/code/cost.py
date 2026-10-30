"""Official timing protocol: five warmup images, 100 images, three serial rounds.
Imports the exact preprocessing, inference, loading and fusion used by predict.py.
"""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from predict import load_member,fuse,preprocess,infer_member

def images(root):
    return sorted(p for p in root.rglob('*') if p.suffix.lower() in ['.jpg','.jpeg','.png'])

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--images-dir',type=Path,required=True); ap.add_argument('--warmup-dir',type=Path,required=True); ap.add_argument('--model-dir',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args(); torch.set_num_threads(4); assert torch.cuda.is_available(); cfg=json.load(open(a.model_dir/'candidate.json')); assert cfg['batch_size']==1; nets=[load_member(a.model_dir,m) for m in cfg['members']]; warm=images(a.warmup_dir); paths=images(a.images_dir); assert len(warm)==5 and len(paths)==100; a.out.parent.mkdir(parents=True,exist_ok=True); output_dir=a.out.parent/'timing_predictions'; output_dir.mkdir(exist_ok=True)
    def one(path):
        gray=preprocess(path)[None]; p=fuse([infer_member(net,gray,item,cfg).astype(float) for net,item in zip(nets,cfg['members'])],cfg)
        with (output_dir/(path.stem+'.csv')).open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\r\n'); w.writerow(['Predict_class','Probability']); w.writerows((j+1,format(p[0,j],'.6f')) for j in range(10))
        return p
    for path in warm: one(path)
    times=[]
    for rep in range(3):
        row=[]
        for path in paths:
            torch.cuda.synchronize(); start=time.perf_counter(); one(path); torch.cuda.synchronize(); row.append((time.perf_counter()-start)*1000)
        times.append(row)
    per_image=np.mean(times,axis=0); device=torch.cuda.get_device_name(); report=dict(device=device,batch_size=1,samples=100,rounds=3,warmup_images=5,mean_ms=float(np.mean(per_image)),median_ms=float(np.median(per_image)),p95_ms=float(np.quantile(per_image,.95)),per_image_three_round_mean_ms=per_image.tolist(),includes='read raw image through final prediction file write; excludes model loading and warmup',actual_T4=('T4' in device),total_model_file_bytes=sum(p.stat().st_size for p in a.model_dir.rglob('*') if p.is_file())); a.out.write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
