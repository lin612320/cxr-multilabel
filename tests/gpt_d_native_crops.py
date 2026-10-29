"""Fixed native-image detail crops; no fitting or test-distribution adaptation."""
import os,sys,time,json,hashlib,multiprocessing as mp
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R))
from scripts.make_cache import crop_black
BOXES=[(0.,.1,.6,.9),(.4,.1,1.,.9)]
DEADLINE=datetime.fromisoformat('2026-10-30T00:45:00+08:00').timestamp()
def guard():
    if time.time()>=DEADLINE: raise RuntimeError('COMPUTE_DEADLINE_REACHED')
def crops(arr):
    h,w=arr.shape; out=[]
    for x0,y0,x1,y1 in BOXES:
        q=arr[int(h*y0):int(h*y1),int(w*x0):int(w*x1)]; assert min(q.shape)>0
        out.append(np.asarray(Image.fromarray(q).resize((320,320),Image.Resampling.LANCZOS,reducing_gap=2.0)))
    return np.stack(out)
def init_worker(out,global_path,data):
    global MM,GG,DATA
    MM=np.load(out,mmap_mode='r+'); GG=np.load(global_path,mmap_mode='r'); DATA=Path(data)
def work(e):
    guard(); i=e['i']
    with Image.open(DATA/e['rel']) as im: a=np.asarray(im.convert('L'))
    a,box=crop_black(a); q=crops(a); MM[i]=q
    if i%1000==0:
        g=np.asarray(Image.fromarray(a).resize((320,320),Image.Resampling.LANCZOS,reducing_gap=2.0)); err=int(np.abs(g.astype(int)-GG[i].astype(int)).max()); assert err==0,(i,err); diff=float(np.abs(q.astype(float)-crops(GG[i]).astype(float)).mean()); assert diff>0; return dict(index=i,source_shape=list(a.shape),cached_global_max_abs=err,native_vs_lowres_mae=diff)
    return None
if __name__=='__main__':
    assert os.getenv('SLURM_JOB_ID'); C=Path.home()/'projects/cxr-cache/v1_320'; O=R/'results/gpt_20261029_d/detail_cache'; O.mkdir(parents=True,exist_ok=True); entries=json.load(open(C/'index.json')); assert len(entries)==33984; path=O/'native_crops.npy'
    if (O/'COMPLETE.json').exists(): print('CROP_CACHE_ALREADY_COMPLETE'); raise SystemExit(0)
    mm=np.lib.format.open_memmap(path,mode='w+',dtype=np.uint8,shape=(len(entries),2,320,320)); mm.flush(); del mm; t=time.time(); checks=[]
    with mp.get_context('fork').Pool(3,initializer=init_worker,initargs=(str(path),str(C/'images.npy'),str(Path.home()/'projects/cxr-data/extracted'))) as pool:
        for i,r in enumerate(pool.imap_unordered(work,entries,chunksize=8),1):
            guard()
            if r is not None: checks.append(r)
            if i%1000==0: print('NATIVE_CROP_CACHE',i,len(entries),round(time.time()-t,1),flush=True)
    meta=dict(job=os.environ['SLURM_JOB_ID'],shape=[len(entries),2,320,320],boxes=BOXES,index_sha256=hashlib.sha256((C/'index.json').read_bytes()).hexdigest(),source='original JPEG after existing crop_black',checks=checks,minutes=(time.time()-t)/60); (O/'COMPLETE.json').write_text(json.dumps(meta,indent=2)); print('CROP_CACHE_COMPLETE',meta['minutes'],len(checks),flush=True)
