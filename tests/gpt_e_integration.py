"""Fixed integration: replace w02 with DINO; c8=.8 old four-CNN mean+.2 DINO.
Store k01 matrix weights as symmetric per-output-channel int8 to fit actual 500MB.
No calibration data, activation quantization, test fitting, or weight search.
"""
import json,hashlib,gc
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'
IDS={'g04':'g04_densenet201_320_e10_s42_full','eff':'i05_efficientnetv2s_full_e6_grouped_hflip_s7','k01':'k01_convnext_t_320_e25_s7_full','k04':'k04_convnext_s_320_e25_s42_full','m02':'m02_convnext_t_ssl_320_e10_s42_full','t02':'t02_efficientnetv2s_full_e8_grouped_hflip_s7'}
SOURCE=R/'results/batch_20261024_b'/IDS['k01']/'best.pth'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare(variant):
    dest=O/'packed_legacy/k01_int8.pth'; dest.parent.mkdir(parents=True,exist_ok=True)
    metrics=json.load(open(SOURCE.parent/'metrics.json')); assert metrics['train_images']==30344 and metrics['model']=='convnext_tiny'
    (dest.parent/'k01_training_metrics.json').write_text(json.dumps(metrics,indent=2))
    if not dest.exists():
        ck=torch.load(SOURCE,map_location='cpu',weights_only=False); original=ck['model']; state={}; scales={}; errors={}
        for name,w in original.items():
            if w.is_floating_point() and w.ndim>=2:
                scale=w.float().flatten(1).abs().amax(1).clamp_min(1e-12)/127; shape=[len(scale)]+[1]*(w.ndim-1); q=(w.float()/scale.reshape(shape)).round().clamp(-127,127).to(torch.int8); restored=q.float()*scale.reshape(shape); state[name]=q; scales[name]=scale; errors[name]=float((restored-w.float()).abs().max())
            else: state[name]=w
        torch.save(dict(model=state,quant_scales=scales,model_name=ck['model_name'],format='symmetric per-output-channel int8 weights; float32 dequantize on load',source_sha256=sha(SOURCE),full_training_images=30344),dest)
        (dest.with_suffix('.json')).write_text(json.dumps(dict(source=str(SOURCE),source_sha256=sha(SOURCE),packed_sha256=sha(dest),packed_bytes=dest.stat().st_size,quantized_tensors=len(scales),maximum_weight_error=errors,calibration_data='none'),indent=2))
    provenance=json.load(open(dest.with_suffix('.json'))); assert provenance['source_sha256']==sha(SOURCE) and provenance['packed_sha256']==sha(dest)
    selected=['g04','eff','k01','k04','m02','t02',variant]; sources={k:R/'results/gpt_20261029_b/deployment/model'/(v+'.pth') for k,v in IDS.items()}; sources['k01']=dest; sources[variant]=O/'production'/({'dino':'initial','short':'short','sam':'sam'}[variant])/'full/fold0/model.pth'; return selected,sources
def weights(selected):
    variant=selected[-1]; reverse={v:k for k,v in IDS.items()}; table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; w=np.zeros((10,len(selected)))
    for j in range(10):
        members=table['c'+str(j+1)]
        for rid in members:
            name=variant if rid.startswith('w02_') else reverse[rid]; w[j,selected.index(name)]+=1/len(members)
    assert w[7,selected.index(variant)]==0; w[7]*=.8; w[7,selected.index(variant)]=.2; assert np.allclose(w.sum(1),1); return w
def reference(selected,V):
    z=np.load(O/'foundation_valid.npz'); probs=[V[IDS[k]+'__probs'].astype(float) if k in IDS else z[k] for k in selected]; return (np.stack(probs,2)*weights(selected)[None]).sum(2)
@torch.no_grad()
def quant_audit(impl,ds,quant_predictions,cfg,guard):
    item=dict(id='k01_unquantized_control',file=SOURCE.name,kind='standard',sha256=sha(SOURCE)); net=impl.load_member(SOURCE.parent,item); sums=np.zeros((len(ds.study_list),10)); counts=np.zeros(len(ds.study_list),int)
    for b in DataLoader(ds,batch_size=1,shuffle=False,num_workers=2):
        guard(); gray=np.rint(b['image'][:,0].numpy()*255).astype(np.uint8); p=impl.infer_member(net,gray,item,cfg); ix=b['study_idx'].numpy(); np.add.at(sums,ix,p); np.add.at(counts,ix,1)
    pred=(sums/counts[:,None]).astype(np.float32).astype(float); y=np.load(O/'foundation_valid.npz')['y']; delta=roc_auc_score(y,quant_predictions,average=None)-roc_auc_score(y,pred,average=None); result=dict(macro_delta=float(delta.mean()),per_class_delta=delta.tolist(),max_abs_probability_delta=float(abs(pred-quant_predictions).max()),comparison='Identical FP16 autocast batch1 and valid images, only k01 stored weights differ',gate='abs macro delta < .001 and each class abs delta < .003; numerical fidelity gate, not online prediction'); (O/'k01_quantization_validation.json').write_text(json.dumps(result,indent=2)); assert abs(delta.mean())<.001 and np.max(abs(delta))<.003,result; del net; gc.collect(); torch.cuda.empty_cache(); return result
