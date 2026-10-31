"""Diagnostic: same official-valid cohort, H fold-trained versus full production models.
No fitted coefficients, new candidate, or test-data access.
"""
import gc,json,os,time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from gpt_m_resolution import R,O,H,guard,fuse,predict
from gpt_h_evaluate import sha
from src.dataset import CXRCache,CXRDataset,load_label_map
from src.train import build_model,_load_ckpt,study_labels_from
def main():
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4);guard();out=O/'transfer_audit';out.mkdir();cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320');labels=load_label_map(Path.home()/'projects/cxr-data/extracted/cxr_first/valid.csv');table=json.load(open(R/'ops/perclass_w02.json'))['per_class_members'];names=sorted({n for v in table.values() for n in v});alltable={c:names for c in table};reports=[];sources=[]
    for f in range(3):
        ms={}
        for n in names:
            guard();d=H/f'baseline/fold{f}'/n.split('_')[0];r=json.load(open(d/'complete.json'));assert sha(R/r['checkpoint'])==r['checkpoint_sha256'];cfg=json.load(open(R/r['path']));ck=torch.load(R/r['checkpoint'],map_location='cpu',weights_only=False);net=build_model(cfg['model'],10,False,size=320);_load_ckpt(net,ck['model']);net.cuda().eval();ds=CXRDataset(cache,'valid',labels,None,False,cfg['norm_mean'],cfg['norm_std']);assert len(ds)==1422 and len(ds.study_list)==859;ms[n]=predict(net,ds,int(cfg['batch_size']));sources.append(dict(fold=f,member=n,checkpoint_sha256=r['checkpoint_sha256'],config_sha256=sha(R/r['path'])));del net,ck;gc.collect();torch.cuda.empty_cache()
        y=study_labels_from(ds);base=fuse(ms,table);glob=fuse(ms,alltable);half=.5*base.astype(float)+.5*glob.astype(float);p={'perclass':base,'global':glob,'half':half};sc={k:roc_auc_score(y,v,average=None) for k,v in p.items()};r=dict(fold_model=f,base_macro=float(sc['perclass'].mean()),global_macro=float(sc['global'].mean()),half_macro=float(sc['half'].mean()),global_delta=float((sc['global']-sc['perclass']).mean()),half_delta=float((sc['half']-sc['perclass']).mean()),per_class={k:v.tolist() for k,v in sc.items()});reports.append(r);np.savez_compressed(out/f'fold_model_{f}_official_valid.npz',study_ids=ds.study_list,y=y,**p,**ms);print('TRANSFER_AUDIT_COMPLETE',r,flush=True)
    result=dict(evaluation_cohort='Repeated official valid,859studies; not a new OOF estimate',model_context='H patient-fold-trained backbones, original fold-local normalization,unquantized,batch32',reports=reports,mean_global_delta=float(np.mean([r['global_delta'] for r in reports])),mean_half_delta=float(np.mean([r['half_delta'] for r in reports])),sources=sources,job=os.environ['SLURM_JOB_ID'],code_sha256=sha(Path(__file__)),caveat='Diagnostic only; same cohort with different training subsets and weights, not a causal proof. No new mixture selected.')
    (out/'summary.json').write_text(json.dumps(result,indent=2));(out/'FINISHED.json').write_text(json.dumps(dict(summary_sha256=sha(out/'summary.json'))))
if __name__=='__main__':main()
