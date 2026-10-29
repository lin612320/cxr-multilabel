"""Compare completed c8 heads against both w02 and the prior spatial candidate."""
import json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_c'; va=np.load(R/'results/gpt_20261029_b/spatial/valid_meta.npz'); Z=np.load(R/'results/batch_20261125_a/_probs_all/valid_all20.npz'); assert np.array_equal(va['study_ids'],Z['study_ids']); T=json.load(open(R/'ops/perclass_w02.json'))['per_class_members']; y=va['y'][:,7]; original=Z['i05_efficientnetv2s_full_e6_grouped_hflip_s7__probs'][:,7].astype(float); base=np.mean([Z[m+'__probs'][:,7].astype(float) for m in T['c8']],axis=0)
heads={'round_B_spatial':np.load(R/'results/gpt_20261029_b/spatial/query.npz')['valid_prob'],'auc_margin_03':np.load(O/'auc_margin/auc_m03_valid.npz')['probs'],'matched_BCE':np.load(O/'auc_margin/bce_control_valid.npz')['probs'],'shallow_mean':np.load(O/'shallow/mean_head.npz')['valid_prob'],'shallow_attention':np.load(O/'shallow/attention_head.npz')['valid_prob'],'view_gate':np.load(O/'view_gate/head.npz')['valid_prob']}
preds={n:base+(p.astype(float)-original)/4 for n,p in heads.items()}; reference=preds['round_B_spatial']; groups=np.unique(va['groups']); members=[np.where(va['groups']==g)[0] for g in groups]; rng=np.random.default_rng(20261029); deltas={n:[] for n in heads}
for b in range(1000):
    ix=np.concatenate([members[k] for k in rng.integers(len(groups),size=len(groups))]); yy=y[ix]
    if yy.min()==yy.max(): continue
    ref=roc_auc_score(yy,reference[ix])
    for n,p in preds.items(): deltas[n].append(roc_auc_score(yy,p[ix])-ref)
rows=[]
for n,p in preds.items():
    auc=float(roc_auc_score(y,p)); rows.append(dict(name=n,c8_auc=auc,macro_delta_vs_w02=(auc-roc_auc_score(y,base))/10,c8_delta_vs_round_B=auc-roc_auc_score(y,reference),patient_bootstrap_95_delta_vs_round_B=np.quantile(deltas[n],[.025,.975]).tolist(),spearman_vs_round_B=float(spearmanr(p,reference).statistic)))
report=dict(valid_studies=len(y),valid_patients=len(groups),bootstrap=1000,selection_warning='exploratory reused valid; intervals not adjusted for experiment selection and not online confidence',baseline_w02_c8=float(roc_auc_score(y,base)),rows=rows); (O/'completed_head_comparison.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
