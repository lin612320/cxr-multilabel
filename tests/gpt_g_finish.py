from pathlib import Path
import json,subprocess,hashlib,zipfile
import numpy as np
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1];O=R/'results/gpt_20261030_g';D=O/'patient_pilot/fullnetwork/oof/fold0'
queue=subprocess.check_output(['squeue','-h','-u','pb24010438','-o','%i %j'],text=True);assert 'roundG_patient' not in queue,queue
logs={p.name:p.read_text() for p in O.glob('pilot_*.log')}
result=dict(candidate17_score=77.37,online_best=77.71,recommended_new_submission=None,regression_checks=max([s.count('✅') for s in logs.values()]+[0]),jobs={'independent_pass':121968,'cancelled_while_pending':121976,'historical_cache_identity_failed_before_training':121979,'repair_shell_failed_and_redundant_job_cancelled':121984,'corrected_pilot':121986})
assert result['regression_checks']==57
if all((D/a/'summary.json').exists() for a in ['bce','patient']):
 b=np.load(D/'bce/predictions.npz');p=np.load(D/'patient/predictions.npz');assert np.array_equal(b['study_ids'],p['study_ids']) and np.array_equal(b['y'],p['y'])
 bs=json.load(open(D/'bce/summary.json'));ps=json.load(open(D/'patient/summary.json'));assert bs['steps']==ps['steps'] and bs['order_sha256']==ps['order_sha256'];assert {k for k in bs['config'] if bs['config'][k]!=ps['config'][k]}=={'loss'}
 ba=roc_auc_score(b['y'],b['probs'],average=None);pa=roc_auc_score(p['y'],p['probs'],average=None)
 meta=np.load(R/'results/gpt_20261029_c/oof/oof_predictions.npz');gm=dict(zip(meta['study_ids'],meta['groups']));groups=np.array([gm[s] for s in b['study_ids']]);u,inv,n=np.unique(groups,return_inverse=True,return_counts=True)
 wd=roc_auc_score(b['y'],p['probs'],sample_weight=1/n[inv],average=None)-roc_auc_score(b['y'],b['probs'],sample_weight=1/n[inv],average=None)
 result['pilot']=dict(completed=True,folds=1,epochs=1,baseline_bce_macro=float(ba.mean()),patient_macro=float(pa.mean()),delta_macro=float((pa-ba).mean()),per_class_delta=(pa-ba).tolist(),patient_weighted_delta_macro=float(wd.mean()),training_order_matched=True,source_sha256=bs['config']['source_sha256'],not_submission_evidence=True)
else:result['pilot']=dict(completed=False,reason='Check bounded job logs; no paired result, no candidate promoted')
(O/'FINAL_STATUS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
with (O/'POSTMORTEM_CN.txt').open('a') as f:
 f.write('\n最终执行补记：121979在训练前被历史缓存身份断言拦截，max_abs=.00390625，根因未确诊。保留历史差异，修正为同一节点两臂新计算起点必须逐值完全一致、同源checkpoint SHA和study顺序一致。首次修复shell有引号错误，冗余作业121984已取消；修复编译通过后启动121986。最终硬截止17:54，保留18点交付期限。\n')
 f.write(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 if result['pilot']['completed']:
  f.write('该单折单轮结果只衡量这一固定配方的初步方向，不是完整77.71融合的OOF，也不构成破78证据。\n')
print(json.dumps(result,ensure_ascii=False),flush=True)
