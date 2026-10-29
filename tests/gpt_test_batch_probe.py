import sys,os,json
from pathlib import Path
import torch,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.collect_member_probs import predict_study
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261029_b/deployment'; torch.set_num_threads(4)
z=np.load(R/'results/batch_20261118_a/_probs/test_plain.npz'); kp=np.load(R/'results/gpt_20261029_a/c1_candidates/k02/predictions.npz')['test']; tab=json.load(open(O/'model/per_class_members.json')); rows=[]
for member in sorted(set(sum(tab.values(),[]))):
    ref=kp if member.startswith('k02_') else z[member+'__probs']
    for bs in [32,64]:
        v,_,ids,count,_=predict_study(O/'model'/(member+'.pth'),Path.home()/'projects/cxr-data/extracted',Path.home()/'projects/cxr-cache','test',bs,3,torch.device('cuda'))
        assert np.array_equal(ids,z['study_ids']) and count.sum()==2218
        row=dict(member=member,batch_size=bs,max_abs=float(abs(v-ref).max()),changed=int((v!=ref).sum())); rows.append(row); print('TEST_BATCH',row,flush=True)
        if row['max_abs']==0: break
(O/'test_batch_probe.json').write_text(json.dumps(rows,indent=2)); print('TEST_BATCH_DONE',flush=True)
