"""Resume only raw reproduction/timing of immutable candidate17 in one GPU process.
Logs stage boundaries; does not modify packaged code, weights, config or CSV.
"""
import os,sys,json,time,hashlib,importlib.util,socket
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'results/gpt_20261030_f';D=O/'deployment/17_pool20_c1';S=O/'candidates/17_pool20_c1'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2))
print('FINISH_BEGIN',socket.gethostname(),os.getenv('SLURM_JOB_ID'),flush=True)
assert os.getenv('SLURM_JOB_ID')
report=json.load(open(S/'manifest.json'));assert report['status']=='VALID_COMPLETE_TEST_PENDING'
before={str(p.relative_to(D)):sha(p) for p in D.rglob('*') if p.is_file() and ('model' in p.parts or 'code' in p.parts) and '__pycache__' not in p.parts}
csv_sha=sha(S/'submission.csv');cfg_sha=sha(D/'model/candidate.json')
print('IMPORT_TORCH_START',flush=True)
import torch
print('IMPORT_TORCH_DONE',flush=True);torch.set_num_threads(4)
print('CUDA_CHECK_START',flush=True);assert torch.cuda.is_available();x=torch.zeros(1,device='cuda');torch.cuda.synchronize();del x
print('CUDA_CHECK_DONE',torch.cuda.get_device_name(),flush=True)
sys.path.insert(0,str(D/'code'));spec=importlib.util.spec_from_file_location('predict',D/'code/predict.py');impl=importlib.util.module_from_spec(spec);sys.modules['predict']=impl;spec.loader.exec_module(impl)
counter=[0];original_preprocess=impl.preprocess;original_index=impl.index_images;original_load=impl.load_member
def logged_preprocess(path):
    a=original_preprocess(path);counter[0]+=1
    if counter[0]%100==0:print('RAW_PREPROCESS',counter[0],flush=True)
    return a
def logged_index(path):
    print('RAW_INDEX_START',flush=True);out=original_index(path);print('RAW_INDEX_DONE',len(out),flush=True);return out
def logged_load(root,item):
    print('RAW_LOAD_START',item['id'],flush=True);out=original_load(root,item);print('RAW_LOAD_DONE',item['id'],flush=True);return out
impl.preprocess=logged_preprocess;impl.index_images=logged_index;impl.load_member=logged_load
data=Path.home()/'projects/cxr-data/extracted'
sys.argv=['predict.py','--data-root',str(data),'--model-dir',str(D/'model'),'--out',str(D/'submission_reproduced.csv'),'--expected-csv',str(S/'submission.csv')]
impl.main()
assert sha(S/'submission.csv')==csv_sha and sha(D/'model/candidate.json')==cfg_sha
report.update(status='PASS_RAW_REPRODUCTION_ONLINE_UNTESTED',sha256=csv_sha,raw_reproduction=json.load(open(D/'submission_reproduced.reproduction.json')),
    recovery_note='Export121697 was stopped after its raw child used a CPU core without log progress/GPU load for over20min. Immutable valid/test outputs retained. Raw predict.main invoked in a fresh standalone Slurm GPU process with logging-only wrappers; packaged inference code unchanged. Root cause not established.')
save(S/'manifest.json',report)
bench=R/'results/gpt_20261030_e/benchmark_inputs';assert len(list((bench/'images100').iterdir()))==100
spec=importlib.util.spec_from_file_location('f_cost',D/'code/cost.py');cost=importlib.util.module_from_spec(spec);spec.loader.exec_module(cost)
sys.argv=['cost.py','--images-dir',str(bench/'images100'),'--warmup-dir',str(bench/'warmup5'),'--model-dir',str(D/'model'),'--out',str(D/'latency_RTX5090.json')]
print('COST_START',flush=True);cost.main()
assert before=={str(p.relative_to(D)):sha(p) for p in D.rglob('*') if p.is_file() and ('model' in p.parts or 'code' in p.parts) and '__pycache__' not in p.parts}
report['latency']=json.load(open(D/'latency_RTX5090.json'));report['latency_cohort']='105 fixed local images; not official sample; RTX5090 not T4'
report['files']=[dict(path=str(p.relative_to(D)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(D.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and 'timing_predictions' not in p.parts and p.name!='manifest.json']
save(S/'manifest.json',report);save(D/'manifest.json',report);print('CANDIDATE_READY',json.dumps(report),flush=True)
