"""Complete already bit-validated FAST runtime in a fresh GPU job; no prior DataLoader.
Reuse recorded paired timing only after confirming packaged source is Git-identical.
"""
import gc,importlib.util,subprocess,zipfile
from gpt_f_common import *
OLD=O/'deployment/17_pool20_c1';D=O/'deployment/17_pool20_c1_fast';S=O/'candidates/17_pool20_c1'
@torch.no_grad()
def main():
    print('FRESH_FAST_BEGIN',os.getenv('SLURM_JOB_ID'),flush=True);guard();assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(1)
    assert not (O/'selected_delivery.json').exists()
    old=json.load(open(S/'manifest.json'));timings=json.load(open(O/'runtime_timing_comparison.json'));audit=json.load(open(O/'runtime_valid_bitwise.json'))
    assert audit['fusion_identical'] and all(v['bit_identical'] for v in audit['members'].values())
    assert timings['fast']['mean_ms']<timings['original']['mean_ms']*.95
    for p in (D/'code').iterdir():
        if p.is_file():assert subprocess.check_output(['git','show',':'+str(p.relative_to(R))],cwd=R)==p.read_bytes(),p
    immutable={str(p.relative_to(D)):sha(p) for base in ['model','code'] for p in (D/base).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    sys.path.insert(0,str(D/'code'));spec=importlib.util.spec_from_file_location('predict',D/'code/predict.py');impl=importlib.util.module_from_spec(spec);sys.modules['predict']=impl;spec.loader.exec_module(impl)
    counter=[0];pre=impl.preprocess;idx=impl.index_images;lm=impl.load_member
    def progress(path):
        a=pre(path);counter[0]+=1
        if counter[0]%100==0:print('RAW_PREPROCESS',counter[0],flush=True)
        return a
    def index(path):
        print('RAW_INDEX_START',flush=True);x=idx(path);print('RAW_INDEX_DONE',len(x),flush=True);return x
    def load(root,item):
        print('RAW_LOAD',item['id'],flush=True);return lm(root,item)
    impl.preprocess=progress;impl.index_images=index;impl.load_member=load
    sys.argv=['predict.py','--data-root',str(Path.home()/'projects/cxr-data/extracted'),'--model-dir',str(D/'model'),'--out',str(D/'submission_reproduced.csv'),'--expected-csv',str(S/'submission.csv')];impl.main()
    raw=json.load(open(D/'submission_reproduced.reproduction.json'));assert raw['byte_identical'] and raw['sha256']==old['sha256']
    assert immutable=={str(p.relative_to(D)):sha(p) for base in ['model','code'] for p in (D/base).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    report=dict(old);report.update(runtime_variant='prehalf_shared_input_threads1',original_latency=old['latency'],latency=timings['fast'],paired_original_latency=timings['original'],raw_reproduction=raw,valid_bitwise_audit=audit,
        runtime_note='All eight full valid member predictions bit-identical; fused valid identical; raw CSV byte-identical. Same candidate17 weights/config/CSV. Original preserved. Paired timing and valid audit completed in121805; raw run resumed in a fresh allocation after prolonged no-progress phase. Root cause unconfirmed; source hashes checked against Git index before recovery.')
    ps=sorted(p for folder in ['code','model','licenses'] for p in (D/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    report['total_deployment_bytes']=sum(p.stat().st_size for p in ps);report['files']=[dict(path=str(p.relative_to(D)),bytes=p.stat().st_size,sha256=sha(p)) for p in ps];save(D/'manifest.json',report);save(O/'runtime_fast_manifest.json',report)
    csv_sha=sha(S/'submission.csv');entries=report['files']+[dict(path='submission.csv',bytes=(S/'submission.csv').stat().st_size,sha256=csv_sha)]
    readme='Candidate17 FAST execution; weights, configuration and CSV unchanged. Full valid predictions bit-identical.\npython code/predict.py --data-root /path/to/extracted --model-dir model --out reproduced.csv --expected-csv submission.csv\npython code/cost.py --images-dir /path/to/images100 --warmup-dir /path/to/warmup5 --model-dir model --out latency.json\nFP16 Conv/Linear, unchanged normalization precision; shared normalized input; CPU threads=1. Both entry points use infer_shared.\nRTX5090 mean '+str(timings['fast']['mean_ms'])+'ms, above100ms target. Actual T4 unmeasured; not latency-certified.\nCSV SHA256 '+csv_sha+'\n'
    dest=O/'DEPLOY_ROUND_F_17_pool20_c1_FAST.zip';assert not dest.exists()
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as zz:
        for p in ps:zz.write(p,str(p.relative_to(D)))
        zz.write(S/'submission.csv','submission.csv');zz.write(D/'manifest.json','candidate_manifest.json');zz.write(S/'source_provenance.json','source_provenance.json');zz.writestr('README.txt',readme);zz.writestr('FILES_SHA256.json',json.dumps(entries,indent=2));size=sum(i.file_size for i in zz.infolist());assert size<=500000000,size
    selected=dict(deployment_file=dest.name,bytes=dest.stat().st_size,uncompressed_bytes=size,sha256=sha(dest),candidate_id=17,csv_sha256=csv_sha,valid_macro=old['candidate_same_device']['macro'],latency_ms=timings['fast']['mean_ms'],actual_T4=False)
    save(O/'selected_delivery.json',selected);print('FAST_RUNTIME_COMPLETE',json.dumps(selected),flush=True)
if __name__=='__main__':main()
