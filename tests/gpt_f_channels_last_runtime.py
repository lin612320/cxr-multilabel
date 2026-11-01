# Fixed final layout experiment; API reference:
# https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html
# Strictly reject any changed validation prediction or CSV byte.
"""Optimize execution only; adopt only with bit-exact valid and identical raw CSV.
FP16 Conv/Linear on load, one CPU thread, shared identical normalized GPU input.
One fixed layout change; no retraining, calibration, altered fusion or new submission ID.
"""
import csv,gc,shutil,importlib.util,zipfile
from torch.utils.data import DataLoader
from gpt_f_common import *
OLD=O/'deployment/17_pool20_c1';D=O/'deployment/17_pool20_c1_channels_last';S=O/'candidates/17_pool20_c1'

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

@torch.no_grad()
def main():
    guard();assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available()
    assert json.load(open(O/'regression_final.json'))['passed']
    assert (O/'runtime_fast_manifest.json').exists(), 'Preferred fast runtime must finish first'
    old=json.load(open(S/'manifest.json'));assert old['raw_reproduction']['byte_identical'] and 'latency' in old
    immutable={str(p.relative_to(OLD)):sha(p) for base in ['model','code'] for p in (OLD/base).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    assert not D.exists();(D/'model').mkdir(parents=True);shutil.copytree(OLD/'code',D/'code',ignore=shutil.ignore_patterns('__pycache__'));shutil.copytree(OLD/'licenses',D/'licenses')
    for p in (OLD/'model').iterdir():
        if p.is_file():os.link(p,D/'model'/p.name)
    path=D/'code/predict.py';s=path.read_text()
    a="""    if item['kind']!='standard':
        assert ck['train_images']==30344
        for module in net.modules():
            if isinstance(module,(torch.nn.Linear,torch.nn.Conv2d)): module.half()
"""
    b="""    if item['kind']!='standard': assert ck['train_images']==30344
    for module in net.modules():
        if isinstance(module,(torch.nn.Linear,torch.nn.Conv2d)): module.half()
"""
    assert s.count(a)==1;s=s.replace(a,b)
    start=s.index('@torch.no_grad()\ndef predict(');end=s.index('\ndef main():',start)
    replacement="""@torch.no_grad()
def infer_shared(nets,gray,cfg):
    assert all(item['kind']=='standard' for item in cfg['members'])
    x=torch.from_numpy(gray[:,None].copy()).float()/255
    x=((x-cfg['norm']['mean'])/cfg['norm']['std']).repeat(1,3,1,1).cuda()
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
"""
    s=s[:start]+replacement+s[end:];s=s.replace('torch.set_num_threads(4)','torch.set_num_threads(1)');s=s.replace('return net.cuda().eval()', 'return net.to(memory_format=torch.channels_last).cuda().eval()');s=s.replace(".repeat(1,3,1,1).cuda()", ".repeat(1,3,1,1).cuda().contiguous(memory_format=torch.channels_last)");path.write_text(s)
    path=D/'code/cost.py';s=path.read_text();s=s.replace('from predict import load_member,fuse,preprocess,infer_member','from predict import load_member,fuse,preprocess,infer_member,infer_shared')
    a="[infer_member(net,gray,item,cfg).astype(float) for net,item in zip(nets,cfg['members'])]";assert s.count(a)==1;s=s.replace(a,'[p.astype(float) for p in infer_shared(nets,gray,cfg)]');s=s.replace('torch.set_num_threads(4)','torch.set_num_threads(1)');path.write_text(s)
    sys.path.insert(0,str(OLD/'code'));bench=E/'benchmark_inputs'
    # Matched timing in one allocation, original then optimized runtime.
    timings={}
    for label,root in [('original',O/'deployment/17_pool20_c1_fast'),('fast',D)]:
        guard();impl=module(root/'code/predict.py','predict');cost=module(root/'code/cost.py','f_runtime_cost_'+label)
        sys.argv=['cost.py','--images-dir',str(bench/'images100'),'--warmup-dir',str(bench/'warmup5'),'--model-dir',str(root/'model'),'--out',str(D/('latency_'+label+'.json'))]
        cost.main();timings[label]=json.load(open(D/('latency_'+label+'.json')));gc.collect();torch.cuda.empty_cache()
    save(O/'runtime_timing_comparison_channels_last.json',timings);assert timings['fast']['mean_ms']<timings['original']['mean_ms']*.95,timings
    impl=module(D/'code/predict.py','predict');torch.set_num_threads(1);cfg=json.load(open(D/'model/candidate.json'))
    assert sha(D/'model/candidate.json')==sha(OLD/'model/candidate.json')
    nets=[impl.load_member(D/'model',item) for item in cfg['members']]
    cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320');data=Path.home()/'projects/cxr-data/extracted';ds=CXRDataset(cache,'valid',load_label_map(data/'cxr_first/valid.csv'),None,False,0.,1.)
    z=np.load(S/'same_device_valid.npz');assert np.array_equal(ds.study_list,z['study_ids']) and np.array_equal(study_labels_from(ds),z['y'])
    sums=[np.zeros((len(ds.study_list),10)) for _ in nets];counts=np.zeros(len(ds.study_list),int)
    for b in DataLoader(ds,batch_size=1,shuffle=False,num_workers=2):
        guard();gray=np.rint(b['image'][:,0].numpy()*255).astype(np.uint8);ix=b['study_idx'].numpy();ps=impl.infer_shared(nets,gray,cfg)
        for acc,p in zip(sums,ps):np.add.at(acc,ix,p)
        np.add.at(counts,ix,1)
    per=[(p/counts[:,None]).astype(np.float32).astype(float) for p in sums];audit={}
    for item,p in zip(cfg['members'],per):
        ref=z['packed_'+item['id']];audit[item['id']]=dict(bit_identical=np.array_equal(p,ref),max_abs=float(abs(p-ref).max()))
    pred=impl.fuse(per,cfg);save(O/'runtime_valid_bitwise_channels_last.json',dict(members=audit,fusion_identical=np.array_equal(pred,z['candidate']),max_abs=float(abs(pred-z['candidate']).max())))
    assert all(v['bit_identical'] for v in audit.values()) and np.array_equal(pred,z['candidate']),audit
    del nets;gc.collect();torch.cuda.empty_cache();print('FAST_VALID_BITWISE_PASS',flush=True)
    guard();sys.argv=['predict.py','--data-root',str(data),'--model-dir',str(D/'model'),'--out',str(D/'submission_reproduced.csv'),'--expected-csv',str(S/'submission.csv')];impl.main()
    raw=json.load(open(D/'submission_reproduced.reproduction.json'));assert raw['byte_identical'] and raw['sha256']==old['sha256']
    assert immutable=={str(p.relative_to(OLD)):sha(p) for base in ['model','code'] for p in (OLD/base).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    report=dict(old);report.update(runtime_variant='prehalf_shared_input_threads1_channels_last',original_latency=old['latency'],latency=timings['fast'],paired_original_latency=timings['original'],raw_reproduction=raw,
        valid_bitwise_audit=json.load(open(O/'runtime_valid_bitwise_channels_last.json')),runtime_note='All eight full valid member predictions bit-identical; fused valid identical; raw CSV byte-identical. Same candidate17 weights/config/CSV. Separate optimized package; original preserved. Paired timing control is prior fast variant; channels_last applied to model and input.')
    ps=sorted(p for folder in ['code','model','licenses'] for p in (D/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    report['total_deployment_bytes']=sum(p.stat().st_size for p in ps);report['files']=[dict(path=str(p.relative_to(D)),bytes=p.stat().st_size,sha256=sha(p)) for p in ps];save(D/'manifest.json',report);save(O/'runtime_channels_last_manifest.json',report)
    csv_sha=sha(S/'submission.csv');entries=report['files']+[dict(path='submission.csv',bytes=(S/'submission.csv').stat().st_size,sha256=csv_sha)]
    readme='Candidate17 optimized runtime; exact same weights, configuration, valid predictions and submission CSV as original17.\npython code/predict.py --data-root /path/to/extracted --model-dir model --out reproduced.csv --expected-csv submission.csv\npython code/cost.py --images-dir /path/to/images100 --warmup-dir /path/to/warmup5 --model-dir model --out latency.json\nFP16 Conv/Linear stored on GPU; normalizations unchanged; shared normalized input across standard models; one CPU thread; channels_last model/input memory format. Both predict and cost use infer_shared.\nRTX5090 mean '+str(timings['fast']['mean_ms'])+'ms; actual T4 unmeasured. This is not T4 latency certification.\nCSV SHA256 '+csv_sha+'\n'
    dest=O/'DEPLOY_ROUND_F_17_pool20_c1_CHANNELS_LAST.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as zz:
        for p in ps:zz.write(p,str(p.relative_to(D)))
        zz.write(S/'submission.csv','submission.csv');zz.write(D/'manifest.json','candidate_manifest.json');zz.write(S/'source_provenance.json','source_provenance.json');zz.writestr('README.txt',readme);zz.writestr('FILES_SHA256.json',json.dumps(entries,indent=2));size=sum(i.file_size for i in zz.infolist());assert size<=500000000,size
    selected=dict(deployment_file=dest.name,bytes=dest.stat().st_size,uncompressed_bytes=size,sha256=sha(dest),candidate_id=17,csv_sha256=csv_sha,valid_macro=old['candidate_same_device']['macro'],latency_ms=timings['fast']['mean_ms'],actual_T4=False)
    save(O/'selected_delivery.json',selected);print('FAST_RUNTIME_COMPLETE',json.dumps(selected),flush=True)

if __name__=='__main__':main()
