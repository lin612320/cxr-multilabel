"""Archive completed Round J evidence only; never launches training or evaluation."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

R = Path(__file__).resolve().parents[1]
O = R / 'results/gpt_20261031_j'
H = R / 'results/gpt_20261030_h'
PROTECTED = {
    'src/train.py': '62df035432d29ceaf32088f69525eb66abfe382d9c4651f15c105469f41aca29',
    'ops/perclass_w02.json': '7b8d66cb6bb9e477ae45a2d26d71f2f48e7b77d27bda5cb084789e7b1e8ff58a',
    'submit/code/utils.py': '3d376f2e05760d8f79dc2e654ae82dcf2e41acd949adcb02fba18b66e218ae82',
    'experiments/batch_20261019_a/l2_paths.env': '673fdff64ae2f4ae62033a5b7d027d450fb079964e2928171e5a9b85e3282a15',
}

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def run(*args):
    return subprocess.check_output(args, cwd=R, text=True).strip()

def prepare():
    loss = json.loads((O / 'evaluation/summary.json').read_text())
    pool = json.loads((O / 'pooling/summary.json').read_text())
    audits = json.loads((O / 'LOSS_EXPERIMENT_FINAL_REVIEW.json').read_text())['audits']
    assert len(audits) == 6 and all(a['audit'] == 'PASS' for a in audits)
    assert loss['baseline_exact_match'] and pool['baseline_exact_match']
    assert not loss['promising_for_full_training'] and not pool['review_ready']
    assert not (O / 'FULL_TRAINING_REVIEW_READY.json').exists()
    assert not (O / 'POOLING_REVIEW_READY.json').exists()
    results = {k: v for k, v in loss['candidates'].items() if k != 'baseline'}
    results['fixed_rms_pooling'] = pool['candidate']
    assert len(results) == 4 and all(v['mean_fold_delta'] < 0 for v in results.values())
    queue = run('squeue', '-u', 'pb24010438', '-h', '-o', '%i %T %M %C %b %N')
    assert not queue, 'Do not claim cleanup while any user job remains active'
    actual = {p: sha(R / p) for p in PROTECTED}
    assert actual == PROTECTED
    for jid in (122721, 122751):
        saved = O / f'SLURM_FINAL_{jid}.txt'
        live = subprocess.run(['scontrol','show','job',str(jid)], cwd=R, text=True, capture_output=True)
        if live.returncode == 0:
            status = live.stdout
        else:
            (O / f'SLURM_RETENTION_{jid}.txt').write_text(live.stderr + '\nUsing preserved completion snapshot: ' + saved.name + '\n')
            status = saved.read_text()
        assert 'JobState=COMPLETED' in status and 'ExitCode=0:0' in status
        if live.returncode == 0: saved.write_text(status)
    report = dict(at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  status='COMPLETE_HOLD', decision='All four full-fusion deltas negative; no submission recommended',
                  online_best_last_known=77.71, last_feedback=77.37,
                  baseline=loss['candidates']['baseline'], results=results, audits=audits,
                  protected_sha256=actual, queue=queue, production_models=0, candidate_csvs=0,
                  submission_attempts=0, tests='Original57 + H4 PASS; new hybrid4 PASS',
                  compute_complete_jobs=[122715,122721,122751], startup_failed_jobs=[122719,122750],
                  code_commit_before_final_archive=run('git','rev-parse','HEAD'))
    (O/'FINAL_REVIEW.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (O/'LIVE_STATUS.json').write_text(json.dumps({k:report[k] for k in ('at','status','decision','queue','production_models','candidate_csvs','submission_attempts')}, indent=2))
    print(json.dumps(dict(status=report['status'], queue=queue, deltas={k:v['mean_fold_delta'] for k,v in results.items()})))

def archive():
    assert json.loads((O/'FINAL_REVIEW.json').read_text())['status']=='COMPLETE_HOLD'
    assert not run('squeue','-u','pb24010438','-h','-o','%i')
    own = run('git','status','--porcelain','--',str(O.relative_to(R)), 'tests/gpt_j_archive.py')
    assert not any(line[:2].strip() not in ('??',) for line in own.splitlines()), own
    head = run('git','rev-parse','HEAD')
    hzip = H/'ROUND_H_HANDOVER_20261030_FINAL.zip'
    assert sha(hzip)=='ed6542f468bd0e6e3c228dbd9bfc330aa6081f4c20b0cbc7cac2c7e1390626a3'
    paths = {}
    for p in O.rglob('*'):
        if p.is_file() and p.suffix in ('.json','.txt','.log','.npz','.jsonl') and p.name!='ARCHIVE_RECEIPT.json':
            paths[p.relative_to(R).as_posix()] = p
    for pattern in ('gpt_j*.py','test_gpt_j*.py','gpt_j_configs/*.json','gpt_h*.py','test_gpt_h*.py','gpt_h_configs/*.json','gpt_oof3_20261029.json','gpt_oof_fold*_20261029.json'):
        for p in (R/'tests').glob(pattern):
            if p.is_file():
                rel=p.relative_to(R).as_posix()
                run('git','ls-files','--error-unmatch',rel)
                paths[rel]=p
    raws=list((H/'baseline').glob('*/*/val_pred.npz'))
    assert len(raws)==21
    for p in raws: paths[p.relative_to(R).as_posix()]=p
    paths['reference/'+hzip.name]=hzip
    data={name:p.read_bytes() for name,p in sorted(paths.items())}
    data['GIT_SOURCE_COMMIT.txt']=(head+'\nbranch results/gpt-20261029-a\n').encode()
    data['README_先读我.txt']=(O/'ROUND_J_HANDOVER_FINAL_CN.txt').read_bytes()
    manifest={name:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for name,b in data.items()}
    data['MANIFEST_SHA256.json']=json.dumps(manifest,indent=2,ensure_ascii=False).encode()
    target=O/'ROUND_J_HANDOVER_20261031_FINAL.zip'
    assert not target.exists(), 'Preserve existing archive'
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,b in data.items(): z.writestr(name,b)
    with zipfile.ZipFile(target) as z: assert z.testzip() is None
    receipt=dict(source_commit=head,branch='results/gpt-20261029-a',archive=target.name,
                 bytes=target.stat().st_size,sha256=sha(target),entries=len(data),
                 manifest_files=len(manifest),status='COMPLETE_HOLD')
    (O/'ARCHIVE_RECEIPT.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','archive'])
    args=parser.parse_args(); prepare() if args.mode=='prepare' else archive()
