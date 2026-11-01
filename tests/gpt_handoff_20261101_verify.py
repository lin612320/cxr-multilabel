"""Read-only handoff SHA verifier. No training, GPU, or network access."""
import argparse, hashlib, json
from pathlib import Path

def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--large-artifacts',action='store_true');args=ap.parse_args()
    root=Path(__file__).resolve().parents[1];base=root/'results/gpt_20261101_q/agent_handoff'
    count=0
    for filename,key in [('LOCAL_IMPORT_MANIFEST.json','files'),('SOURCE_EVIDENCE_INDEX.json','files')]:
        p=base/filename
        if not p.exists(): raise SystemExit('Missing handoff index: '+str(p))
        for item in json.loads(p.read_text(encoding='utf-8'))[key]:
            f=(root/item['path']).resolve()
            assert f.is_relative_to(root), item['path']
            assert f.is_file(), item['path']
            assert f.stat().st_size==item['bytes'],item['path']
            assert sha(f)==item['sha256'],item['path']
            count+=1
    large_count=0
    if args.large_artifacts:
        for item in json.loads((base/'LARGE_ARTIFACTS.json').read_text(encoding='utf-8'))['artifacts']:
            f=(root/item['path']).resolve();assert f.is_relative_to(root)
            assert f.stat().st_size==item['bytes'] and sha(f)==item['sha256'],item['path'];large_count+=1
    print(json.dumps({'status':'PASS','metadata_entries':count,'large_artifacts_rehashed':large_count}))

if __name__=='__main__':main()
