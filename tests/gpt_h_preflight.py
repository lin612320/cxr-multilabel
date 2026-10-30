from pathlib import Path
import json,subprocess,sys,hashlib,gc
import torch
R=Path(__file__).resolve().parents[1];O=R/'results/gpt_20261030_h';reg=[]
for name in ['test_gate_1124a.py','test_label_caliber.py','test_submit_perclass.py']:
 p=subprocess.run([sys.executable,str(R/'tests'/name)],cwd=R,text=True,capture_output=True);s=p.stdout+p.stderr;(O/(name+'.log')).write_text(s);assert p.returncode==0 and '[OK]' in s;reg.append(dict(name=name,checks=s.count('✅')))
assert sum(x['checks'] for x in reg)==57
members=sorted({m for v in json.load(open(R/'ops/perclass_w02.json'))['per_class_members'].values() for m in v});items=[]
for m in members:
 dirs=list((R/'results').glob('*/'+m));assert len(dirs)==1,(m,dirs);p=dirs[0]/'best.pth';x=torch.load(p,map_location='cpu',weights_only=False);cfg=x.get('config',{});item=dict(member=m,source=str(p.relative_to(R)),keys=list(x),epoch=x.get('epoch'),config=cfg)
 mp=dirs[0]/'metrics.json';item['metrics']=json.load(open(mp)) if mp.exists() else None
 item['config_files']=[str(p.relative_to(R)) for p in (R/'experiments').rglob('*') if p.is_file() and p.suffix in ['.json','.yaml','.yml'] and p.stem==m]
 items.append(item);del x;gc.collect()
out=dict(regression=reg,members=items,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip());(O/'preflight.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print('PREFLIGHT_PASS',json.dumps([dict(member=x['member'],epoch=x['epoch'],config=x['config'],config_files=x['config_files']) for x in items],ensure_ascii=False),flush=True)
