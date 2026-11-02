from pathlib import Path
import hashlib,json
r=Path(__file__).resolve().parent
m=json.loads((r/'PACKAGE_SHA256.json').read_text(encoding='utf-8'))
for x in m['files']:
 p=r/x['path']
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 assert p.stat().st_size==x['bytes'] and h.hexdigest()==x['sha256'],x['path']
 print('OK',x['path'])
print('ALL FILES VERIFIED; candidate 17; verification only, no submission performed.')
