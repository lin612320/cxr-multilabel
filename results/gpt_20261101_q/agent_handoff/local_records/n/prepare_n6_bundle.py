from pathlib import Path
import ast,hashlib,zipfile
b=Path(__file__).resolve().parent;t=b/'tests'
s=(t/'gpt_n5_run.py').read_text()
s=s.replace('Fixed starting-point anchoring experiment; one coefficient, original H endpoints.','Fixed Lookahead optimizer, original loss and H endpoints.').replace('gpt_n5','gpt_n6').replace('N5','N6').replace("/'anchor'","/'lookahead'")
a=s.index("    n=json.load(open(O.parent/");z=s.index('    subprocess.run([sys.executable',a)
s=s[:a]+'''    n=json.load(open(O.parent/'N5_FINAL_REVIEW.json'));assert n['decision']=='HOLD' and not n['production_approved']
    prior=O.parent/'anchor'; ps=json.load(open(prior/'evaluation/summary.json'))
    assert ps['completed_members']==['k04'] and not ps['review_ready']
    assert n['summary_sha256']==sha(prior/'evaluation/summary.json')==json.load(open(prior/'FINISHED.json'))['summary_sha256']
'''+s[z:]
s=s.replace('(estimated+35)*60','(estimated+5)*60').replace('reserve_minutes=35','reserve_minutes=5')
s=s.replace('dict(base,n5_lambda=.01)','dict(base,n6_k=5,n6_alpha=.5)')
s=s.replace("assert json.load(open(out/'h_protocol.json'))['patient_overlap']==0 and all(json.load(open(out/'n5_training_integrity.json')).values())","assert json.load(open(out/'h_protocol.json'))['patient_overlap']==0\n            integrity=json.load(open(out/'n6_training_integrity.json'));assert integrity['slow_equals_model'] and integrity['successful_optimizer_calls']>0")
assert 'n5_' not in s
(t/'gpt_n6_run.py').write_text(s)
s=(t/'gpt_n5_evaluate.py').read_text().replace("/'anchor'","/'lookahead'").replace('N5','N6')
(t/'gpt_n6_evaluate.py').write_text(s)
files=[t/f'gpt_n6_{n}.py' for n in ['train','run','evaluate','smoke']]+[t/'test_gpt_n6_protocol.py']
for p in files:ast.parse(p.read_text());compile(p.read_text(),str(p),'exec')
with zipfile.ZipFile(b/'N6_LOOKAHEAD.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p,'tests/'+p.name)
    z.write(b/'ROUND_N6_PROTOCOL_CN.txt','results/gpt_20261031_n/ROUND_N6_PROTOCOL_CN.txt')
print('STATIC_COMPILE_PASS',len(files));print('ZIP_SHA',hashlib.sha256((b/'N6_LOOKAHEAD.zip').read_bytes()).hexdigest())
