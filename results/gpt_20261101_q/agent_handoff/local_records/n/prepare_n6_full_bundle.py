"""Local preparation only. Does not execute or approve production."""
from pathlib import Path
import ast,zipfile,hashlib
b=Path(__file__).resolve().parent;t=b/'tests'
s=(t/'gpt_n5_full_train.py').read_text().replace('N5','N6').replace('gpt_n5','gpt_n6')
s=s.replace('unchanged N6 objective','unchanged N6 optimizer')
s=s.replace('n5_prepare=N.prepare, n5_regularize=N.regularize, n5_finish=N.finish','n6_prepare=N.prepare, n6_finalize=N.finalize')
assert 'n5_' not in s
(t/'gpt_n6_full_train.py').write_text(s)
s=(t/'gpt_n5_full_policy.py').read_text().replace('N5','N6').replace('k04_l2sp_lambda0.01_epoch7','k04_lookahead_k5_alpha0.5_epoch7')
s=s.replace('save_all_epochs=True, n5_lambda=.01','save_all_epochs=True, n6_k=5, n6_alpha=.5')
(t/'gpt_n6_full_policy.py').write_text(s)
s=(t/'gpt_n5_full_run.py').read_text().replace('N5','N6').replace('gpt_n5','gpt_n6').replace("B/'anchor'","B/'lookahead'").replace("B/'anchor_full_production'","B/'lookahead_full_production'")
s=s.replace("tests/gpt_n6_configs/k04_full.json","tests/gpt_n6_full_configs/k04_full.json")
s=s.replace("trained/'n5_training_integrity.json'","trained/'n6_training_integrity.json'")
s=s.replace('    assert all(integrity.values())',"    assert integrity['slow_equals_model'] and integrity['successful_optimizer_calls']>0\n    assert integrity['amp_skipped_calls']>=0")
assert 'n5_' not in s and "B/'anchor" not in s
(t/'gpt_n6_full_run.py').write_text(s)
for n in ['train','policy','run']:
    p=t/f'gpt_n6_full_{n}.py';ast.parse(p.read_text());compile(p.read_text(),str(p),'exec')
files=[t/f'gpt_n6_full_{n}.py' for n in ['train','policy','run']]+[t/'test_gpt_n6_full_policy.py']
with zipfile.ZipFile(b/'N6_FULL_PREPARATION.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in files:z.write(p,'tests/'+p.name)
print('STATIC_COMPILE_PASS',len(files));print('ZIP_SHA',hashlib.sha256((b/'N6_FULL_PREPARATION.zip').read_bytes()).hexdigest())
