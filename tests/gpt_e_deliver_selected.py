"""Predeclared selection and only two deployment exports; never fit to test data."""
import os,sys,json,subprocess
from pathlib import Path
from datetime import datetime
R=Path(__file__).resolve().parents[1]; O=R/'results/gpt_20261030_e'
assert os.getenv('SLURM_JOB_ID')
report=json.load(open(O/'sam_comparison.json')); comparison=report['bootstrap']['eff_sam_minus_eff_dino']
use_sam=all(x>0 for x in comparison['fold_deltas']) and comparison['macro_ci95'][0]>0
variant='sam' if use_sam else 'dino'
decision=dict(selected_variant=variant,rule='Use SAM only if all three paired fold deltas over initial DINO are positive AND 500-patient-bootstrap macro CI lower bound >0. Otherwise retain initial five-epoch DINO. Official valid is reported, not a selection gate.',comparison=comparison,selected_at=datetime.now().astimezone().isoformat(),job=os.environ['SLURM_JOB_ID'],caveat='Exploratory architecture/recipe selection; no old seven-member OOF and no online score. IDs15/16 are two integration forms, not independent evidence of online improvement.')
(O/'selected_recipe.json').write_text(json.dumps(decision,indent=2)); print('SELECTED_RECIPE',json.dumps(decision),flush=True)
for name in ['test_gate_1124a.py','test_label_caliber.py','test_submit_perclass.py']:
    p=subprocess.run([sys.executable,str(R/'tests'/name)],cwd=R,text=True,capture_output=True); (O/'logs'/('preexport_'+name+'.log')).write_text(p.stdout+p.stderr); assert p.returncode==0 and '[OK]' in p.stdout+p.stderr,p.stdout+p.stderr
for candidate,form in [(15,'eff_'+variant),(16,'integrate_'+variant)]:
    subprocess.run([sys.executable,str(R/'tests/gpt_e_export.py'),'--form',form,'--candidate-id',str(candidate)],cwd=R,check=True)
print('BOTH_SELECTED_DELIVERIES_VERIFIED',flush=True)
