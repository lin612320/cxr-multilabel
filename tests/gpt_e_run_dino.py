import subprocess,sys,os
assert os.getenv('SLURM_JOB_ID')
for stage,folds in [('oof','0'),('full','0'),('oof','1,2')]:
    subprocess.check_call([sys.executable,'-u','tests/gpt_e_dino.py','--stage',stage,'--folds',folds,'--epochs','5'])
