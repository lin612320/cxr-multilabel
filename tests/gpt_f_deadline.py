import os,sys,time,signal,subprocess
from pathlib import Path
from datetime import datetime
assert os.getenv('SLURM_JOB_ID')
script=Path(sys.argv[1]);assert script.parent==Path('tests') and script.name.startswith('gpt_f_')
seconds=datetime.fromisoformat('2026-10-30T17:35:00+08:00').timestamp()-time.time()
if seconds<=0: raise SystemExit('Deadline reached')
p=subprocess.Popen([sys.executable,'-u',str(script),*sys.argv[2:]],start_new_session=True)
try: rc=p.wait(timeout=seconds)
except subprocess.TimeoutExpired:
    os.killpg(p.pid,signal.SIGTERM)
    try:p.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    rc=124
raise SystemExit(rc)
