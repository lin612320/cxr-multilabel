"""Run only this task's subprocess group, terminate by 22:45 Asia/Shanghai."""
import sys,os,time,signal,subprocess
from datetime import datetime
from pathlib import Path
DEADLINE=datetime.fromisoformat('2026-10-29T22:45:00+08:00').timestamp()
assert os.getenv('SLURM_JOB_ID'), 'Use sbatch'
script=Path(sys.argv[1]); assert script.parent==Path('tests') and script.name.startswith('gpt_')
seconds=DEADLINE-time.time()
if seconds<=0: raise SystemExit('Deadline reached; no new work started')
p=subprocess.Popen([sys.executable,'-u',str(script),*sys.argv[2:]],start_new_session=True)
try: rc=p.wait(timeout=seconds)
except subprocess.TimeoutExpired:
    print('COMPUTE_DEADLINE_REACHED',flush=True); os.killpg(p.pid,signal.SIGTERM)
    try: p.wait(timeout=10)
    except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL); p.wait()
    rc=124
raise SystemExit(rc)
