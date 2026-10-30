"""Use remaining allocated budget for predeclared paired replacements, no submission."""
import os, sys, time, json, subprocess
from pathlib import Path
from gpt_h_train import R, DEADLINE, guard

O=R/'results/gpt_20261030_h'

def evaluate():
    with (O/'evaluation_driver.log').open('a') as log:
        subprocess.run([sys.executable,'-u','tests/gpt_h_evaluate.py'],cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True)
    return json.load(open(O/'evaluation/summary.json'))

def main():
    assert os.environ.get('SLURM_JOB_ID')
    guard()
    for f in range(3):assert (O/f'baseline_fold{f}_complete.json').exists()
    protocol=json.load(open(R/'tests/gpt_h_configs/protocol.json'))
    evaluate()
    events=[]
    for member in protocol['weighted_priority']:
        guard()
        if not (O/f'patient05_{member}_complete.json').exists():
            baseline=[json.load(open(O/'baseline'/f'fold{f}'/member/'complete.json')) for f in range(3)]
            estimated_seconds=sum(r['minutes'] for r in baseline)*60*1.35+120
            remaining=DEADLINE-time.time()
            if remaining < estimated_seconds+180:
                events.append(dict(member=member,status='NOT_STARTED_INSUFFICIENT_TIME',estimated_seconds=estimated_seconds,remaining_seconds=remaining))
                break
            print('PAIRED_MEMBER_START',member,'estimated_minutes',estimated_seconds/60,flush=True)
            subprocess.run([sys.executable,'-u','tests/gpt_h_run.py','--phase','weighted','--member',member],cwd=R,check=True)
        report=evaluate()
        promising=[]
        for name,s in report['candidates'].items():
            if not name.startswith('patient05_'):continue
            # Computational triage only. These are NOT a calibrated online-success probability.
            if (s['mean_fold_delta']>=.003 and min(s['fold_deltas'])>0
                and s['bootstrap']['mean_fold_macro_ci95'][0]>0
                and s['equal_patient_pooled_delta']>=0):
                promising.append(dict(name=name,mean_fold_delta=s['mean_fold_delta']))
        events.append(dict(member=member,status='COMPLETE',promising_for_full_training=promising))
        (O/'followup_events.json').write_text(json.dumps(events,indent=2))
        if promising:
            (O/'FULL_TRAINING_REVIEW_READY.json').write_text(json.dumps(dict(candidates=promising,
                remaining_minutes=(DEADLINE-time.time())/60,
                required_next='Review full-ensemble OOF, train selected replacement(s) on all 30344 images, same-device full-fusion official-valid comparison; do not submit based on this flag'),indent=2))
            print('FULL_TRAINING_REVIEW_READY',promising,flush=True)
            return
    (O/'followup_events.json').write_text(json.dumps(events,indent=2))
    print('FOLLOWUP_FINISHED_NO_AUTOMATIC_SUBMISSION',json.dumps(events),flush=True)

if __name__=='__main__':main()
