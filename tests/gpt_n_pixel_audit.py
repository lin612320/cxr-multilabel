"""Train/official-valid exact pixel duplicates and label conflicts. No test reads."""
import csv,hashlib,json,os,sys,time
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from src.dataset import CXRCache,load_label_map
from gpt_n_runtime_audit import O,guard
from gpt_h_evaluate import sha
def main():
    assert os.environ.get('SLURM_JOB_ID');guard();out=O/'pixel_audit';out.mkdir();cache=CXRCache(Path.home()/'projects/cxr-cache/v1_320');data=Path.home()/'projects/cxr-data/extracted/cxr_first';labels={s:load_label_map(data/(s+'.csv')) for s in ['train','valid']};subjects={}
    for split in labels:
        with (data/(split+'.csv')).open(newline='') as f:
            for row in csv.DictReader(f):subjects[(split,row['Study_id'])]=row['Subject_id']
    foldmeta=np.load(R/'results/gpt_20261030_h/evaluation/full_fusion_oof.npz');folds=dict(zip(foldmeta['study_ids'],foldmeta['fold']));groups=defaultdict(list);constant=[];seen=Counter()
    for e in cache.entries:
        if e['split'] not in labels:continue
        guard();a=np.asarray(cache.images[e['i']]);assert a.shape==(320,320) and a.dtype==np.uint8;h=hashlib.sha256(a.tobytes()).hexdigest();split=e['split'];study=e['study'];seen[split]+=1;groups[h].append(dict(split=split,study=study,dicom=e.get('dicom'),image_index=e['i'],subject=subjects[(split,study)],fold=int(folds[study]) if split=='train' else None))
        if a.min()==a.max():constant.append(dict(split=split,study=study,image_index=e['i'],value=int(a[0,0])))
    assert dict(seen)=={'train':30344,'valid':1422},seen
    duplicate=[];conflict=[0]*10;duplicate_images=0;cross_subject=0;cross_fold=0;cross_split=0;within_study=0;affected=defaultdict(set)
    for digest,rows in groups.items():
        if len(rows)<2:continue
        first=cache.images[rows[0]['image_index']]
        assert all(np.array_equal(first,cache.images[r['image_index']]) for r in rows)
        studies={(r['split'],r['study']) for r in rows};subj={r['subject'] for r in rows};fs={r['fold'] for r in rows if r['split']=='train'};splits={r['split'] for r in rows};ys=np.stack([labels[s][sid] for s,sid in studies]);bad=(ys.min(0)!=ys.max(0)).astype(int)
        conflict=[a+int(b) for a,b in zip(conflict,bad)];duplicate_images+=len(rows);cross_subject+=len(subj)>1;cross_fold+=len(fs)>1;cross_split+=len(splits)>1;within_study+=len(rows)>len(studies)
        for r in rows:affected[r['split']].add(r['study'])
        duplicate.append(dict(pixel_sha256=digest,rows=rows,label_conflicts=(np.flatnonzero(bad)+1).tolist(),cross_patient=len(subj)>1,cross_train_fold=len(fs)>1,cross_train_valid=len(splits)>1))
    # Detailed anonymized identifiers remain on 107; only aggregate summary is committed.
    detail=out/'duplicate_details.json';detail.write_text(json.dumps(dict(duplicates=duplicate,constant_images=constant),indent=2))
    result=dict(images_read=dict(seen),test_images_read=0,duplicate_groups=len(duplicate),duplicate_images=duplicate_images,within_study_duplicate_groups=within_study,cross_patient_groups=cross_subject,cross_train_fold_groups=cross_fold,cross_train_valid_groups=cross_split,conflicting_groups_by_class=conflict,affected_studies={s:len(v) for s,v in affected.items()},constant_images_by_split=dict(Counter(r['split'] for r in constant)),detail_sha256=sha(detail),cache_index_sha256=sha(cache.dir/'index.json'),code_sha256=sha(Path(__file__)),job=os.environ['SLURM_JOB_ID'],candidate_created=False,policy='Audit only. No label correction, sample deletion, or candidate chosen from these diagnostics. No near-duplicate inference or test pixels read.')
    (out/'summary.json').write_text(json.dumps(result,indent=2));(out/'FINISHED.json').write_text(json.dumps(dict(summary_sha256=sha(out/'summary.json'))));print('N_PIXEL_AUDIT',json.dumps(result),flush=True)
if __name__=='__main__':main()
