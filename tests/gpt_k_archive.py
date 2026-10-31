"""Archive completed Round K evidence. No training, evaluation, or submission."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

R = Path(__file__).resolve().parents[1]
O = R / 'results/gpt_20261031_k'
H = R / 'results/gpt_20261030_h'
PROTECTED = {
    'src/train.py': '62df035432d29ceaf32088f69525eb66abfe382d9c4651f15c105469f41aca29',
    'ops/perclass_w02.json': '7b8d66cb6bb9e477ae45a2d26d71f2f48e7b77d27bda5cb084789e7b1e8ff58a',
    'submit/code/utils.py': '3d376f2e05760d8f79dc2e654ae82dcf2e41acd949adcb02fba18b66e218ae82',
    'experiments/batch_20261019_a/l2_paths.env': '673fdff64ae2f4ae62033a5b7d027d450fb079964e2928171e5a9b85e3282a15',
}

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def run(*args):
    return subprocess.check_output(args, cwd=R, text=True).strip()

def prepare():
    summary = json.loads((O/'evaluation/summary.json').read_text())
    names = ['llrd_replace_w02', 'llrd_replace_k04', 'llrd_cumulative_w02_k04']
    assert set(summary['candidates']) == {'baseline', *names}
    assert summary['baseline_exact_match'] and not summary['promising_for_full_training']
    assert not (O/'FULL_TRAINING_REVIEW_READY.json').exists()
    baseline = summary['candidates']['baseline']
    assert baseline['mean_fold_macro'] == 0.8047248188719781
    results = {n: summary['candidates'][n] for n in names}
    assert all(v['mean_fold_delta'] < 0 and max(v['fold_deltas']) < 0 for v in results.values())
    audits = []
    for short in ['w02', 'k04']:
        assert len(json.loads((O/f'{short}_complete.json').read_text())) == 3
        for f in range(3):
            d = O/f'llrd/fold{f}/{short}'
            rec = json.loads((d/'complete.json').read_text())
            control = json.loads((H/f'baseline/fold{f}/{short}/complete.json').read_text())
            cfg = R/f'tests/gpt_k_configs/{short}_f{f}.json'
            assert sha(cfg) == rec['config_sha256']
            assert sha(d/'heldout.npz') == rec['prediction_sha256']
            assert all(rec[k] == control[k] for k in ['initial_state_sha256','order_sha256','train_images'])
            integrity = json.loads((d/'k_training_integrity.json').read_text())
            assert len(integrity) == 3 and all(integrity.values())
            audits.append(dict(member=short, fold=f, status='PASS', complete=rec, integrity=integrity))
    queue = run('squeue','-u','pb24010438','-h','-o','%i %T %M %C %b %N')
    assert not queue, 'Queue not empty; do not claim cleanup'
    status = (O/'SLURM_FINAL_122814.txt').read_text()
    assert 'JobState=COMPLETED' in status and 'ExitCode=0:0' in status
    actual = {p: sha(R/p) for p in PROTECTED}
    assert actual == PROTECTED
    report = dict(at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        status='COMPLETE_HOLD', decision='All three fixed full-fusion comparisons negative in every fold. No submission recommended.',
        target_78_achieved=False, online_best_last_known=77.71, last_known_candidate17=77.37,
        baseline=baseline, results=results, audits=audits, protected_sha256=actual, queue=queue,
        training_jobs=[122814], regression_job=122811, fold_models=6, production_models=0,
        candidate_csvs=0, submission_attempts=0, tests='Original57 + H4 + new K4 PASS',
        code_commit_before_archive=run('git','rev-parse','HEAD'))
    (O/'FINAL_REVIEW.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    lines = [
        'Round K 最终交接｜2026-10-31｜结论：没有提分，不建议提交，突破78未实现。',
        '三折患者隔离、完整七成员、原逐类表；仅替换指定成员。18513 studies / 11055 patients。',
        '现77.71方案的患者隔离重训基线 mean-fold macro-AUC=0.8047248188719781；不是线上77.71，也不是官方valid0.821252588854024。',
        '', '完整融合结果：']
    for n,v in results.items():
        lines += [f"{n}: AUC={v['mean_fold_macro']:.12f}; delta={v['mean_fold_delta']:+.12f}",
            f"  各折delta={v['fold_deltas']}",
            f"  患者配对bootstrap500次95%区间={v['bootstrap']['mean_fold_macro_ci95']}; 患者均权delta={v['equal_patient_pooled_delta']:+.12f}",
            f"  c1 delta={v['mean_fold_per_class_delta'][0]:+.12f}; c8 delta={v['mean_fold_per_class_delta'][7]:+.12f}"]
    lines += ['', '三个方案均三折全负。w02及同时替换的区间全负；k04区间跨零，不能说统计上已确定变差，但没有支持提分的证据。弱类局部变化不能替代macro结果。',
        '固定0.8逐层LR衰减；w02从与H相同初始化训练至第6轮（10轮原schedule），k04至第7轮（25轮原schedule），不是训练完25轮。全部参数从第一步训练，末级骨干与头LR不变。没有扫描衰减值或事后挑选epoch/类别。',
        '6个fold配置SHA、预测SHA、初始化、数据顺序、训练图数和训练完整性审计均通过。原H融合逐元素一致。原57项/H4项/新K4项测试通过。',
        '作业122814正常完成，GPU1/CPU4/mem16G，节点anode04；结束核查用户队列为空。回归作业122811通过。没有新生产模型，没有候选CSV，没有消耗比赛提交。',
        '本固定预算下LLRD训练损失高于H控制，提示拟合不足；这不证明所有LLRD训练都无效，也不构成继续盲扫参数或追加轮次的依据。k04的scheduler/AMP提示在H控制也存在，未改变原训练日程。',
        '本地差值不换算线上分数。三折已被多轮研究复用，bootstrap区间为探索性，未校正多重比较。',
        '原77.71表、src/train.py、submit/code/utils.py及他人l2_paths.env均保持原SHA。q01/q02未参与。',
        '本轮没有进入全30344图生产复核，因此没有新的官方valid融合值、部署字节或延迟结论。原模型500MB/100ms限制风险没有因此解除。',
        '论文和官方ConvNeXt实现仅提供假设，本项目实测不支持本次固定配方。来源：https://arxiv.org/abs/2210.12843 ; https://github.com/facebookresearch/ConvNeXt/blob/main/optim_factory.py',
        '复核入口：results/gpt_20261031_k/FINAL_REVIEW.json、evaluation/summary.json、evaluation/full_fusion_oof.npz；原始heldout/val_pred、审计、源码及H参考包在本压缩包。模型checkpoint保留在107 llrd/fold*/成员/，未放入小交接包。',
        '仓库/home/scc/pb24010438/projects/cxr-multilabel，分支results/gpt-20261029-a；GIT_SOURCE_COMMIT.txt记本包源码提交。禁止覆盖已完成结果/重新提交122814。',
        '后续必须由新的合理假设驱动，不把本轮负结果包装成待试提交件；比赛由队长处理。']
    (O/'ROUND_K_HANDOVER_FINAL_CN.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'status':report['status'],'deltas':{k:v['mean_fold_delta'] for k,v in results.items()},'audits':len(audits)}))

def archive():
    report=json.loads((O/'FINAL_REVIEW.json').read_text())
    assert report['status']=='COMPLETE_HOLD'
    assert not run('squeue','-u','pb24010438','-h','-o','%i')
    paths={}
    for p in O.rglob('*'):
        if p.is_file() and p.suffix in ('.json','.txt','.log','.npz','.jsonl') and p.name!='ARCHIVE_RECEIPT.json':
            paths[p.relative_to(R).as_posix()]=p
    for pattern in ['gpt_k*.py','test_gpt_k*.py','gpt_k_configs/*.json','gpt_h*.py','test_gpt_h*.py','gpt_h_configs/*.json','gpt_oof3_20261029.json','gpt_oof_fold*_20261029.json']:
        for p in (R/'tests').glob(pattern):
            if p.is_file():
                rel=p.relative_to(R).as_posix();run('git','ls-files','--error-unmatch',rel);paths[rel]=p
    for p in list((R/'src').glob('*.py'))+[R/'ops/perclass_w02.json']:
        rel=p.relative_to(R).as_posix();run('git','ls-files','--error-unmatch',rel);paths[rel]=p
    hzip=H/'ROUND_H_HANDOVER_20261030_FINAL.zip'
    assert sha(hzip)=='ed6542f468bd0e6e3c228dbd9bfc330aa6081f4c20b0cbc7cac2c7e1390626a3'
    paths['reference/'+hzip.name]=hzip
    raw=list((H/'baseline').glob('*/*/val_pred.npz'));assert len(raw)==21
    for p in raw:paths[p.relative_to(R).as_posix()]=p
    head=run('git','rev-parse','HEAD')
    data={name:p.read_bytes() for name,p in sorted(paths.items())}
    data['GIT_SOURCE_COMMIT.txt']=(head+'\nbranch results/gpt-20261029-a\n').encode()
    data['README_先读我.txt']=(O/'ROUND_K_HANDOVER_FINAL_CN.txt').read_bytes()
    manifest={name:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for name,b in data.items()}
    data['MANIFEST_SHA256.json']=json.dumps(manifest,ensure_ascii=False,indent=2).encode()
    target=O/'ROUND_K_HANDOVER_20261031_FINAL.zip'
    assert not target.exists(), 'Preserve existing archive'
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,b in data.items():z.writestr(name,b)
    with zipfile.ZipFile(target) as z:assert z.testzip() is None
    receipt=dict(source_commit=head,branch='results/gpt-20261029-a',archive=target.name,
        bytes=target.stat().st_size,sha256=sha(target),entries=len(data),manifest_files=len(manifest),status='COMPLETE_HOLD')
    (O/'ARCHIVE_RECEIPT.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','archive']);args=parser.parse_args()
    prepare() if args.mode=='prepare' else archive()
