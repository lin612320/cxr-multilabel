"""Local archive/CSV/static-entry audit only; never imports Torch or runs inference."""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import re
import stat
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath

ROOT = Path('D:/Matchs/ncccu')
TABLE = ROOT / 'gpt_delivery_20261101_o/ops/perclass_w02.json'
TABLE_SHA = '7b8d66cb6bb9e477ae45a2d26d71f2f48e7b77d27bda5cb084789e7b1e8ff58a'
RUNTIME = {
    'predict.py':'6da3ef423c9027f38244de3540ac5cbaef727729a4813c857e77df2177b46b7f',
    'model.py':'9adfddabeed7a28b8c15b37f372a175b016b0dd3866c9962f53e0c02279a9b6c',
    'utils.py':'3d376f2e05760d8f79dc2e654ae82dcf2e41acd949adcb02fba18b66e218ae82',
    'cost.py':'006b059c798c5da6c57a42685d1ea9bb21126dd15203db31e8a845ed758426b8',
    'requirements.txt':'f7280eebdb6518b7827b50711d893b893af351f03db0703fdab9e232e54d990a',
}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    p.add_argument('expected_sha')
    p.add_argument('slug')
    a = p.parse_args()
    destination = a.archive.parent / a.slug
    assert not destination.exists(), 'Preserve an existing extraction/audit'
    assert sha(a.archive) == a.expected_sha
    assert sha(TABLE) == TABLE_SHA
    table = json.loads(TABLE.read_text(encoding='utf-8'))['per_class_members']
    with zipfile.ZipFile(a.archive) as z:
        entries = z.infolist()
        assert len(entries) == len({x.filename for x in entries}) == 22
        for x in entries:
            pp = PurePosixPath(x.filename)
            assert not pp.is_absolute() and '..' not in pp.parts and '\\' not in x.filename
            assert not x.is_dir() and not stat.S_ISLNK(x.external_attr >> 16)
        hashes = {}
        for item in entries:
            with z.open(item) as stream:
                hashes[item.filename] = hashlib.file_digest(stream, 'sha256').hexdigest()
        manifest = json.loads(z.read('candidate_manifest.json'))
        files = json.loads(z.read('FILES_SHA256.json'))
        cfg = json.loads(z.read('model/candidate.json'))
        assert manifest['candidate'] == manifest['candidate_id'] == cfg['candidate_id'] == a.slug
        assert manifest['status'] == 'VERIFIED_EXPLORATORY_CANDIDATE_ONLINE_UNTESTED'
        assert manifest['recommend'] is False and manifest['online_score'] is None
        assert files == manifest['files'] == manifest['provenance']['files']
        assert {x['path'] for x in files} | {'submission.csv','candidate_manifest.json','FILES_SHA256.json','README.txt'} == set(hashes)
        lengths = {x.filename:x.file_size for x in entries}
        for item in files:
            assert hashes[item['path']] == item['sha256'] and lengths[item['path']] == item['bytes']
        size = sum(x['bytes'] for x in files)
        unpacked = sum(x.file_size for x in entries)
        assert size == manifest['loaded_model_code_license_bytes'] <= 500000000
        assert unpacked <= 500000000
        model_bytes = sum(x.file_size for x in entries if x.filename.startswith('model/') and x.filename.endswith('.pth'))
        model_directory_bytes = sum(x.file_size for x in entries if x.filename.startswith('model/'))
        assert model_directory_bytes == manifest['latency']['total_model_file_bytes'] <= 500000000
        assert model_bytes == 420520058
        assert cfg['batch_size'] == 1 and cfg['fusion'] == 'probability'
        assert cfg['norm'] == {'mean':.492905,'std':.293502}
        names = [m['id'] for m in cfg['members']]
        assert len(names) == len(set(names)) == 7
        assert set(names) == {n for row in table.values() for n in row}
        expected_weights = [[1/len(table[f'c{i}']) if n in table[f'c{i}'] else 0. for n in names] for i in range(1,11)]
        assert cfg['weights'] == expected_weights
        for item in cfg['members']:
            assert item['kind'] == 'standard' and hashes['model/'+item['file']] == item['sha256']
            assert item['file'] == item['id']+'.pth'
        assert hashes['model/candidate.json'] == manifest['provenance']['config_sha256']
        data = z.read('submission.csv')
        assert hashes['submission.csv'] == manifest['csv']['sha256']
        assert len(data) == manifest['csv']['bytes']
        assert data.endswith(b'\r\n') and data.count(b'\n') == data.count(b'\r\n')
        reader = csv.DictReader(io.StringIO(data.decode('utf-8')))
        assert reader.fieldnames == ['Subject_id','Study_id','Predict_class','Probability']
        rows = list(reader)
        assert len(rows) == manifest['csv']['rows'] == 14140
        by_study, patients = defaultdict(list), set()
        keys = []
        for row in rows:
            assert row['Subject_id'] and row['Study_id']
            c = int(row['Predict_class']); assert 1 <= c <= 10 and row['Predict_class'] == str(c)
            v = row['Probability']; assert re.fullmatch(r'[01]\.\d{6}', v)
            assert math.isfinite(float(v)) and 0 <= float(v) <= 1
            by_study[row['Study_id']].append((row['Subject_id'],c))
            patients.add(row['Subject_id']); keys.append((row['Study_id'],c))
        assert keys == sorted(keys) and len(set(keys)) == 14140
        assert len(by_study) == manifest['csv']['studies'] == 1414
        assert all([c for _,c in v] == list(range(1,11)) and len({s for s,_ in v}) == 1 for v in by_study.values())
        rep = manifest['raw_reproduction']
        assert rep['sha256'] == hashes['submission.csv'] and rep['bytes'] == len(data)
        assert rep['byte_identical'] is True and rep['max_abs'] == 0 and rep['changed_values'] == 0
        assert (rep['images'],rep['studies'],rep['rows']) == (2218,1414,14140)
        assert rep['config_sha256'] == hashes['model/candidate.json'] and rep['T4_measured'] is False
        assert manifest['validation']['baseline_member_predictions_exact'] is True
        for report in [manifest['validation']['against_original_raw'],manifest['validation']['against_matched_packed_original']]:
            assert math.isclose(report['candidate_macro']-report['baseline_macro'],report['delta'],abs_tol=1e-14)
            assert math.isclose(sum(report['candidate_per_class'])/10,report['candidate_macro'],abs_tol=1e-14)
            assert len(report['bootstrap']['macro_ci95']) == 2 and report['bootstrap']['valid'] == 1000
        static = {}
        for name,digest in RUNTIME.items():
            assert hashes['code/'+name] == digest
            if name.endswith('.py'):
                src = z.read('code/'+name).decode('utf-8')
                tree = ast.parse(src, filename=name)
                static[name] = sorted(x.name for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)))
                assert not any(isinstance(n, ast.ImportFrom) and (n.module or '').split('.')[0] in {'src','tests'} for n in ast.walk(tree))
        predict = z.read('code/predict.py').decode()
        assert all(arg in predict for arg in ['--data-root','--model-dir','--out','--expected-csv'])
        assert "if __name__=='__main__': main()" in predict and 'pretrained=False' in predict
        assert all(x['kind']=='standard' for x in cfg['members']) # Optional absent dino/siglip modules are unreachable.
        report = dict(status='PASS_LOCAL_STATIC_ARCHIVE_AUDIT', reviewed=datetime.now().astimezone().isoformat(),
                      archive=str(a.archive), archive_sha256=a.expected_sha, archive_bytes=a.archive.stat().st_size,
                      manifest_sha256=hashes['candidate_manifest.json'], entries=22, zip_crc_read_all_passed=True,
                      every_archived_file_sha256=hashes, file_manifest_entries=len(files),
                      total_unpacked_bytes=unpacked, model_pth_bytes=model_bytes, model_directory_bytes=model_directory_bytes, code_model_license_bytes=size,
                      csv=dict(rows=14140,studies=1414,patients=len(patients),bytes=len(data),sha256=hashes['submission.csv'],
                               exact_six_decimals=True,finite_unit_interval=True,unique_study_class=True,canonical_row_order=True),
                      original_table_exact=True, runtime_code_sha_exact=True, static_entrypoints=static,
                      raw_reproduction_record=rep, raw_validation=manifest['validation']['against_original_raw'],
                      latency=manifest['latency'], local_GPU_or_inference_executed=False,
                      local_raw_image_reproduction_reexecuted=False,
                      limitations=['Metadata records remote raw reproduction; this local audit did not rerun GPU inference',
                                   'Archive has full models; extracted convenience directory deliberately omits models',
                                   'Original runtime is not the later CUDA Graph package; T4 remains unverified',
                                   'Predict --expected-csv itself tolerates up to 1.01e-6; release additionally required byte_identical and matching SHA'])
        destination.mkdir()
        for name in ('submission.csv','candidate_manifest.json','FILES_SHA256.json','README.txt','model/candidate.json'):
            target = destination/name
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as f: f.write(z.read(name))
        (destination/'LOCAL_STATIC_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        (destination/'LOCAL_STATIC_AUDIT_CN.txt').write_text(
            f'本地独立静态核验PASS：{a.slug}\n包SHA {a.expected_sha}\n'
            f'22文件完整解压读取/CRC与SHA通过；18个manifest记录逐项一致。7份模型pth总字节{model_bytes}；model目录含配置总字节{model_directory_bytes}；代码模型许可{size}；总解压{unpacked}，均低于500000000。\n'
            f'CSV1414study/14140行/{len(patients)}患者，固定6位小数、有限[0,1]、study/class唯一、类1..10齐全、原表/归一化/batch1保持。CSV SHA {hashes["submission.csv"]}\n'
            '包中远端独立原图复现记录为2218图、字节一致、changed_values0；本地仅审阅记录与对应SHA，没有重新GPU推理。\n'
            f'实际原图valid delta={report["raw_validation"]["delta"]}，eq={report["raw_validation"]["equal_patient_delta"]}，CI={report["raw_validation"]["bootstrap"]["macro_ci95"]}；不是线上增益证明。\n'
            f'原运行时5090均时{manifest["latency"]["mean_ms"]}ms；T4未证。当前不是graph派生包。\n'
            '小文件目录仅为CSV/证据便利提取，故意不解压模型；独立运行请完整解压ZIP。入口code/predict.py及本地model/utils依赖静态审阅通过，所有7成员standard，不需要可选dino/siglip模块。\n'
            'predict --expected-csv内部允许1.01e-6差异；本次release外层另行强制byte_identical=true与SHA一致，当前记录为零差异。\n',encoding='utf-8')
        print(json.dumps({k:report[k] for k in ['status','archive_sha256','manifest_sha256','total_unpacked_bytes','model_pth_bytes','code_model_license_bytes','csv']},ensure_ascii=True))
        print(str(destination/'LOCAL_STATIC_AUDIT.json'))


if __name__ == '__main__':
    main()
