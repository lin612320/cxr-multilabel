"""Independent, SHA-bound Round Q export/raw validation/two-candidate delivery.

All phases run inside a single authorized Slurm allocation. No training, fitting,
test-label access, network use, or competition submission is performed here.
Do not point --output at an existing incomplete attempt.
"""
import argparse
import csv
import gc
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

from gpt_q_delivery_policy import (
    RUNTIME_SHA256, TABLE_SHA256, W02_PACKED_SHA256, check_csv, check_plan, check_selected_source,
    check_review, inside, replacements, require_hash, sha, weights,
)

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
DEADLINE = 0.0


def guard(reserve_seconds=0):
    assert time.time() + reserve_seconds < DEADLINE, 'Round Q compute guard reached'


def save(path, value):
    path = Path(path)
    assert not path.exists(), f'Refusing overwrite: {path}'
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def full_screen_sources(plan):
    summary_path = inside(R, plan['full_screen_summary'])
    manifest_path = inside(R, plan['full_screen_source_manifest'])
    require_hash(summary_path, plan['full_screen_summary_sha256'])
    require_hash(manifest_path, plan['full_screen_source_manifest_sha256'])
    summary, manifest = load(summary_path), load(manifest_path)
    assert summary['source_manifest_sha256'] == plan['full_screen_source_manifest_sha256']
    assert summary['status'] == 'COMPLETE'
    finished_path = summary_path.parent / 'FINISHED.json'
    finished = load(finished_path)
    assert finished['status'] == 'COMPLETE' and finished['summary_sha256'] == sha(summary_path)
    assert finished['job'] == summary['job']
    for path, expected in manifest.items():
        require_hash(inside(R, path), expected)
    for source in summary['baseline_sources']:
        require_hash(inside(R, source['checkpoint']), source['sha256'])
    return summary, manifest


def relative(path):
    return str(Path(path).resolve().relative_to(R))


def files_record(root):
    return [dict(path=str(p.relative_to(root)), bytes=p.stat().st_size, sha256=sha(p))
            for name in ('code', 'model', 'licenses') for p in sorted((root / name).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts]


def runtime(root):
    sys.path.insert(0, str(root / 'code'))
    spec = importlib.util.spec_from_file_location('gpt_q_portable_predict', root / 'code/predict.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for name in ('model', 'utils'):
        assert Path(sys.modules[name].__file__).resolve().parent == (root / 'code').resolve()
    return module


def quantize(state):
    import torch
    out, scales = {}, {}
    for key, value in state.items():
        if value.is_floating_point() and value.ndim >= 2:
            scale = value.float().flatten(1).abs().amax(1).clamp_min(1e-12) / 127
            out[key] = (value.float() / scale.reshape([len(scale)] + [1] * (value.ndim - 1))).round().clamp(-127, 127).to(torch.int8)
            scales[key] = scale
        else:
            out[key] = value.clone()
    return out, scales


def export_member(impl, source, destination, baseline_compact, quantized):
    import torch
    guard()
    ck = torch.load(source, map_location='cpu', weights_only=False)
    old = torch.load(baseline_compact, map_location='cpu', weights_only=False)
    arch = ck.get('model_name') or ck.get('config', {}).get('model')
    assert arch == old['model_name'], (arch, old['model_name'])
    assert int(ck.get('size', 320)) == 320
    net = impl.build_model(arch, 10, pretrained=False, size=320)
    net.load_state_dict(ck['model'], strict=True)
    assert all(torch.isfinite(v).all().item() for v in net.state_dict().values() if v.is_floating_point())
    if quantized:
        state, scales = quantize(net.state_dict())
        output = dict(model=state, model_name=arch, size=320, quant_scales=scales,
                      source_sha256=sha(source), epoch=ck.get('epoch'))
        precision = 'rowwise int8 storage; float dequantization; no activation quantization'
    else:
        half_keys = set()
        for name, module in net.named_modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                for key, _ in module.named_parameters(recurse=False):
                    half_keys.add(f'{name}.{key}' if name else key)
        state = {k: v.half() if k in half_keys and v.is_floating_point() else v
                 for k, v in net.state_dict().items()}
        output = dict(model=state, model_name=arch, size=320,
                      source_sha256=sha(source), epoch=ck.get('epoch'))
        precision = 'Conv2d/Linear parameters FP16; other parameters and buffers unchanged'
    assert not destination.exists()
    torch.save(output, destination)
    result = dict(source=relative(source), source_sha256=sha(source), exported_sha256=sha(destination),
                  bytes=destination.stat().st_size, stored_precision=precision, model_name=arch,
                  epoch=ck.get('epoch'))
    del ck, old, net, state, output
    gc.collect()
    return result


def prepare(plan_path, out):
    import torch
    guard()
    plan = load(plan_path)
    table_path = inside(R, plan['table'])
    require_hash(table_path, TABLE_SHA256)
    table = load(table_path)['per_class_members']
    names = check_plan(plan, table)
    full_summary, full_manifest = full_screen_sources(plan)
    assert out.is_relative_to(R / 'results/gpt_20261101_q') and out != R / 'results/gpt_20261101_q'
    assert not out.exists(), 'Preserve old attempt; choose a new output directory after diagnosis'
    source_runtime = inside(R, plan['runtime_source'])
    for name, digest in RUNTIME_SHA256.items():
        require_hash(source_runtime / 'code' / name, digest)
    assert (source_runtime / 'licenses').is_dir()
    audit_path = inside(R, plan['compact_audit'])
    require_hash(audit_path, plan['compact_audit_sha256'])
    audit = load(audit_path)
    pool = inside(R, plan['compact_pool'])
    reference = inside(R, plan['raw_valid_reference'])
    require_hash(reference, plan['raw_valid_reference_sha256'])
    old_cfg = load(source_runtime / 'model/candidate.json')
    old_items = {x['id']: x for x in old_cfg['members']}
    assert sorted(old_items) == names
    for n in names:
        require_hash(pool / (n + '.pth'), audit['models'][n]['exported_sha256'])
        expected = W02_PACKED_SHA256 if n.startswith('w02_') else audit['models'][n]['exported_sha256']
        assert old_items[n]['sha256'] == expected
        require_hash(source_runtime / 'model' / old_items[n]['file'], old_items[n]['sha256'])
    out.mkdir(parents=True)
    save(out / 'frozen_plan.json', plan)
    evidence = out / 'source_evidence'
    evidence.mkdir()
    shutil.copy2(inside(R, plan['full_screen_summary']), evidence / 'full_screen_summary.json')
    shutil.copy2(inside(R, plan['full_screen_source_manifest']), evidence / 'full_screen_source_manifest.json')
    records, quantization_diagnostics = {}, {}
    for candidate in plan['candidates']:
        guard()
        root = out / candidate['slug']
        (root / 'model').mkdir(parents=True)
        shutil.copytree(source_runtime / 'code', root / 'code', ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(source_runtime / 'licenses', root / 'licenses')
        impl = runtime(root) if not records else impl
        changed = replacements(candidate, names)
        provenance = {}
        for n in names:
            dest = root / 'model' / (n + '.pth')
            if n in changed:
                spec = changed[n]
                source, complete = inside(R, spec['checkpoint']), inside(R, spec['complete_json'])
                require_hash(source, spec['checkpoint_sha256'])
                require_hash(complete, spec['complete_sha256'])
                rec = load(complete)
                config_relative = 'tests/gpt_q_configs/' + spec['training_key'] + '.json'
                config_path = inside(R, config_relative)
                require_hash(config_path, rec['config_sha256'])
                training = check_selected_source(rec, spec, n, full_summary, full_manifest,
                                                 load(config_path), config_relative)
                assert inside(R, rec['checkpoint']) == source
                shutil.copy2(complete, evidence / (candidate['slug'] + '_' + n.split('_')[0] + '_complete.json'))
                provenance[n] = export_member(impl, source, dest, pool / (n + '.pth'), n.startswith('w02_'))
                provenance[n].update(complete=relative(complete), complete_sha256=spec['complete_sha256'], training_audit=training)
                provenance[n].update(training_key=spec['training_key'], config=config_relative,
                                     config_sha256=rec['config_sha256'],
                                     full_screen_summary_sha256=plan['full_screen_summary_sha256'],
                                     full_screen_source_manifest_sha256=plan['full_screen_source_manifest_sha256'])
                if n.startswith('w02_'):
                    # Diagnostic only: same new full-training source, compact FP16
                    # reference to isolate storage quantization from the recipe.
                    diagnostic_dir = out / 'quantization_diagnostics' / candidate['slug']
                    diagnostic_dir.mkdir(parents=True)
                    diagnostic_path = diagnostic_dir / (n + '.pth')
                    diagnostic = export_member(impl, source, diagnostic_path, pool / (n + '.pth'), False)
                    quantization_diagnostics[candidate['slug']] = dict(
                        member=n, path=relative(diagnostic_path), sha256=sha(diagnostic_path),
                        export=diagnostic, deployment_file=False,
                        purpose='Same new w02 FP16 compact reference; isolate int8 storage effect')
            else:
                item = old_items[n]
                source = source_runtime / 'model' / item['file']
                shutil.copy2(source, dest)
                provenance[n] = dict(source=relative(source), source_sha256=item['sha256'],
                                     exported_sha256=sha(dest), bytes=dest.stat().st_size,
                                     reused_unchanged=True, original_provenance=audit['models'][n])
        cfg = dict(candidate_id=candidate['candidate_id'], form=candidate['slug'], batch_size=1,
                   fusion='probability', norm=plan['norm'],
                   members=[dict(id=n, file=n + '.pth', kind='standard', sha256=sha(root / 'model' / (n + '.pth'))) for n in names],
                   weights=weights(table, names), frozen_before_test=True,
                   original_table_sha256=TABLE_SHA256, rationale=candidate['rationale'],
                   evidence_status=candidate['evidence_status'])
        save(root / 'model/candidate.json', cfg)
        file_list = files_record(root)
        size = sum(x['bytes'] for x in file_list)
        assert size <= 500000000, (candidate['slug'], size)
        records[candidate['slug']] = dict(config_sha256=sha(root / 'model/candidate.json'), provenance=provenance,
                                          files=file_list, loaded_model_code_license_bytes=size)
        save(root / 'export.json', records[candidate['slug']])
    helpers = [Path(__file__), Path(__file__).with_name('gpt_q_delivery_policy.py'),
               R / 'tests/gpt_m_valid_metrics.py', R / 'tests/gpt_h_evaluate.py', R / 'src/dataset.py']
    save(out / 'PREPARED.json', dict(plan_sha256=sha(plan_path), frozen_plan_sha256=sha(out / 'frozen_plan.json'),
                                    table_sha256=TABLE_SHA256, candidates=records, created=datetime.now().astimezone().isoformat(),
                                    quantization_diagnostics=quantization_diagnostics,
                                    job=os.environ['SLURM_JOB_ID'], helper_sha256={relative(p): sha(p) for p in helpers}))
    torch.cuda.empty_cache()
    print('Q_DELIVERY_PREPARED', str(out), flush=True)


def verify_prepared(plan_path, out):
    record = load(out / 'PREPARED.json')
    require_hash(plan_path, record['plan_sha256'])
    require_hash(out / 'frozen_plan.json', record['frozen_plan_sha256'])
    plan = load(plan_path)
    require_hash(inside(R, plan['table']), TABLE_SHA256)
    require_hash(inside(R, plan['compact_audit']), plan['compact_audit_sha256'])
    require_hash(inside(R, plan['raw_valid_reference']), plan['raw_valid_reference_sha256'])
    full_summary, full_manifest = full_screen_sources(plan)
    for candidate in plan['candidates']:
        names = [item['id'] for item in load(out / candidate['slug'] / 'model/candidate.json')['members']]
        for n, spec in replacements(candidate, names).items():
            require_hash(inside(R, spec['checkpoint']), spec['checkpoint_sha256'])
            require_hash(inside(R, spec['complete_json']), spec['complete_sha256'])
            rec = load(inside(R, spec['complete_json']))
            config_relative = 'tests/gpt_q_configs/' + spec['training_key'] + '.json'
            require_hash(inside(R, config_relative), rec['config_sha256'])
            check_selected_source(rec, spec, n, full_summary, full_manifest,
                                  load(inside(R, config_relative)), config_relative)
    for path, digest in record['helper_sha256'].items():
        require_hash(inside(R, path), digest)
    for slug, report in record['candidates'].items():
        for item in report['files']:
            require_hash(out / slug / item['path'], item['sha256'])
    for diagnostic in record['quantization_diagnostics'].values():
        assert diagnostic['deployment_file'] is False
        require_hash(inside(R, diagnostic['path']), diagnostic['sha256'])
    return plan, record


def raw_set(impl, data_root, split):
    import numpy as np
    data = Path(data_root) / 'cxr_first'
    rows = impl.read_meta_csv(data / (split + '.csv'))
    index = impl.index_images(data / split)
    by, subjects = {}, {}
    for row in rows:
        s, d, p = row['Study_id'], row['Dicom_id'], row['Subject_id']
        assert d in index and (s not in subjects or subjects[s] == p)
        subjects[s] = p
        by.setdefault(s, []).append(d)
    ids, paths, si = sorted(by), [], []
    for i, s in enumerate(ids):
        assert len(by[s]) == len(set(by[s]))
        paths.extend(index[d] for d in sorted(by[s]))
        si.extend([i] * len(by[s]))
    gray = np.empty((len(paths), 320, 320), dtype=np.uint8)
    for i, path in enumerate(paths):
        guard()
        gray[i] = impl.preprocess(path)
    return ids, np.asarray([subjects[s] for s in ids]), gray, np.asarray(si)


def infer_unique(impl, entries, cfg, gray, si, n, output):
    import numpy as np
    import torch
    output.mkdir()
    result = {}
    for model_path, item in entries:
        guard()
        digest = item['sha256']
        if digest in result:
            continue
        assert model_path.name == item['file']
        require_hash(model_path, digest)
        net = impl.load_member(model_path.parent, item)
        chunks = []
        with torch.no_grad():
            for i in range(len(gray)):
                guard()
                chunks.append(impl.infer_shared([net], gray[i:i + 1], cfg)[0])
        pred = impl.agg_study_mean(np.concatenate(chunks), si, n).astype(np.float32).astype(float)
        assert pred.shape == (n, 10) and np.isfinite(pred).all()
        np.savez_compressed(output / (digest + '.npz'), probs=pred)
        result[digest] = pred
        del net, chunks
        gc.collect()
        torch.cuda.empty_cache()
        print('Q_RAW_MEMBER_DONE', item['id'], digest, flush=True)
    return result


def valid(plan_path, out, data_root):
    import numpy as np
    import torch
    from src.dataset import load_label_map
    from gpt_m_valid_metrics import evaluate
    guard()
    plan, prepared = verify_prepared(plan_path, out)
    evaluation = out / 'evaluation'
    assert not evaluation.exists()
    evaluation.mkdir()
    slugs = [x['slug'] for x in plan['candidates']]
    impl = runtime(out / slugs[0])
    cfgs = {s: load(out / s / 'model/candidate.json') for s in slugs}
    names = [x['id'] for x in cfgs[slugs[0]]['members']]
    pool = inside(R, plan['compact_pool'])
    audit = load(inside(R, plan['compact_audit']))
    baseline_items = [dict(id=n, file=n + '.pth', kind='standard', sha256=audit['models'][n]['exported_sha256']) for n in names]
    entries = [(pool / m['file'], m) for m in baseline_items]
    for s in slugs:
        entries.extend((out / s / 'model' / m['file'], m) for m in cfgs[s]['members'])
    for diagnostic in prepared['quantization_diagnostics'].values():
        path = inside(R, diagnostic['path'])
        entries.append((path, dict(id=diagnostic['member'], file=path.name,
                                   kind='standard', sha256=diagnostic['sha256'])))
    # Include the old quantized w02 for a matched packaging baseline even if both candidates replace it.
    old_root = inside(R, plan['runtime_source'])
    old_cfg = load(old_root / 'model/candidate.json')
    old_items = {x['id']: x for x in old_cfg['members']}
    entries.extend((old_root / 'model' / old_items[n]['file'], old_items[n]) for n in names)
    ids, groups, gray, si = raw_set(impl, data_root, 'valid')
    assert len(ids) == 859 and len(gray) == 1422 and len(set(groups)) == 228
    labels = load_label_map(Path(data_root) / 'cxr_first/valid.csv')
    assert set(labels) == set(ids)
    y = np.stack([labels[s] for s in ids])
    predictions = infer_unique(impl, entries, cfgs[slugs[0]], gray, si, len(ids), evaluation / 'member_predictions')
    reference_path = inside(R, plan['raw_valid_reference'])
    require_hash(reference_path, plan['raw_valid_reference_sha256'])
    reference = np.load(reference_path, allow_pickle=False)
    assert np.array_equal(reference['study_ids'], ids) and np.array_equal(reference['groups'], groups)
    assert np.array_equal(reference['y'], y)
    original = [predictions[m['sha256']] for m in baseline_items]
    deployed = [predictions[old_items[n]['sha256']] for n in names]
    for n, p, q in zip(names, original, deployed):
        np.testing.assert_array_equal(p, reference['original_' + n], err_msg=n)
        np.testing.assert_array_equal(q, reference['quant_' + n], err_msg=n)
    base = impl.fuse(original, cfgs[slugs[0]])
    packed_base = impl.fuse(deployed, cfgs[slugs[0]])
    reports = {}
    for slug in slugs:
        cfg = cfgs[slug]
        candidate = impl.fuse([predictions[m['sha256']] for m in cfg['members']], cfg)
        report = dict(against_original_raw=evaluate(y, base, candidate, groups),
                      against_matched_packed_original=evaluate(y, packed_base, candidate, groups),
                      csv_created=False, status='EXPLORATORY_REVIEW_REQUIRED', recommend=False,
                      baseline_member_predictions_exact=True, T4_measured=False,
                      device=torch.cuda.get_device_name(), export_sha256=sha(out / slug / 'export.json'))
        diagnostic = prepared['quantization_diagnostics'].get(slug)
        if diagnostic:
            member = diagnostic['member']
            unquantized_parts = [predictions[diagnostic['sha256']] if m['id'] == member
                                 else predictions[m['sha256']] for m in cfg['members']]
            unquantized_candidate = impl.fuse(unquantized_parts, cfg)
            quantized_member = next(m for m in cfg['members'] if m['id'] == member)
            quantized_pred = predictions[quantized_member['sha256']]
            unquantized_pred = predictions[diagnostic['sha256']]
            report['new_w02_storage_quantization'] = dict(
                complete_fusion=evaluate(y, unquantized_candidate, candidate, groups),
                full_fusion_max_abs=float(np.max(np.abs(candidate - unquantized_candidate))),
                member_study_max_abs=float(np.max(np.abs(quantized_pred - unquantized_pred))),
                member_study_mean_abs=float(np.mean(np.abs(quantized_pred - unquantized_pred))),
                unquantized_candidate_against_original=evaluate(y, base, unquantized_candidate, groups),
                diagnostic_export=diagnostic, deployment_model_count=7,
                note='Diagnostic FP16 w02 is outside both deployment packages; same training source, other members and fusion unchanged')
            np.savez_compressed(out / slug / 'raw_valid_quantization.npz', study_ids=ids, groups=groups, y=y,
                                quantized_candidate=candidate, unquantized_candidate=unquantized_candidate,
                                quantized_member=quantized_pred, unquantized_member=unquantized_pred)
        reports[slug] = report
        save(out / slug / 'raw_validation.json', report)
        np.savez_compressed(out / slug / 'raw_valid.npz', study_ids=ids, groups=groups, y=y,
                            original=base, packed_original=packed_base, candidate=candidate)
        print('Q_RAW_COMPLETE_FUSION', slug, report['against_original_raw']['delta'], flush=True)
    summary = dict(plan_sha256=sha(plan_path), prepared_sha256=sha(out / 'PREPARED.json'),
                   raw_reference_sha256=sha(reference_path), baseline_member_predictions_exact=True,
                   original_vs_packed=evaluate(y, base, packed_base, groups), candidates=reports,
                   job=os.environ['SLURM_JOB_ID'], completed=datetime.now().astimezone().isoformat(),
                   no_test_access=True, no_csv=True, recommend=False,
                   caveat='Repeated OOF and official valid exploration does not prove an online gain.')
    save(evaluation / 'VALIDATION_COMPLETE.json', summary)
    print('Q_RAW_VALIDATION_COMPLETE', sha(evaluation / 'VALIDATION_COMPLETE.json'), flush=True)


def run_child(args, log):
    guard(30)
    with log.open('x', encoding='utf-8') as f:
        subprocess.run(args, cwd=R, stdout=f, stderr=subprocess.STDOUT, text=True,
                       timeout=max(1, DEADLINE - time.time() - 5), check=True)


def release(plan_path, out, data_root, review_path):
    import numpy as np
    import torch
    guard(60)
    plan, prepared = verify_prepared(plan_path, out)
    validation_path = out / 'evaluation/VALIDATION_COMPLETE.json'
    slugs = [x['slug'] for x in plan['candidates']]
    review = load(review_path)
    check_review(review, sha(plan_path), sha(validation_path), slugs)
    assert load(validation_path)['baseline_member_predictions_exact'] is True
    assert not (out / 'test_predictions').exists()
    assert all(not (out / s / 'submission.csv').exists() for s in slugs)
    impl = runtime(out / slugs[0])
    cfgs = {s: load(out / s / 'model/candidate.json') for s in slugs}
    ids, groups, gray, si = raw_set(impl, data_root, 'test')
    assert len(ids) == 1414 and len(gray) == 2218
    entries = [(out / s / 'model' / m['file'], m) for s in slugs for m in cfgs[s]['members']]
    predictions = infer_unique(impl, entries, cfgs[slugs[0]], gray, si, len(ids), out / 'test_predictions')
    deliveries = []
    for slug in slugs:
        guard()
        root, cfg = out / slug, cfgs[slug]
        p = impl.fuse([predictions[m['sha256']] for m in cfg['members']], cfg)
        np.savez_compressed(root / 'test_fusion.npz', study_ids=ids, groups=groups, probs=p)
        with (root / 'submission.csv').open('x', newline='', encoding='utf-8') as f:
            w = csv.writer(f, lineterminator='\r\n')
            w.writerow(['Subject_id', 'Study_id', 'Predict_class', 'Probability'])
            for i, study in enumerate(ids):
                for c in range(10):
                    w.writerow([groups[i], study, c + 1, format(p[i, c], '.6f')])
        csv_audit = check_csv(root / 'submission.csv', ids, groups)
        run_child([sys.executable, str(root / 'code/predict.py'), '--data-root', str(data_root),
                   '--model-dir', str(root / 'model'), '--out', str(root / 'submission_reproduced.csv'),
                   '--expected-csv', str(root / 'submission.csv')], root / 'raw_reproduction.log')
        reproduced = load(root / 'submission_reproduced.reproduction.json')
        assert reproduced['byte_identical'] is True and reproduced['sha256'] == csv_audit['sha256']
        check_csv(root / 'submission_reproduced.csv', ids, groups)
        bench = inside(R, plan['benchmark_inputs'])
        run_child([sys.executable, str(root / 'code/cost.py'), '--images-dir', str(bench / 'images100'),
                   '--warmup-dir', str(bench / 'warmup5'), '--model-dir', str(root / 'model'),
                   '--out', str(root / 'latency.json')], root / 'latency.log')
        latency = load(root / 'latency.json')
        assert latency['batch_size'] == 1 and latency['samples'] == 100 and latency['rounds'] == 3
        assert latency['warmup_images'] == 5
        file_list = files_record(root)
        size = sum(x['bytes'] for x in file_list)
        assert size <= 500000000
        manifest = dict(candidate=slug, candidate_id=cfg['candidate_id'],
                        status='VERIFIED_EXPLORATORY_CANDIDATE_ONLINE_UNTESTED', online_score=None,
                        recommend=False, plan_sha256=sha(plan_path), review_sha256=sha(review_path),
                        validation=load(root / 'raw_validation.json'), provenance=load(root / 'export.json'),
                        csv=csv_audit, raw_reproduction=reproduced, latency=latency,
                        loaded_model_code_license_bytes=size, files=file_list,
                        source_git_head=subprocess.check_output(['git', '-c', 'user.name=Codex', '-c', 'user.email=codex@openai.com', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
                        limitations=['No proved online improvement', 'Repeated validation is exploratory',
                                     'RTX5090 timing does not establish T4 compliance'])
        save(root / 'candidate_manifest.json', manifest)
        save(root / 'FILES_SHA256.json', file_list)
        (root / 'README.txt').write_text(
            'Round Q exploratory candidate; captain submits; no guaranteed improvement.\n'
            'python code/predict.py --data-root /path/to/extracted --model-dir model --out reproduced.csv --expected-csv submission.csv\n'
            'python code/cost.py --images-dir /path/to/images100 --warmup-dir /path/to/warmup5 --model-dir model --out latency.json\n'
            'T4 performance is unverified unless actual latency.json device is T4.\n'
            f'CSV SHA256 {csv_audit["sha256"]}\n', encoding='utf-8')
        archive = out / ('DEPLOY_' + slug + '.zip')
        with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for item in file_list:
                z.write(root / item['path'], item['path'])
            for name in ('submission.csv', 'candidate_manifest.json', 'FILES_SHA256.json', 'README.txt'):
                z.write(root / name, name)
            unpacked = sum(item.file_size for item in z.infolist())
            assert unpacked <= 500000000
        deliveries.append(dict(candidate=slug, archive=relative(archive), bytes=archive.stat().st_size,
                               unpacked_bytes=unpacked, sha256=sha(archive), csv_sha256=csv_audit['sha256'],
                               manifest_sha256=sha(root / 'candidate_manifest.json')))
        print('Q_CANDIDATE_DELIVERED', slug, csv_audit['sha256'], flush=True)
    assert deliveries[0]['csv_sha256'] != deliveries[1]['csv_sha256'], 'Two identical CSVs are not two distinct candidates'
    save(out / 'RELEASE_COMPLETE.json', dict(deliveries=deliveries, job=os.environ['SLURM_JOB_ID'],
                                            completed=datetime.now().astimezone().isoformat(),
                                            online_submission_performed=False, recommend=False))


def main():
    global DEADLINE
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('prepare', 'valid', 'prepare-valid', 'release'), required=True)
    ap.add_argument('--plan', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--review')
    ap.add_argument('--data-root', default='/home/scc/pb24010438/projects/cxr-data/extracted')
    ap.add_argument('--deadline', default='2026-11-01T19:35:00+08:00')
    a = ap.parse_args()
    deadline = datetime.fromisoformat(a.deadline)
    assert deadline.tzinfo is not None
    assert deadline <= datetime.fromisoformat('2026-11-01T19:35:00+08:00')
    DEADLINE = deadline.timestamp()
    assert os.environ.get('SLURM_JOB_ID'), 'GPU work requires the authorized Slurm allocation'
    import torch
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    plan_path, out = inside(R, a.plan), inside(R, a.output)
    try:
        if a.phase in ('prepare', 'prepare-valid'):
            prepare(plan_path, out)
        if a.phase in ('valid', 'prepare-valid'):
            valid(plan_path, out, Path(a.data_root))
        if a.phase == 'release':
            assert a.review
            release(plan_path, out, Path(a.data_root), inside(R, a.review))
    except Exception:
        if out.exists():
            name = f'Q_DELIVERY_FAILURE_{a.phase}_{datetime.now().strftime("%H%M%S")}.txt'
            (out / name).write_text(traceback.format_exc(), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
