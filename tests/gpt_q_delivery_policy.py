"""Pure validation helpers for two separately packaged Round Q candidates."""
import csv
import hashlib
import math
import re
from pathlib import Path

TABLE_SHA256 = '7b8d66cb6bb9e477ae45a2d26d71f2f48e7b77d27bda5cb084789e7b1e8ff58a'
W02_PACKED_SHA256 = '9e5b3c4c41209613a7e8eb18499119e3bc4a7aed01b761e10b9697b0f6a88517'
FULL_RECIPES = {
    'w02_control': ('w02', 'control', 'convnext_base', 7, 6, 5777),
    'w02_prior_ls': ('w02', 'prior_ls', 'convnext_base', 7, 6, 5777),
    'g04_control': ('g04', 'control', 'densenet201', 42, 4, 3792),
    'g04_lion': ('g04', 'lion', 'densenet201', 42, 4, 3792),
}
RUNTIME_SHA256 = {
    'predict.py': '6da3ef423c9027f38244de3540ac5cbaef727729a4813c857e77df2177b46b7f',
    'model.py': '9adfddabeed7a28b8c15b37f372a175b016b0dd3866c9962f53e0c02279a9b6c',
    'utils.py': '3d376f2e05760d8f79dc2e654ae82dcf2e41acd949adcb02fba18b66e218ae82',
    'cost.py': '006b059c798c5da6c57a42685d1ea9bb21126dd15203db31e8a845ed758426b8',
    'requirements.txt': 'f7280eebdb6518b7827b50711d893b893af351f03db0703fdab9e232e54d990a',
}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require_hash(path, expected):
    assert re.fullmatch(r'[0-9a-f]{64}', expected), 'A real SHA256 is required'
    actual = sha(path)
    assert actual == expected, (str(path), actual, expected)
    return actual


def inside(root, relative):
    root = Path(root).resolve()
    result = (root / relative).resolve()
    assert result.is_relative_to(root) and result != root, relative
    return result


def table_names(table):
    assert set(table) == {f'c{i}' for i in range(1, 11)}
    assert all(v and len(set(v)) == len(v) for v in table.values())
    names = sorted({n for row in table.values() for n in row})
    assert len(names) == 7 and len([n for n in names if n.startswith('w02_')]) == 1
    return names


def weights(table, names):
    assert sorted(names) == table_names(table)
    out = [[1.0 / len(table[f'c{c}']) if n in table[f'c{c}'] else 0.0
            for n in names] for c in range(1, 11)]
    assert all(abs(sum(row) - 1) <= 1e-12 for row in out)
    return out


def replacements(candidate, names):
    out = {}
    assert 1 <= len(candidate['replacements']) <= 2
    for key, spec in candidate['replacements'].items():
        matched = [n for n in names if n == key or n.split('_')[0] == key]
        assert len(matched) == 1 and matched[0] not in out, key
        assert spec['checkpoint'] and spec['complete_json']
        assert spec['training_key'] in FULL_RECIPES
        assert matched[0].split('_')[0] == FULL_RECIPES[spec['training_key']][0]
        assert all(re.fullmatch(r'[0-9a-f]{64}', spec[k])
                   for k in ('checkpoint_sha256', 'complete_sha256'))
        out[matched[0]] = spec
    return out


def check_plan(plan, table):
    assert plan['schema'] == 'round_q_delivery_v1'
    assert plan['table_sha256'] == TABLE_SHA256
    assert plan['fusion'] == 'probability' and plan['batch_size'] == 1
    assert plan['norm'] == {'mean': 0.492905, 'std': 0.293502}
    assert len(plan['candidates']) == 2
    for field in ('full_screen_summary_sha256', 'full_screen_source_manifest_sha256'):
        assert re.fullmatch(r'[0-9a-f]{64}', plan[field])
    names = table_names(table)
    slugs = [x['slug'] for x in plan['candidates']]
    assert len(set(slugs)) == 2
    assert all(re.fullmatch(r'q_[a-z0-9_]+', s) for s in slugs)
    assert len({str(x['candidate_id']) for x in plan['candidates']}) == 2
    for candidate in plan['candidates']:
        assert candidate['rationale'] and candidate['evidence_status']
        replacements(candidate, names)
    return names


def check_complete(record, checkpoint_sha256):
    assert record['checkpoint_sha256'] == checkpoint_sha256
    protocol = record.get('protocol', record)
    assert protocol['train_images'] == 30344
    assert protocol['official_valid_patient_overlap'] == 0
    for key in ('initial_sha256', 'order_sha256'):
        assert re.fullmatch(r'[0-9a-f]{64}', record[key]), key
    opt = record['optimizer_audit']
    attempted = opt['attempted_batches']
    success = opt['successful_optimizer_calls']
    skipped = opt['amp_skipped_calls']
    assert attempted > 0 and success > 0 and skipped >= 0
    assert attempted == success + skipped
    return {'train_images': 30344, 'patient_overlap': 0,
            'attempted': attempted, 'successful': success, 'amp_skipped': skipped}


def check_selected_source(record, spec, member, summary, source_manifest, config, config_relative):
    key = spec['training_key']
    short, variant, arch, seed, stop, attempts = FULL_RECIPES[key]
    assert summary['status'] == 'COMPLETE'
    assert summary['original_N2_reproduction_exact'] is True
    assert summary['initialization_and_order_matched'] is True
    assert summary['no_test_access'] is True and summary['no_csv'] is True
    assert set(summary['training']) == set(FULL_RECIPES)
    assert summary['training'][key] == record, 'Selected completion must equal the frozen full-screen record'
    assert (record['member'], record['short'], record['variant']) == (member, short, variant)
    assert record['checkpoint'] == spec['checkpoint']
    assert Path(record['checkpoint']).name == f'epoch_{stop:02d}.pth'
    proto = record['protocol']
    assert (proto['q_member'], proto['q_variant'], proto['schedule_epochs'], proto['fixed_stop_epoch'], proto['seed']) == (short, variant, 10, stop, seed)
    assert record['optimizer_audit']['attempted_batches'] == attempts
    assert config_relative == f'tests/gpt_q_configs/{key}.json'
    assert record['config_sha256'] == source_manifest[config_relative]
    assert (config['q_member'], config['q_variant'], config['model'], config['seed'], config['epochs'], config['h_stop_epoch']) == (short, variant, arch, seed, 10, stop)
    assert config['pretrained'] is True and not config.get('init_from')
    assert config['valid_official'] is True and config['batch_size'] == 32 and config['size'] == 320
    control = summary['training'][short + '_control']
    assert record['initial_sha256'] == control['initial_sha256']
    assert record['order_sha256'] == control['order_sha256']
    return check_complete(record, spec['checkpoint_sha256'])


def check_review(review, plan_sha, validation_sha, slugs):
    assert review['approve_two_exploratory_csvs'] is True
    assert review['plan_sha256'] == plan_sha
    assert review['validation_sha256'] == validation_sha
    assert review['audited_candidates'] == slugs
    assert review['raw_baseline_reproduction_passed'] is True
    assert review['source_and_full_training_audit_passed'] is True
    assert review['acknowledge_repeated_validation_and_no_online_gain_guarantee'] is True
    assert review['acknowledge_T4_unverified'] is True


def check_csv(path, ids, subjects):
    content = Path(path).read_bytes()
    assert content.count(b'\r\n') == len(ids) * 10 + 1
    with Path(path).open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ['Subject_id', 'Study_id', 'Predict_class', 'Probability']
        rows = list(reader)
    assert len(ids) == 1414 and len(rows) == 14140
    keys = set()
    for i, study in enumerate(ids):
        for c in range(10):
            r = rows[i * 10 + c]
            assert (r['Subject_id'], r['Study_id'], r['Predict_class']) == (
                str(subjects[i]), str(study), str(c + 1))
            key = (r['Study_id'], r['Predict_class'])
            assert key not in keys
            keys.add(key)
            assert re.fullmatch(r'(?:0|1)\.\d{6}', r['Probability'])
            value = float(r['Probability'])
            assert math.isfinite(value) and 0 <= value <= 1
    return {'rows': len(rows), 'studies': len(ids), 'sha256': sha(path), 'bytes': len(content)}
