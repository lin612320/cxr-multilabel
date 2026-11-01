"""Small, standard-library-only Round Q evidence snapshot; safe for login CPU.

Never imports torch, runs training/inference, accesses images, or opens model
weights/CSV/NPZ files. Copies captured metadata bytes, not live path references.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import time
import zipfile
from datetime import datetime
from pathlib import Path


R = Path(__file__).resolve().parents[1]
ALLOWED_SUFFIXES = {'.py', '.json', '.txt', '.md', '.log', '.yaml', '.yml', '.sh'}
PRUNED_DIRS = {
    '.git', '__pycache__', 'evidence', 'images', 'data', 'assets',
    'model', 'models', 'checkpoints', 'compact_pool', 'quantization_diagnostics',
    'member_predictions', 'test_predictions', 'timing_predictions',
}
LOG_LIMIT = 2_000_000  # Strictly less than two decimal MB.
METADATA_LIMIT = 4_000_000
TOTAL_LIMIT = 64_000_000


def digest(data):
    return hashlib.sha256(data).hexdigest()


def command(*args):
    p = subprocess.run(['git', '-c', 'user.name=Codex', '-c', 'user.email=codex@openai.com', *args],
                       cwd=R, text=True, capture_output=True, timeout=15, check=False)
    return dict(returncode=p.returncode, stdout=p.stdout.strip(), stderr=p.stderr.strip())


def contained(path, parent):
    resolved = path.resolve()
    return resolved.is_relative_to(parent.resolve()) and not path.is_symlink()


def candidates(result_root, excluded):
    found = set()
    tests = R / 'tests'
    for pattern in ('gpt_q*.py', 'test_gpt_q*.py', 'gpt_q*.json', 'gpt_q*.txt'):
        found.update(p for p in tests.glob(pattern) if p.is_file())
    for config in sorted(tests.glob('gpt_q*_configs')):
        if config.is_dir() and not config.is_symlink():
            found.update(p for p in config.rglob('*') if p.is_file())
    for current, dirs, files in os.walk(result_root, followlinks=False):
        root = Path(current)
        # candidate.json is metadata even though its sibling weights are not.
        model_config = root / 'model/candidate.json'
        if model_config.is_file() and contained(model_config, result_root):
            found.add(model_config)
        kept = []
        for d in dirs:
            p = root / d
            if d in PRUNED_DIRS or p.is_symlink():
                excluded.append(dict(path=str(p.relative_to(R)), reason='directory_pruned_no_payload_read'))
            else:
                kept.append(d)
        dirs[:] = kept
        found.update(root / name for name in files)
    return sorted(found)


def capture(path, result_root):
    relative = str(path.relative_to(R))
    source = relative.replace('\\', '/').startswith('tests/')
    if not contained(path, R if source else result_root):
        return None, dict(path=relative, reason='symlink_or_out_of_scope')
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        return None, dict(path=relative, reason='extension_not_metadata')
    limit = LOG_LIMIT if path.suffix.lower() == '.log' else METADATA_LIMIT
    # Stat first: forbidden payloads or oversized files are never read.
    for _ in range(2):
        before = path.stat()
        if before.st_size >= limit:
            return None, dict(path=relative, reason='size_limit', bytes=before.st_size, exclusive_limit=limit)
        data = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            time.sleep(.05)
            continue
        try:
            decoded = data.decode('utf-8-sig')
            if '\x00' in decoded:
                raise ValueError('NUL in supposed text')
            if path.suffix.lower() == '.json':
                json.loads(decoded)
        except (UnicodeError, ValueError) as e:
            return None, dict(path=relative, reason='invalid_or_incomplete_text', detail=str(e)[:120])
        entry = dict(path=relative.replace('\\', '/'), bytes=len(data), sha256=digest(data),
                     mtime_ns=after.st_mtime_ns, category='source' if source else 'metadata')
        return (entry, data), None
    return None, dict(path=relative, reason='unstable_during_capture')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', required=True, help='Unique ASCII stage name, e.g. Q_PHASE_1730')
    ap.add_argument('--results', default='results/gpt_20261101_q')
    a = ap.parse_args()
    assert re.fullmatch(r'Q_[A-Za-z0-9_]{1,64}', a.phase), a.phase
    result_root = (R / a.results).resolve()
    authorized = (R / 'results/gpt_20261101_q').resolve()
    assert result_root == authorized and result_root.is_dir()
    output = result_root / 'evidence'
    output.mkdir(exist_ok=True)
    archive, receipt = output / (a.phase + '.zip'), output / (a.phase + '.delivery.json')
    assert not archive.exists() and not receipt.exists(), 'Unique stage name required; preserve previous evidence'
    git_head = command('rev-parse', 'HEAD')
    assert git_head['returncode'] == 0 and re.fullmatch(r'[0-9a-f]{40}', git_head['stdout'])
    excluded, captured = [], []
    for path in candidates(result_root, excluded):
        try:
            pair, rejection = capture(path, result_root)
        except FileNotFoundError:
            pair, rejection = None, dict(path=str(path.relative_to(R)), reason='disappeared_during_capture')
        if pair:
            captured.append(pair)
        else:
            excluded.append(rejection)
    assert captured and sum(entry['bytes'] for entry, _ in captured) <= TOTAL_LIMIT
    source_paths = [entry['path'] for entry, _ in captured if entry['category'] == 'source']
    tracked = command('ls-files', '--', *source_paths)
    assert tracked['returncode'] == 0
    tracked_set = set(tracked['stdout'].splitlines())
    for entry, _ in captured:
        if entry['category'] == 'source':
            entry['git_tracked'] = entry['path'] in tracked_set
    final_head = command('rev-parse', 'HEAD')
    assert final_head['returncode'] == 0 and final_head['stdout'] == git_head['stdout'], 'Git HEAD changed; repeat with a new stage after commit settles'
    manifest = dict(
        schema='round_q_small_evidence_v1', phase=a.phase,
        created=datetime.now().astimezone().isoformat(), git_head=git_head['stdout'],
        git_branch=command('branch', '--show-current'), upstream_head=command('rev-parse', '@{upstream}'),
        source_status=command('status', '--porcelain', '--', *source_paths),
        files=[entry for entry, _ in captured], excluded=excluded,
        limits=dict(log_bytes_exclusive=LOG_LIMIT, metadata_bytes_exclusive=METADATA_LIMIT,
                    total_captured_bytes_inclusive=TOTAL_LIMIT),
        excluded_payloads=['images', 'model checkpoints', 'CSV', 'NPZ', 'ZIP'],
        notes=['Small metadata only; no torch, GPU, training, inference or network operation',
               'Per-file stable captured bytes; not a claim that a running experiment was globally quiescent',
               'Any untracked source is explicitly marked; caller must still git ls-files, commit and push'],
    )
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for entry, data in captured:
            z.writestr(entry['path'], data)
        z.writestr('MANIFEST_SHA256.json', manifest_bytes)
    # Full verification only reads the small newly created metadata archive.
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(captured) + 1
        for entry, _ in captured:
            data = z.read(entry['path'])
            assert len(data) == entry['bytes'] and digest(data) == entry['sha256']
        assert z.read('MANIFEST_SHA256.json') == manifest_bytes
    archive_bytes = archive.read_bytes()
    report = dict(phase=a.phase, file=str(archive.relative_to(R)).replace('\\', '/'),
                  bytes=len(archive_bytes), sha256=digest(archive_bytes),
                  manifest_sha256=digest(manifest_bytes), manifest_entries=len(captured),
                  verified_entries=len(captured), git_head=git_head['stdout'],
                  source_files=len(source_paths), untracked_source_files=[p for p in source_paths if p not in tracked_set],
                  no_images_no_weights_no_csv_no_npz=True)
    receipt.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
