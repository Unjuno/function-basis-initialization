#!/usr/bin/env python3
"""Verify the research release without modifying any saved experiment.

This command checks integrity, independently recomputes supported historical
claims, and runs verifiers using disposable copies where needed. It does not
refit every optimizer or certify claims for which historical inputs are absent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True, help='New output directory, outside this repository.')
    ap.add_argument('--skip-unit-tests', action='store_true',
                    help='Skip only tests/; experiment-specific unit suites still run.')
    args = ap.parse_args()
    out = args.out.resolve()
    if out == ROOT or ROOT in out.parents:
        raise SystemExit('--out must be outside the source repository to preserve its contents')
    out.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src'),
           'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    report = {'schema': 1, 'checks': {}, 'scope': 'Integrity and recorded-result verification; no complete optimizer refit.'}
    start = time.perf_counter()

    def run(label, argv, cwd=ROOT):
        result = subprocess.run(argv, cwd=cwd, env=env, text=True, capture_output=True)
        (out / (label + '.log')).write_text(result.stdout + result.stderr)
        report['checks'][label] = {'returncode': result.returncode, 'status': 'PASS' if result.returncode == 0 else 'FAIL'}
        if result.returncode:
            (out / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
            raise SystemExit(f'{label} failed; inspect {out / (label + ".log")}')
        return result.stdout

    manifest = read(ROOT / 'RESEARCH_MANIFEST.json')
    assert manifest['schema'] == 1
    for item in manifest['files']:
        rel = Path(item['path'])
        assert not rel.is_absolute() and '..' not in rel.parts
        data = (ROOT / rel).read_bytes()
        assert len(data) == item['bytes'], f'Size mismatch: {rel}'
        assert hashlib.sha256(data).hexdigest() == item['sha256'], f'Hash mismatch: {rel}'
    report['checks']['manifest'] = {'status': 'PASS', 'files': len(manifest['files'])}

    if not args.skip_unit_tests:
        run('unit_tests', [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'])
    run('public_results', [sys.executable, str(ROOT / 'tools/audit_public_results.py'),
                           '--repo', str(ROOT), '--out', str(out / 'public')])
    public = read(out / 'public/audit.json')
    known_missing = {
        'layer_v002': 'metrics.csv', 'layer_v003': 'trajectories.csv',
        'translation_v001': 'frozen.json',
        'search_v001': 'development_relu-00.json',
        'search_v002': 'development_windowed-00.json',
        'transfer_v001': 'selected.json'}
    for check in public['original_verifiers']:
        if check['returncode']:
            expected = known_missing.get(check['experiment'])
            assert expected and 'FileNotFoundError:' in check['last_line'] and expected in check['last_line'], (
                'Unexpected historical verification failure', check)
            check['status'] = 'UNAVAILABLE_MISSING_PUBLISHED_INPUT'
    report['historical_scope'] = {
        'effect_comparisons_recomputed': len(public['effects']),
        'selected_models_recomputed': sum(x['selected_models'] for x in public['prediction_checks']),
        'original_verifier_statuses': public['original_verifiers'],
        'note': 'Some older complete verifiers lack public inputs. These limits are retained, not treated as numerical disagreement.'}

    archives = ROOT / 'experiments'
    cascade = archives / 'cascade_v002_archive'
    nested = archives / 'nested_init_v001_archive'
    for folder in (cascade, nested):
        n = 0
        for line in (folder / 'SHA256SUMS').read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            actual = hashlib.sha256((folder / name.lstrip('*')).read_bytes()).hexdigest()
            assert expected == actual, f'Historical archive hash mismatch: {name}'
            n += 1
        report['checks'][folder.name] = {'status': 'PASS', 'archive_files': n}
    copied = out / 'cascade_v002_copy'
    shutil.copytree(cascade / 'rerun', copied)
    run('cascade_coefficients', [sys.executable, 'verify.py'], cwd=copied)
    run('cascade_independent_summary', [sys.executable, str(ROOT / 'tools/audit_cascade_v002.py'),
        '--source', str(cascade), '--output', str(out / 'cascade_independent.json')])
    development = run('development_reanalysis', [sys.executable, str(cascade / 'rerun/development.py'),
        str(nested / 'results_cascade_v001/frozen_fits.json.gz')])
    assert json.loads(development) == read(cascade / 'development_summary.json')
    report['checks']['development_input_complete'] = {'status': 'PASS', 'independent_old_functions': 192}

    guard = archives / 'guarded_cascade_v003'
    run('guarded_unit_tests', [sys.executable, '-m', 'unittest', '-v', 'test_guarded.py'], cwd=guard)
    run('guarded_coefficients', [sys.executable, str(guard / 'verify.py'), '--results', str(guard / 'results')])
    run('guarded_independent_summary', [sys.executable, str(ROOT / 'tools/audit_guarded_v003.py'),
        '--experiment', str(guard), '--output', str(out / 'guarded_independent.json')])
    report['new_experiment'] = read(guard / 'results/summary.json')
    blind = archives / 'blind_block_v001'
    run('blind_block_unit_tests', [
        sys.executable, '-m', 'unittest', '-v',
        'test_models.py', 'test_teachers.py', 'test_pipeline.py'], cwd=blind)
    run('blind_block_complete', [
        sys.executable, str(blind / 'verify.py'),
        '--results', str(blind / 'results'), '--phase', 'complete',
        '--output', str(out / 'blind_block_verification.json')])
    report['blind_block_v001'] = {
        'summary': read(blind / 'results/summary.json'),
        'verification': read(out / 'blind_block_verification.json')}
    symmetry = ROOT / 'tools/symmetry_certificate.py'
    run('symmetry_certificate', [sys.executable, str(symmetry), '--output', str(out / 'symmetry.json')])
    report['status'] = 'PASS_WITH_DOCUMENTED_HISTORICAL_LIMITS'
    report['seconds'] = time.perf_counter() - start
    (out / 'verification.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': report['status'], 'manifest_files': len(manifest['files']),
                      'historical_comparisons': len(public['effects']),
                      'output': str(out), 'seconds': report['seconds']}, indent=2))


if __name__ == '__main__':
    main()
