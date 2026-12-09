#!/usr/bin/env python3
"""Frozen three-phase learned-block replacement experiment (CPU float64).

prepare builds the development library; fit seals all confirmation candidates;
evaluate creates held-out inputs only after checking that seal. Every output is
exclusive. Stored-result verification lives in the independent verify.py.
"""
from __future__ import annotations

import os
for _thread_var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_thread_var] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
import multiprocessing
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import scipy
from scipy.stats import beta
from threadpoolctl import threadpool_info, threadpool_limits

import models
import fitter
import teachers

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE_FILES = ('config.json', 'protocol.md', 'CONTRACT.md', 'requirements-lock.txt',
                'models.py', 'fitter.py', 'teachers.py', 'run.py',
                'test_models.py', 'test_teachers.py', 'test_pipeline.py')
POLICIES = ('warm_fit', 'cold_fit', 'scrambled_fit',
            'warm_fixed', 'cold_fixed', 'scrambled_fixed')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    with path.open('xb') as h:
        h.write(canonical(value) + b'\n')


def write_gzip(path, value):
    with Path(path).open('xb') as f:
        with gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as h:
            h.write(canonical(value))


def read(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as h:
        return json.load(h)


def source_hashes():
    return {name: file_hash(HERE / name) for name in SOURCE_FILES}


def q_fit(q):
    """The fitter receives no teacher seeds, architecture or family labels."""
    return {'fitting': q['fitting'], 'thresholds': q['thresholds'],
            'arms': q['arms'], 'scramble_seed': q['root_seeds']['scramble']}


def environment():
    info = {}
    cpu = Path('/proc/cpuinfo')
    if cpu.exists():
        for line in cpu.read_text().splitlines():
            if line.startswith(('model name', 'cpu MHz')):
                k, v = line.split(':', 1)
                info.setdefault(k.strip(), v.strip())
    buf = io.StringIO()
    from contextlib import redirect_stdout
    with redirect_stdout(buf):
        np.show_config()
    from scipy.linalg import blas
    return {'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__,
            'platform': platform.platform(), 'cpu': info, 'clock_fixed': False,
            'threads': threadpool_info(), 'dtype': 'float64', 'workers': 4,
            'residual_batch_student': 96, 'residual_batch_teacher': 256,
            'numpy_build': buf.getvalue(), 'scipy_dgemm_integer_dtype': str(blas.get_blas_funcs('gemm', dtype=np.float64).int_dtype),
            'affinity_cpu_count': len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None}


def git_identity():
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
        dirty = subprocess.check_output(['git', 'status', '--porcelain'], cwd=REPO, text=True).strip()
        return {'commit': commit, 'dirty': bool(dirty)}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'dirty': None, 'note': 'Source archive: use pinned source hashes.'}


def check_source(out):
    pre = read(out / 'pre_run.json')
    if pre['source'] != source_hashes():
        raise ValueError('Frozen scientific source changed; use a new experiment ID.')
    q = read(out / 'config.json')
    if digest(q) != pre['config_sha256'] or q != read(HERE / 'config.json'):
        raise ValueError('Frozen configuration changed')
    return q


def check_seal(out, name):
    seal = read(out / name)
    if seal['source'] != source_hashes():
        raise ValueError('Source identity mismatch')
    for rel, expected in seal['files'].items():
        if file_hash(out / rel) != expected:
            raise ValueError('Frozen input changed: ' + rel)
    return seal


def seal(out, name, files, extra=None):
    value = {'schema': 1, 'created_utc': utc(), 'source': source_hashes(),
             'files': {str(p.relative_to(out)): file_hash(p) for p in files}}
    if extra:
        value.update(extra)
    write_json(out / name, value)
    return value


def serialized_observations(obs):
    assert set(obs) == {'id', 'fit_seed', 'x', 'y', 'xv', 'yv', 'mu', 'sd'}
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in obs.items()}


def train_worker(item):
    spec, q = item
    with threadpool_limits(1):
        return teachers.train_teacher(spec, q)


def development_worker(item):
    obs, small_q = item
    with threadpool_limits(1):
        return fitter.fit_development(obs, small_q)


def confirmation_worker(item):
    obs, library, small_q = item
    with threadpool_limits(1):
        return fitter.fit_confirmation(obs, library, small_q)


def pool(q):
    return ProcessPoolExecutor(max_workers=q['workers'], mp_context=multiprocessing.get_context('spawn'))


def prepare(out):
    if out.exists():
        raise FileExistsError(out)
    q = read(HERE / 'config.json')
    identity = git_identity()
    if identity['dirty']:
        raise RuntimeError('Commit the source before the formal experiment; working tree is dirty.')
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    write_json(out / 'config.json', q)
    write_json(out / 'pre_run.json', {'schema': 1, 'created_utc': utc(), 'source': source_hashes(),
        'config_sha256': digest(q), 'source_git': identity, 'environment': environment(),
        'scope': 'Prespecified scalar block, trained teacher, frozen downstream; no automatic port discovery.'})
    specs = teachers.specifications(q, 'development')
    write_json(out / 'development_specs.json', specs)
    records = []
    with pool(q) as ex:
        for r in ex.map(train_worker, [(s, q) for s in specs]):
            records.append(r)
            print('development_teacher', len(records), len(specs), r['id'], flush=True)
    write_gzip(out / 'development_teachers.json.gz', records)
    obs = [teachers.observations(t, q) for t in records]
    write_gzip(out / 'development_observations.json.gz', [serialized_observations(x) for x in obs])
    fits = []
    with pool(q) as ex:
        for r in ex.map(development_worker, [(o, q_fit(q)) for o in obs]):
            fits.append(r)
            print('development_student', len(fits), len(obs), r['id'], flush=True)
    assert [t['id'] for t in records] == [r['id'] for r in fits]
    write_gzip(out / 'development_fits.json.gz', fits)
    library_cpu, library_wall = time.process_time(), time.perf_counter()
    library = fitter.build_library(fits, q_fit(q))
    write_json(out / 'development_costs.json', {'library_assembly_cpu_seconds': time.process_time() - library_cpu,
        'library_assembly_wall_seconds': time.perf_counter() - library_wall})
    write_gzip(out / 'library.json.gz', library)
    files = [out / n for n in ('config.json', 'pre_run.json', 'development_specs.json',
        'development_teachers.json.gz', 'development_observations.json.gz',
        'development_fits.json.gz', 'library.json.gz', 'development_costs.json')]
    stamp = seal(out, 'library_seal.json', files, {'teachers': len(records),
        'graph_count': len(models.candidate_bank()), 'wall_seconds': time.perf_counter() - started})
    print(json.dumps({'phase': 'prepare', 'teachers': len(records),
                     'library_seal_sha256': file_hash(out / 'library_seal.json'),
                     'seconds': stamp['wall_seconds']}, indent=2), flush=True)


def make_selection_bundle(teacher, fit, library, q):
    bank = models.candidate_bank()
    obs = teachers.observations(teacher, q)
    ftrain = teachers.full_predict(teacher, obs['x'])
    fm = float(np.mean(ftrain))
    fs = max(float(np.std(ftrain)), q['observations']['scale_floor'])
    deployed = {}
    for label in POLICIES:
        index = fit['selections'][label]
        r = fit['records'][index]
        arm = bank[r['graph_id']]
        p = np.array(r['p'] if label.endswith('_fit') else r['p0'])
        raw = models.denormalize(p, arm, fit['mu'], fit['sd'])
        deployed[label] = {'record_index': index, 'bundle': models.student_bundle(arm, raw, teacher['bundle']['head'])}
    warm = fit['records'][fit['selections']['warm_fit']]
    lg = next(g for g in library['graphs'] if g['graph_id'] == warm['graph_id'])
    index = int(np.random.default_rng(np.random.SeedSequence([fit['fit_seed'], 901])).integers(len(lg['warm'])))
    donor = lg['warm'][index]
    deployed['unrelated'] = {'graph_id': warm['graph_id'], 'donor_index': index,
        'donor_id': donor['donor_id'],
        'bundle': models.student_bundle(bank[warm['graph_id']], np.array(donor['p_raw']), teacher['bundle']['head'])}
    deployed['ablated'] = {'bundle': models.student_bundle(bank[0], np.array([0., obs['mu']]), teacher['bundle']['head'])}
    # Original re-insertion is a wiring identity check, not a second experiment.
    return {'id': teacher['id'], 'split': teacher['split'], 'family': teacher['family'],
        'local_mean': obs['mu'], 'local_sd': obs['sd'], 'full_mean': fm, 'full_sd': fs,
        'teacher_size': models.deployment_sizes(teacher['bundle']), 'head_sha256': teacher['head_sha256'],
        'models': deployed}


def fit_confirmation(out):
    q = check_source(out)
    check_seal(out, 'library_seal.json')
    if (out / 'fit_seal.json').exists() or list(out.glob('confirmation_fits_*.json.gz')):
        raise FileExistsError('Confirmation output already exists; do not overwrite.')
    started = time.perf_counter()
    library = read(out / 'library.json.gz')
    specs = teachers.specifications(q, 'confirmation') + teachers.specifications(q, 'out_of_family')
    write_json(out / 'confirmation_specs.json', specs)
    ts = []
    with pool(q) as ex:
        for t in ex.map(train_worker, [(s, q) for s in specs]):
            ts.append(t)
            print('confirmation_teacher', len(ts), len(specs), t['id'], flush=True)
    assert not set(t['id'] for t in ts) & set(library['donor_ids'])
    write_gzip(out / 'confirmation_teachers.json.gz', ts)
    observations = [teachers.observations(t, q) for t in ts]
    write_gzip(out / 'confirmation_observations.json.gz', [serialized_observations(o) for o in observations])
    checkpoint = seal(out, 'teacher_seal.json', [out / 'confirmation_specs.json',
        out / 'confirmation_teachers.json.gz', out / 'confirmation_observations.json.gz'],
        {'teachers': len(ts), 'note': 'No held-out evaluation inputs have been generated.'})
    bundles, batch, costs, batch_files = [], [], [], []
    with pool(q) as ex:
        for i, record in enumerate(ex.map(confirmation_worker, [(o, library, q_fit(q)) for o in observations])):
            assert record['id'] == ts[i]['id']
            batch.append(record)
            bundles.append(make_selection_bundle(ts[i], record, library, q))
            costs.append({'id': record['id'], 'split': ts[i]['split'], 'family': ts[i]['family'], 'cost': record['cost']})
            if len(batch) == 10 or i == len(ts) - 1:
                f = out / ('confirmation_fits_%03d.json.gz' % (len(batch_files)))
                write_gzip(f, batch)
                batch_files.append(f)
                batch = []
            print('confirmation_student', i + 1, len(ts), record['id'], flush=True)
    write_gzip(out / 'deployments.json.gz', bundles)
    write_json(out / 'online_costs.json', costs)
    files = [out / n for n in ('library_seal.json', 'teacher_seal.json', 'confirmation_specs.json',
        'confirmation_teachers.json.gz', 'confirmation_observations.json.gz', 'deployments.json.gz', 'online_costs.json')]
    stamp = seal(out, 'fit_seal.json', files + batch_files, {'teachers': len(ts),
        'policies': list(POLICIES), 'wall_seconds': time.perf_counter() - started,
        'note': 'All candidates, all bank scores, selections and deployed coefficients fixed before evaluation inputs.'})
    print(json.dumps({'phase': 'fit', 'teachers': len(ts), 'fit_seal_sha256': file_hash(out / 'fit_seal.json'),
                      'seconds': stamp['wall_seconds']}, indent=2), flush=True)


def errors(pred, reference, scale):
    delta = (np.asarray(pred) - np.asarray(reference)) / scale
    return float(np.sqrt(np.mean(delta * delta))), float(np.max(np.abs(delta)))


def passes(pair, q):
    return pair[0] <= q['thresholds']['rmse'] and pair[1] <= q['thresholds']['max_abs']


def primary_summary(rows, q):
    policy = q['primary']['policy']
    rr = [r for r in rows if r['split'] == 'confirmation' and r['policy'] == policy]
    groups = q['confirmation']['families']
    tail = q['primary']['alpha'] / len(groups)
    records = []
    for family in groups:
        rs = [r for r in rr if r['family'] == family]
        n, k = len(rs), sum(r['success'] for r in rs)
        lo = 0. if k == 0 else float(beta.ppf(tail, k, n - k + 1))
        hi = 1. if k == n else float(beta.ppf(1 - tail, k + 1, n - k))
        records.append({'family': family, 'n': n, 'successes': k, 'lower': lo, 'upper': hi})
    lower = float(np.mean([r['lower'] for r in records]))
    upper = float(np.mean([r['upper'] for r in records]))
    point = float(np.mean([r['successes'] / r['n'] for r in records]))
    target = q['primary']['success_probability_threshold']
    return {'policy': policy, 'n': len(rr), 'successes': sum(r['success'] for r in rr),
        'success_probability': point, 'conservative_lower95': lower, 'conservative_upper95': upper,
        'threshold': target, 'decision': 'PASS' if lower > target else 'FAIL' if upper < target else 'UNCERTAIN',
        'groups': records, 'method': 'Equal-weight mean of four one-sided98.75% exact binomial bounds; Bonferroni.'}


def contrasts(rows, q):
    by = {(r['id'], r['policy']): r for r in rows}
    pairs = [('warm_fit', 'cold_fit'), ('warm_fit', 'scrambled_fit'),
             ('warm_fixed', 'cold_fixed'), ('warm_fit', 'warm_fixed')]
    out = []
    for index, (a, b) in enumerate(pairs):
        groups = []
        for family in q['confirmation']['families']:
            ids = [r['id'] for r in rows if r['policy'] == a and r['split'] == 'confirmation' and r['family'] == family]
            groups.append(np.array([int(by[t, a]['success']) - int(by[t, b]['success']) for t in ids]))
        rng = np.random.default_rng(q['root_seeds']['bootstrap'] + index)
        draws = np.mean([g[rng.integers(len(g), size=(q['secondary']['bootstrap_replicates'], len(g)))].mean(1) for g in groups], axis=0)
        ci = np.percentile(draws, [2.5, 97.5]).tolist()
        out.append({'a': a, 'b': b, 'difference': float(np.mean([g.mean() for g in groups])), 'ci95': ci,
                    'practical_margin': q['secondary']['practical_success_difference'],
                    'exploratory_no_multiplicity_adjustment': True})
    return out


def cost_summary(out, ts, q):
    dev_t = read(out / 'development_teachers.json.gz')
    dev_f = read(out / 'development_fits.json.gz')
    online = read(out / 'online_costs.json')
    result = {'development_teacher_cpu_seconds': sum(t['training']['cpu_seconds'] for t in dev_t),
              'confirmation_teacher_cpu_seconds': sum(t['training']['cpu_seconds'] for t in ts),
              'development_library_assembly': read(out / 'development_costs.json'),
              'development_student': {}, 'online': {}}
    for key in ('cpu_seconds', 'ls_calls', 'nonlinear_fits', 'nfev', 'njev'):
        result['development_student'][key] = sum(r['cost'][key] for r in dev_f)
    for split in ('confirmation', 'out_of_family'):
        result['online'][split] = {}
        for arm in q['arms']:
            vals = [r['cost'][arm] for r in online if r['split'] == split]
            d = {key: sum(v[key] for v in vals) for key in ('cpu_seconds', 'wall_seconds', 'ls_calls',
                'nonlinear_fits', 'nfev', 'njev', 'residual_calls', 'jacobian_calls', 'bank_candidates')}
            d['cpu_median_q25_q75'] = np.percentile([v['cpu_seconds'] for v in vals], [50, 25, 75]).tolist()
            d['n'] = len(vals)
            result['online'][split][arm] = d
    c = result['online']['confirmation']['cold']['cpu_seconds'] / q['confirmation']['per_family'] / 4
    w = result['online']['confirmation']['warm']['cpu_seconds'] / q['confirmation']['per_family'] / 4
    library_cost = result['development_student']['cpu_seconds'] + result['development_library_assembly']['library_assembly_cpu_seconds']
    result['conditional_library_break_even_targets'] = math.ceil(library_cost / (c - w)) if c > w else None
    result['break_even_scope'] = 'Conditional descriptive estimate using mean fitting CPU; includes development student fitting and library assembly, excludes teacher creation, observation queries, I/O, process startup. No speed hypothesis tested.'
    return result


def evaluate(out):
    q = check_source(out)
    check_seal(out, 'library_seal.json')
    check_seal(out, 'teacher_seal.json')
    fit_stamp = check_seal(out, 'fit_seal.json')
    if (out / 'evaluation_started.json').exists() or (out / 'summary.json').exists():
        raise FileExistsError('Evaluation already started; never overwrite.')
    write_json(out / 'evaluation_started.json', {'created_utc': utc(), 'fit_seal_sha256': file_hash(out / 'fit_seal.json')})
    ts = read(out / 'confirmation_teachers.json.gz')
    deployments = read(out / 'deployments.json.gz')
    assert [t['id'] for t in ts] == [d['id'] for d in deployments]
    rows, predictions, qualities = [], [], []
    labels = POLICIES + ('unrelated', 'ablated')
    for i, (t, dep) in enumerate(zip(ts, deployments)):
        obs = teachers.observations(t, q)
        ev = teachers.evaluation_inputs(t, q)  # First held-out input construction.
        grids = {'val': obs['xv'], 'test': ev['xt'], 'outer': ev['xo']}
        raw = {'id': t['id']}
        ref = {}
        for name, x in grids.items():
            z = teachers.block_predict(t, x)
            y = teachers.full_predict(t, x)
            sham = models.deploy_predict(t['bundle'], x)
            assert np.allclose(y, sham, atol=2e-13, rtol=2e-13)
            ref[name] = (z, y)
            raw['x_' + name] = x
            raw['teacher_block_' + name] = z
            raw['teacher_full_' + name] = y
        qerr = errors(ref['test'][1], teachers.reference_target(t, ev['xt']), 1.)
        qualities.append({'id': t['id'], 'split': t['split'], 'family': t['family'],
                          'teacher_target_test_rmse': qerr[0], 'teacher_target_test_max': qerr[1],
                          'teacher_training': t['training']})
        for label in labels:
            bundle = dep['models'][label]['bundle']
            assert bundle['head'] == t['bundle']['head']
            assert digest(bundle['head']) == dep['head_sha256']
            arm = {'top': bundle['graph']['top'], 'acts': bundle['graph']['acts'], 'slots': len(bundle['p'])}
            size = models.deployment_sizes(bundle)
            size_before = dep['teacher_size']
            er = {}
            for name, x in grids.items():
                z = models.predict(np.array(bundle['p']), arm, x)
                y = models.deploy_predict(bundle, x)
                er['local_' + name] = errors(z, ref[name][0], dep['local_sd'])
                er['full_' + name] = errors(y, ref[name][1], dep['full_sd'])
                raw[label + '_block_' + name] = z
                raw[label + '_full_' + name] = y
            scalar_ratio = size['scalar_count'] / size_before['scalar_count']
            json_ratio = size['json_bytes'] / size_before['json_bytes']
            compressed = scalar_ratio <= q['thresholds']['max_scalar_ratio'] and json_ratio <= q['thresholds']['max_json_ratio']
            local_pass = passes(er['local_val'], q) and passes(er['local_test'], q)
            full_pass = passes(er['full_val'], q) and passes(er['full_test'], q)
            success = bool(compressed and local_pass and full_pass)
            row = {'id': t['id'], 'split': t['split'], 'family': t['family'], 'policy': label,
                'slots': len(bundle['p']), 'scalar_count': size['scalar_count'], 'coefficient_bytes': size['coefficient_bytes'],
                'json_bytes': size['json_bytes'], 'teacher_scalar_count': size_before['scalar_count'],
                'teacher_json_bytes': size_before['json_bytes'], 'scalar_ratio': scalar_ratio, 'json_ratio': json_ratio,
                'compressed': int(compressed), 'local_pass': int(local_pass), 'full_pass': int(full_pass),
                'success': int(success), 'outer_success': int(success and passes(er['local_outer'], q) and passes(er['full_outer'], q)),
                'head_unchanged': 1, 'sham_max_abs': max(float(np.max(abs(models.deploy_predict(t['bundle'], x) - ref[name][1]))) for name, x in grids.items())}
            for key, values in er.items():
                row[key + '_rmse'], row[key + '_max'] = values
            rows.append(row)
        predictions.append(raw)
        if len(predictions) == 40 or i == len(ts) - 1:
            arrays = {key: np.stack([r[key] for r in predictions]) for key in predictions[0] if key != 'id'}
            arrays['ids'] = np.array([r['id'] for r in predictions])
            target = out / ('predictions_%03d.npz' % (i // 40))
            with target.open('xb') as h:
                np.savez_compressed(h, **arrays)
            predictions = []
        print('evaluate', i + 1, len(ts), t['id'], flush=True)
    with (out / 'metrics.csv').open('x', newline='') as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_json(out / 'teacher_quality.json', qualities)
    grouped = {}
    for split in ('confirmation', 'out_of_family'):
        grouped[split] = {}
        for label in labels:
            rr = [r for r in rows if r['split'] == split and r['policy'] == label]
            good = [r for r in rr if r['success']]
            grouped[split][label] = {'n': len(rr), 'successes': len(good), 'outer_successes': sum(r['outer_success'] for r in rr),
                'local_passes': sum(r['local_pass'] for r in rr), 'full_passes': sum(r['full_pass'] for r in rr),
                'scalar_count_median_range': [float(np.median([r['scalar_count'] for r in rr])), min(r['scalar_count'] for r in rr), max(r['scalar_count'] for r in rr)],
                'successful_scalar_count_median_range': [float(np.median([r['scalar_count'] for r in good])), min(r['scalar_count'] for r in good), max(r['scalar_count'] for r in good)] if good else None,
                'json_ratio_median_range': [float(np.median([r['json_ratio'] for r in rr])), min(r['json_ratio'] for r in rr), max(r['json_ratio'] for r in rr)]}
    family_results = {}
    for family in q['confirmation']['families'] + q['out_of_family']['families']:
        family_results[family] = {label: {'n': sum(r['family'] == family and r['policy'] == label for r in rows),
            'successes': sum(r['success'] for r in rows if r['family'] == family and r['policy'] == label),
            'outer_successes': sum(r['outer_success'] for r in rows if r['family'] == family and r['policy'] == label)} for label in labels}
    summary = {'schema': 1, 'experiment': q['experiment'], 'primary': primary_summary(rows, q),
        'secondary_contrasts': contrasts(rows, q), 'policies': grouped, 'families': family_results,
        'costs': cost_summary(out, ts, q), 'teachers': len(ts), 'development_teachers': q['fitting']['bank_size'],
        'selected_prediction_rows': len(rows), 'source': source_hashes(),
        'fit_seal_sha256': file_hash(out / 'fit_seal.json'), 'completed_utc': utc(),
        'scope': 'Finite-point compression at a prespecified scalar port in synthetic trained teachers. No automatic port discovery, exact global equivalence, universal element or speed superiority claim.'}
    write_json(out / 'summary.json', summary)
    files = [p for p in out.iterdir() if p.is_file() and p.name != 'results_seal.json']
    seal(out, 'results_seal.json', sorted(files), {'scope': 'All scientific records through evaluation; excludes future reports and verifier receipts.'})
    print(json.dumps({'phase': 'evaluate', 'primary': summary['primary'], 'policies': grouped}, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase', choices=('prepare', 'fit', 'evaluate'))
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    with threadpool_limits(1):
        {'prepare': prepare, 'fit': fit_confirmation, 'evaluate': evaluate}[args.phase](args.output.resolve())


if __name__ == '__main__':
    main()
