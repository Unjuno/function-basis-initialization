"""Validation-gated staged-random/direct cascade; independent fresh confirmation.

This module leaves nested_init.py unchanged. It calls the frozen fitters with
only observations and a deterministic identity. Test and extrapolation samples
are generated only after every fitted coefficient and decision has been sealed.
"""
import csv
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nested_init as base
import numpy as np
from scipy.stats import beta


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results_cascade_v001'
SEED = 202612083003
N_FUNCTIONS = 192
N_WORKERS = 4
BOOTSTRAP_SEED = 83003
BOOTSTRAP_DRAWS = 20000
HARM_LIMIT = 0.05
CPU_RATIO_LIMIT = 0.80
GATE_RISK = 1.0


def dump(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def run_cascade(identity, observations):
    """The gate sees validation observations, never teacher or test values."""
    st, cpu_st = time.perf_counter(), time.process_time()
    staged = base.run_arm('staged_random', identity, observations)
    gate_risk = base.risk(staged['fits'][staged['selected']]['val'])
    early = gate_risk <= GATE_RISK
    fallback = None if early else base.run_arm('direct', identity, observations)
    source = 'staged_random' if early else 'direct_fallback'
    final = staged if early else fallback
    components = [staged] if early else [staged, fallback]
    return dict(staged_random=staged, direct_fallback=fallback,
                early_accepted=bool(early), gate_validation_risk=float(gate_risk),
                selected_source=source, selected_fit_id=final['selected'],
                component_seconds=sum(a['seconds'] for a in components),
                component_cpu_seconds=sum(a['cpu_seconds'] for a in components),
                seconds=time.perf_counter()-st,
                cpu_seconds=time.process_time()-cpu_st)


def run_one(index):
    task = base.make_task(SEED, index)
    observations = base.make_data(task)
    # Both target strata receive both orders equally: avoid order/slope confounding.
    order = ('direct', 'cascade') if (index // 2) % 2 == 0 else ('cascade', 'direct')
    outputs = {}
    for name in order:
        outputs[name] = (base.run_arm('direct', task['identity'], observations)
                         if name == 'direct' else run_cascade(task['identity'], observations))
    direct, cascade = outputs['direct'], outputs['cascade']
    repeated_difference = None
    if cascade['direct_fallback'] is not None:
        repeated = cascade['direct_fallback']
        differences = [float(np.max(np.abs(np.asarray(a['p'])-np.asarray(b['p']))))
                       for a, b in zip(direct['fits'], repeated['fits'])]
        repeated_difference = max(differences)
        assert repeated_difference == 0.0
        assert direct['selected'] == repeated['selected']
        assert all(a['nfev'] == b['nfev'] and a['njev'] == b['njev']
                   for a, b in zip(direct['fits'], repeated['fits']))
    return dict(task=task, norm=dict(mu=observations['mu'], sd=observations['sd']),
                execution_order=list(order), baseline_direct=direct, cascade=cascade,
                repeated_direct_max_abs_difference=repeated_difference)


def component_arms(obj, name):
    if name == 'direct':
        return [obj['baseline_direct']]
    c = obj['cascade']
    return ([c['staged_random']] if c['early_accepted'] else
            [c['staged_random'], c['direct_fallback']])


def selected_component(obj, name):
    if name == 'direct':
        return obj['baseline_direct'], 'direct'
    c = obj['cascade']
    return c[c['selected_source']], c['selected_source']


def metric_row(obj, name, data):
    component, source = selected_component(obj, name)
    fit = component['fits'][component['selected']]
    val = base.errors(base.predict(fit['p'], data['xv']), data['yv'])
    test = base.errors(base.predict(fit['p'], data['xt']), data['yt'])
    outer = base.errors(base.predict(fit['p'], data['xo']), data['yo'])
    assert np.allclose(val, fit['val'], rtol=1e-12, atol=1e-12)
    val_pass, test_pass = int(base.risk(val) <= 1), int(base.risk(test) <= 1)
    passed = val_pass * test_pass
    arms = component_arms(obj, name)
    fits = [f for a in arms for f in a['fits']]
    initializers = [a['initialization'] for a in arms]
    timing = obj['baseline_direct'] if name == 'direct' else obj['cascade']
    early = int(name == 'cascade' and obj['cascade']['early_accepted'])
    return dict(task=obj['task']['id'], index=obj['task']['index'],
                parity=obj['task']['index'] % 2, arm=name, selected_source=source,
                selected_fit_id=fit['id'], early_accepted=early,
                gate_validation_risk=(obj['cascade']['gate_validation_risk']
                                      if name == 'cascade' else None),
                val_rmse=val[0], val_max=val[1], test_rmse=test[0], test_max=test[1],
                outer_rmse=outer[0], outer_max=outer[1],
                val_pass=val_pass, test_pass=test_pass, passed=passed,
                outer_pass=int(passed and base.risk(outer) <= 1),
                false_early_accept_test=int(early and not test_pass),
                false_early_accept_outer=int(early and not (passed and base.risk(outer) <= 1)),
                fits=len(fits), ls_calls=sum(sum(a['ls_by_columns'].values()) for a in initializers),
                initial_candidates=sum(a['candidates'] for a in initializers),
                nfev=sum(f['nfev'] for f in fits), njev=sum(f['njev'] for f in fits),
                residual_calls=sum(f['measured_calls']['residual'] for f in fits),
                jacobian_calls=sum(f['measured_calls']['jacobian'] for f in fits),
                cap_hits=sum(f['status'] == 0 for f in fits),
                clipped_ls=sum(a['clipped_ls'] for a in initializers),
                rank_deficient_ls=sum(a['rank_deficient'] for a in initializers),
                seconds=timing['seconds'], cpu_seconds=timing['cpu_seconds'])


def quantiles(values):
    return np.percentile(values, [0, 25, 50, 75, 100]).tolist()


def summarize_arm(rows):
    count_fields = ('passed', 'outer_pass', 'early_accepted', 'false_early_accept_test',
                    'false_early_accept_outer', 'fits', 'ls_calls', 'initial_candidates',
                    'nfev', 'njev', 'residual_calls', 'jacobian_calls', 'cap_hits',
                    'clipped_ls', 'rank_deficient_ls')
    out = dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in count_fields})
    for field in ('test_rmse', 'outer_rmse', 'nfev', 'njev', 'seconds', 'cpu_seconds'):
        out[field + '_quantiles'] = quantiles([r[field] for r in rows])
        out[field + '_mean'] = float(np.mean([r[field] for r in rows]))
    return out


def primary_statistics(rows):
    by = {(r['index'], r['arm']): r for r in rows}
    strata, cpu_pairs, harm_count, gain_count = [], [], 0, 0
    for parity in (0, 1):
        ids = sorted({r['index'] for r in rows if r['index'] % 2 == parity})
        harms = [int(by[j, 'direct']['passed'] and not by[j, 'cascade']['passed']) for j in ids]
        gains = [int(by[j, 'cascade']['passed'] and not by[j, 'direct']['passed']) for j in ids]
        n, k = len(ids), sum(harms)
        upper = 1.0 if k == n else float(beta.ppf(.975, k+1, n-k))
        strata.append(dict(parity=parity, n=n, harms=k, gains=sum(gains),
                           harm_rate=k/n, clopper_pearson_upper_97_5=upper))
        cpu_pairs.append(np.array([[by[j, 'cascade']['cpu_seconds'],
                                    by[j, 'direct']['cpu_seconds']] for j in ids]))
        harm_count += k
        gain_count += sum(gains)
    harm_upper = float(np.mean([s['clopper_pearson_upper_97_5'] for s in strata]))
    observed_means = np.mean([a.mean(axis=0) for a in cpu_pairs], axis=0)
    observed_ratio = float(observed_means[0]/observed_means[1])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled_means = np.zeros((BOOTSTRAP_DRAWS, 2))
    for a in cpu_pairs:
        indices = rng.integers(0, len(a), size=(BOOTSTRAP_DRAWS, len(a)))
        sampled_means += a[indices].mean(axis=1) / 2
    sampled_ratios = sampled_means[:, 0] / sampled_means[:, 1]
    cpu_upper = float(np.percentile(sampled_ratios, 95))
    individual_ratios = np.concatenate([a[:, 0]/a[:, 1] for a in cpu_pairs])
    harm_ok, cpu_ok = harm_upper < HARM_LIMIT, cpu_upper < CPU_RATIO_LIMIT
    return dict(
        decision='PASS' if harm_ok and cpu_ok else 'UNCERTAIN',
        rule='PASS iff harm upper < 0.05 AND CPU ratio bootstrap p95 < 0.80; otherwise UNCERTAIN',
        harm=dict(count=harm_count, gain_count=gain_count, n=sum(s['n'] for s in strata),
                  observed_rate=float(np.mean([s['harm_rate'] for s in strata])),
                  upper_95=harm_upper, limit=HARM_LIMIT, criterion_met=harm_ok,
                  method='mean of two one-sided 97.5% Clopper-Pearson bounds; Bonferroni coverage at least 95%',
                  strata=strata),
        cpu=dict(ratio_of_stratified_means=observed_ratio,
                 mean_cascade_seconds=float(observed_means[0]),
                 mean_direct_seconds=float(observed_means[1]),
                 bootstrap_upper_95=cpu_upper,
                 bootstrap_ci95_two_sided=np.percentile(sampled_ratios, [2.5, 97.5]).tolist(),
                 limit=CPU_RATIO_LIMIT, criterion_met=cpu_ok,
                 individual_ratio_mean=float(np.mean(individual_ratios)),
                 individual_ratio_quantiles=quantiles(individual_ratios),
                 bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS,
                 method='paired percentile bootstrap within parity; ratio of equally weighted stratum CPU means'),
        interpretation='Intersection of two endpoint criteria; not simultaneous 95% confidence intervals for both endpoints')


def evaluate(all_fits, out):
    rows, certificate_error, certificate_coefficient = [], 0.0, 0.0
    for obj in all_fits:
        task = obj['task']
        data = base.make_data(task, evaluation=True)
        ptrue = np.array([task['m2'], task['q2'], task['m'], task['q'], task['d2'],
                          task['w'], task['p'], task['d'],
                          1/data['sd'], task['l']/data['sd'], -data['mu']/data['sd']])
        certificate_coefficient = max(certificate_coefficient, float(np.max(np.abs(ptrue))))
        for x, y in ((data['x'], data['y']), (data['xv'], data['yv']),
                     (data['xt'], data['yt']), (data['xo'], data['yo'])):
            certificate_error = max(certificate_error,
                                    float(np.max(np.abs(base.predict(ptrue, x)-y))))
        for name in ('direct', 'cascade'):
            row = metric_row(obj, name, data)
            assert row['fits'] == (24 if name == 'direct' or row['early_accepted'] else 48)
            assert row['ls_calls'] == row['fits'] // 24 * 1216
            assert row['nfev'] <= row['fits'] * base.MAX_NFEV
            rows.append(row)
    assert certificate_coefficient <= base.BOUND
    assert certificate_error <= 1e-10
    with (out/'metrics.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_arm = {name: [r for r in rows if r['arm'] == name] for name in ('direct', 'cascade')}
    early = sum(r['early_accepted'] for r in by_arm['cascade'])
    fallback = len(all_fits)-early
    return dict(n=len(all_fits), seed=SEED,
                arms={name: summarize_arm(rr) for name, rr in by_arm.items()},
                strata={str(p): {name: summarize_arm([r for r in rr if r['parity'] == p])
                                  for name, rr in by_arm.items()} for p in (0, 1)},
                primary=primary_statistics(rows), early_accepted=early, fallback_count=fallback,
                physical_fits=sum(r['fits'] for r in rows),
                physical_ls=sum(r['ls_calls'] for r in rows),
                repeated_direct_cases=fallback,
                repeated_direct_max_abs_difference=max(
                    [obj['repeated_direct_max_abs_difference'] for obj in all_fits
                     if obj['repeated_direct_max_abs_difference'] is not None] or [0.0]),
                exact_representation=dict(max_abs_error=certificate_error,
                                          max_abs_coefficient=certificate_coefficient),
                metrics_sha256=base.sha(out/'metrics.csv'))


def main():
    RESULTS.mkdir(exist_ok=False)
    st = time.perf_counter()
    checks = base.checks()
    sources = dict(cascade_sha256=base.sha(__file__),
                   imported_nested_init_sha256=base.sha(base.__file__),
                   protocol_sha256=base.sha(ROOT/'cascade_protocol.md'))
    dump(RESULTS/'pre_run.json', dict(
        experiment='cascade-v001', seed=SEED, n=N_FUNCTIONS,
        sources=sources, environment=base.environment(), numeric_checks=checks,
        gate=dict(source='staged_random selected depth-3 validation risk', threshold=GATE_RISK,
                  accept_when='risk <= 1', fallback='fresh independently computed direct arm'),
        budget=dict(ls_per_component=1216, fits_per_component=24,
                    max_nfev_per_fit=base.MAX_NFEV, cascade_components=[1, 2], baseline_components=1),
        order='direct first iff (index // 2) % 2 == 0; balanced within both parity strata',
        thresholds=base.THRESHOLDS, harm_limit=HARM_LIMIT, cpu_ratio_limit=CPU_RATIO_LIMIT,
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS,
        design_provenance='Policy designed after development-16 and confirmation-96; only this new 192-function set assesses the policy'))
    all_fits = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        for obj in pool.map(run_one, range(N_FUNCTIONS)):
            all_fits.append(obj)
            if len(all_fits) % 8 == 0:
                print(f'cascade fit {len(all_fits)}/{N_FUNCTIONS} elapsed={time.perf_counter()-st:.2f}s', flush=True)
    with gzip.open(RESULTS/'frozen_fits.json.gz', 'xt', compresslevel=5) as f:
        json.dump(all_fits, f, separators=(',', ':'), allow_nan=False)
    seal = dict(fits_sha256=base.sha(RESULTS/'frozen_fits.json.gz'),
                pre_run_sha256=base.sha(RESULTS/'pre_run.json'),
                elapsed_before_evaluation=time.perf_counter()-st)
    dump(RESULTS/'seal.json', seal)
    assert base.sha(RESULTS/'frozen_fits.json.gz') == seal['fits_sha256']
    assert base.sha(__file__) == sources['cascade_sha256']
    assert base.sha(base.__file__) == sources['imported_nested_init_sha256']
    assert base.sha(ROOT/'cascade_protocol.md') == sources['protocol_sha256']
    with gzip.open(RESULTS/'frozen_fits.json.gz', 'rt') as f:
        all_fits = json.load(f)
    summary = evaluate(all_fits, RESULTS)
    summary.update(wall_seconds=time.perf_counter()-st, numeric_checks=checks)
    dump(RESULTS/'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
