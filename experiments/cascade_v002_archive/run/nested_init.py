"""Nested phase: observation-based multilevel initialization, v001.

Only observations and a task-specific random seed are passed to the fitters.
Teacher coefficients are used for generating data and post-seal certificates.
"""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse
import csv
import gzip
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import least_squares
from threadpoolctl import threadpool_info

ROOT = Path(__file__).resolve().parent
BOUND = 20.0
MAX_NFEV = 80
N_SINGLE_GRID = 64
N_INSERT_GRID = 32
FREQ_RANGE = (0.6, 7.0)
COUPLING_MAX = 1.6
COUPLING_SCALES = (0.5, 1.0)
LEVEL_FITS = (4, 8, 12)
MIN_PRED_DISTANCE = 0.05
THRESHOLDS = (0.01, 0.05)
ARM_NAMES = ('direct', 'staged_random', 'staged_tangent')
PHASES = {'development': (202612083001, 16), 'confirm': (202612083002, 96)}
BOOTSTRAP_SEED = 83002
BOOTSTRAP_DRAWS = 20000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def stable_rng(identity, *parts):
    b = json.dumps([identity, *parts], separators=(',', ':')).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(b).digest()[:8], 'little'))


def make_task(seed, j):
    # Exact draw order of grammar-search-v001, with a fresh root seed.
    identity = [seed, 2, j]
    r = np.random.default_rng(np.random.SeedSequence(identity))
    return dict(identity=identity, id=f'nested_phase:{j:03d}', index=j,
                w=r.uniform(1.6, 6.4), p=r.uniform(-1, 1),
                m=r.uniform(.8, 2.5), q=r.uniform(-1, 1), d=r.uniform(.4, 1.5),
                m2=r.uniform(.8, 2.8), q2=r.uniform(-1, 1), d2=r.uniform(.35, 1.3),
                g=r.uniform(2, 6), c=r.uniform(-.6, .6),
                g2=r.uniform(1.1, 2.8), c2=r.uniform(-.6, .6), b=r.uniform(.5, 1.5),
                l=r.choice([-1, 1])*r.uniform(.15, .45) if j % 2 else 0.,
                jump=r.uniform(-.4, .4), height=r.choice([-1, 1])*r.uniform(.8, 1.4))


def target(t, x):
    return (np.sin(t['w']*x + t['p'] + t['d'] * np.sin(
        t['m']*x + t['q'] + t['d2'] * np.sin(t['m2']*x + t['q2']))) + t['l']*x)


def make_data(t, evaluation=False):
    x = -2 + 4*(np.arange(96)+.5)/96
    raw_y = target(t, x)
    mu, sd = float(raw_y.mean()), float(raw_y.std())
    xv = np.sort(np.random.default_rng(np.random.SeedSequence(t['identity']+[991])).uniform(-2, 2, 96))
    z = dict(x=x, y=(raw_y-mu)/sd, xv=xv, yv=(target(t, xv)-mu)/sd,
             mu=mu, sd=sd)
    if evaluation:
        xt = -2 + 4*(np.arange(512)+.5)/512
        xo = np.r_[np.linspace(-4, -2, 257)[:-1], np.linspace(2, 4, 257)[1:]]
        assert not np.intersect1d(x, xt).size
        assert not np.intersect1d(xv, xt).size
        assert not np.intersect1d(x, xv).size
        z.update(xt=xt, yt=(target(t, xt)-mu)/sd, xo=xo, yo=(target(t, xo)-mu)/sd)
    return z


def hidden(q, x, jac=False):
    q = np.asarray(q)
    z = q[0]*x + q[1]
    h = np.sin(z)
    if jac:
        J = np.column_stack((np.cos(z)*x, np.cos(z)))
    for k in range(2, len(q), 3):
        w, b, c = q[k:k+3]
        old_h = h
        z = w*x + b + c*old_h
        h = np.sin(z)
        if jac:
            dz = np.cos(z)
            J = np.column_stack((J*(c*dz)[:, None], dz*x, dz, dz*old_h))
    return (h, J) if jac else h


def predict(p, x, jac=False):
    p = np.asarray(p)
    if jac:
        h, J = hidden(p[:-3], x, True)
    else:
        h = hidden(p[:-3], x)
    A = np.column_stack((h, x, np.ones(len(x))))
    y = A @ p[-3:]
    return (y, np.column_stack((p[-3]*J, A))) if jac else y


def insertion_sensitivity(p, x):
    """Derivative w.r.t. a perturbation of the innermost sine argument."""
    q = np.asarray(p[:-3])
    z = q[0]*x + q[1]
    h = np.sin(z)
    u = np.cos(z)
    for k in range(2, len(q), 3):
        w, b, c = q[k:k+3]
        z = w*x+b+c*h
        u *= c*np.cos(z)
        h = np.sin(z)
    return p[-3]*u


def errors(yhat, y):
    e = yhat-y
    return [float(np.sqrt(np.mean(e*e))), float(np.max(np.abs(e)))]


def risk(e):
    return float(max(e[0]/THRESHOLDS[0], e[1]/THRESHOLDS[1]))


class Initializer:
    def __init__(self, data):
        self.data = data
        self.ls_by_columns = {'2': 0, '3': 0, '4': 0}
        self.ls_by_depth = {'1': 0, '2': 0, '3': 0}
        self.clipped_ls = 0
        self.rank_deficient = 0
        self.candidates = 0
        self.next_id = 0
        self.banks = []

    def ls(self, A, y, depth):
        self.ls_by_columns[str(A.shape[1])] += 1
        self.ls_by_depth[str(depth)] += 1
        v, _, rank, _ = np.linalg.lstsq(A, y, rcond=1e-10)
        self.rank_deficient += int(rank < A.shape[1])
        return v

    def bounded_initial_output(self, q, depth, meta):
        x, y = self.data['x'], self.data['y']
        h = hidden(q, x)
        A = np.column_stack((h, x, np.ones(len(x))))
        raw = self.ls(A, y, depth)
        out = np.clip(raw, -BOUND+.001, BOUND-.001)
        self.clipped_ls += int(np.any(raw != out))
        return self.candidate(np.r_[q, out], depth, meta)

    def candidate(self, p, depth, meta):
        yp = predict(p, self.data['x'])
        score = float(np.mean((yp-self.data['y'])**2))
        v = dict(candidate_id=self.next_id, p=np.asarray(p), prediction=yp,
                 score=score, depth=depth, meta=meta)
        self.next_id += 1
        self.candidates += 1
        return v

    def record_bank(self, name, bank, chosen):
        a = np.asarray([z['p'] for z in bank], dtype='<f8')
        self.banks.append(dict(name=name, count=len(bank),
                               coefficient_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                               chosen_candidate_ids=[z['candidate_id'] for z in chosen]))

    def serializable(self):
        return dict(ls_by_columns=self.ls_by_columns, ls_by_depth=self.ls_by_depth,
                    clipped_ls=self.clipped_ls, rank_deficient=self.rank_deficient,
                    candidates=self.candidates, banks=self.banks)


def select_candidates(bank, n, selected=()):
    """Train-only ranking; diversify in predictions, not nonidentifiable parameters."""
    selected = list(selected)
    used = {z['candidate_id'] for z in selected}
    ordered = sorted(bank, key=lambda z: (z['score'], z['candidate_id']))
    output = []
    for z in ordered:
        if z['candidate_id'] in used:
            continue
        if all(np.sqrt(np.mean((z['prediction']-v['prediction'])**2)) >= MIN_PRED_DISTANCE
               for v in selected+output):
            output.append(z)
            used.add(z['candidate_id'])
        if len(output) == n:
            return output
    for z in ordered:
        if z['candidate_id'] not in used:
            output.append(z)
            used.add(z['candidate_id'])
        if len(output) == n:
            return output
    raise ValueError('insufficient candidates')


def perform_fit(c, data, fit_id):
    st = time.perf_counter()
    cpu_st = time.process_time()
    p0 = c['p']
    calls = {'residual': 0, 'jacobian': 0}
    def residual(p):
        calls['residual'] += 1
        return predict(p, data['x'])-data['y']
    def jacobian(p):
        calls['jacobian'] += 1
        return predict(p, data['x'], True)[1]
    r = least_squares(residual, p0, jac=jacobian,
                      bounds=(-BOUND, BOUND), method='trf', max_nfev=MAX_NFEV,
                      ftol=1e-9, xtol=1e-9, gtol=1e-9)
    assert np.isfinite(r.x).all() and np.max(np.abs(r.x)) <= BOUND+1e-10
    assert calls['residual'] == r.nfev and calls['jacobian'] == r.njev
    return dict(id=fit_id, depth=c['depth'], p0=p0.tolist(), p=r.x.tolist(),
                train=errors(predict(r.x, data['x']), data['y']),
                val=errors(predict(r.x, data['xv']), data['yv']),
                nfev=int(r.nfev), njev=int(r.njev), status=int(r.status),
                optimality=float(r.optimality), seconds=time.perf_counter()-st,
                cpu_seconds=time.process_time()-cpu_st, measured_calls=calls,
                parent=c['meta'].get('parent'), initial_meta=c['meta'],
                candidate_id=c['candidate_id'], initial_mse=c['score'])


def single_bank(init):
    x, y = init.data['x'], init.data['y']
    bank = []
    for w in np.linspace(*FREQ_RANGE, N_SINGLE_GRID):
        A = np.column_stack((np.sin(w*x), np.cos(w*x), x, np.ones(len(x))))
        z = init.ls(A, y, 1)
        a, phase = np.hypot(z[0], z[1]), np.arctan2(z[1], z[0])
        raw = np.array([a, z[2], z[3]])
        out = np.clip(raw, -BOUND+.001, BOUND-.001)
        init.clipped_ls += int(np.any(raw != out))
        bank.append(init.candidate(np.r_[w, phase, out], 1, dict(kind='spectral', frequency=float(w))))
    return bank


def raw_hidden(r, depth):
    q = [r.uniform(*FREQ_RANGE), r.uniform(-np.pi, np.pi)]
    for _ in range(depth-1):
        q.extend([r.uniform(*FREQ_RANGE), r.uniform(-np.pi, np.pi),
                  r.uniform(-COUPLING_MAX, COUPLING_MAX)])
    return q


def insert_q(parent_p, w, phase, coupling):
    q = parent_p[:-3]
    return [w, phase, q[0], q[1], coupling, *q[2:]]


def insertion_bank(init, parent, mode, identity, depth):
    p = parent['p']
    x, y = init.data['x'], init.data['y']
    bank = []
    if mode == 'staged_tangent':
        residual = y-predict(p, x)
        u = insertion_sensitivity(p, x)
        for w in np.linspace(*FREQ_RANGE, N_INSERT_GRID):
            A = np.column_stack((u*np.sin(w*x), u*np.cos(w*x)))
            z = init.ls(A, residual, depth)
            coupling_raw = float(np.hypot(z[0], z[1]))
            phase = float(np.arctan2(z[1], z[0]))
            fallback = coupling_raw < 1e-6
            coupling = .25 if fallback else min(coupling_raw, COUPLING_MAX)
            for scale in COUPLING_SCALES:
                q = insert_q(p, float(w), phase, coupling*scale)
                bank.append(init.bounded_initial_output(q, depth,
                    dict(kind='tangent', parent=parent['id'], frequency=float(w), phase=phase,
                         raw_coupling=coupling_raw, coupling=coupling*scale, scale=scale,
                         degenerate_fallback=fallback)))
    else:
        r = stable_rng(identity, mode, depth, parent['id'])
        # 32 tangent solves + 64 output solves are matched by 96 useful output solves.
        for _ in range(N_INSERT_GRID*(1+len(COUPLING_SCALES))):
            w, phase, coupling = r.uniform(*FREQ_RANGE), r.uniform(-np.pi, np.pi), r.uniform(-COUPLING_MAX, COUPLING_MAX)
            q = insert_q(p, w, phase, coupling)
            bank.append(init.bounded_initial_output(q, depth,
                dict(kind='random_insert', parent=parent['id'], frequency=w, phase=phase, coupling=coupling)))
    return bank


def run_arm(name, identity, data):
    st = time.perf_counter()
    cpu_st = time.process_time()
    init = Initializer(data)
    fits = []
    if name == 'direct':
        r = stable_rng(identity, name)
        bank = [init.bounded_initial_output(raw_hidden(r, 3), 3, dict(kind='raw'))
                for _ in range(1216)]
        chosen = select_candidates(bank, 24)
        init.record_bank('direct', bank, chosen)
        for c in chosen:
            fits.append(perform_fit(c, data, len(fits)))
    else:
        bank = single_bank(init)
        chosen = select_candidates(bank, LEVEL_FITS[0])
        init.record_bank('single', bank, chosen)
        for c in chosen:
            fits.append(perform_fit(c, data, len(fits)))
        parents = fits[:]
        for depth, nfit in [(2, LEVEL_FITS[1]), (3, LEVEL_FITS[2])]:
            banks = [insertion_bank(init, p, name, identity, depth) for p in parents]
            # Preserve one candidate per parent, then fill globally by the same training rule.
            chosen = [select_candidates(b, 1)[0] for b in banks]
            flat = [c for b in banks for c in b]
            chosen += select_candidates(flat, nfit-len(chosen), selected=chosen)
            init.record_bank(f'depth_{depth}', flat, chosen)
            new_fits = []
            for c in chosen:
                f = perform_fit(c, data, len(fits))
                fits.append(f)
                new_fits.append(f)
            parents = new_fits
    deep = [f for f in fits if f['depth'] == 3]
    selected = min(deep, key=lambda f: (risk(f['val']), f['id']))['id']
    assert len(fits) == 24 and sum(init.ls_by_columns.values()) == 1216
    return dict(fits=fits, selected=selected, initialization=init.serializable(),
                seconds=time.perf_counter()-st, cpu_seconds=time.process_time()-cpu_st)


def run_one(args):
    seed, j = args
    t = make_task(seed, j)
    data = make_data(t)
    # No teacher coefficients in this fitter interface.
    # Rotate order to reduce systematic timing order bias.
    names = ARM_NAMES[j % 3:] + ARM_NAMES[:j % 3]
    arms = {name: run_arm(name, t['identity'], data) for name in names}
    return dict(task=t, norm=dict(mu=data['mu'], sd=data['sd']), arms=arms)


def checks():
    r = np.random.default_rng(202612083000)
    x = np.linspace(-2, 2, 41)
    max_jac, max_tangent = 0., 0.
    for depth in (1, 2, 3):
        for _ in range(12):
            p = r.uniform(-1.3, 1.3, 5+3*(depth-1))
            jac = predict(p, x, True)[1]
            eps = 1e-6
            fd = np.column_stack([(predict(p+eps*e, x)-predict(p-eps*e, x))/(2*eps)
                                  for e in np.eye(len(p))])
            max_jac = max(max_jac, float(np.max(np.abs(jac-fd))))
            if depth < 3:
                w, phase = 1.7, .4
                plus = np.r_[insert_q(p.tolist(), w, phase, eps), p[-3:]]
                minus = np.r_[insert_q(p.tolist(), w, phase, -eps), p[-3:]]
                fd = (predict(plus, x)-predict(minus, x))/(2*eps)
                analytic = insertion_sensitivity(p, x)*np.sin(w*x+phase)
                max_tangent = max(max_tangent, float(np.max(np.abs(fd-analytic))))
    assert max_jac < 1e-7 and max_tangent < 1e-7
    return dict(jacobian_cases=36, jacobian_max_abs=max_jac,
                insertion_cases=24, insertion_max_abs=max_tangent)


def contrast(rows, first, second, endpoint='passed'):
    by = {(r['index'], r['arm']): r for r in rows}
    groups = []
    for parity in (0, 1):
        ids = sorted({r['index'] for r in rows if r['index'] % 2 == parity})
        groups.append(np.array([by[j, first][endpoint]-by[j, second][endpoint] for j in ids]))
    r = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.mean([d[r.integers(0, len(d), (BOOTSTRAP_DRAWS, len(d)))].mean(1) for d in groups], axis=0)
    lo, hi = map(float, np.percentile(samples, [2.5, 97.5]))
    delta = float(np.mean([d.mean() for d in groups]))
    return dict(first=first, second=second, endpoint=endpoint, delta=delta, ci95=[lo, hi],
                threshold=.1, decision='PASS' if lo > .1 else 'FAIL' if hi < .1 else 'UNCERTAIN',
                discordant_first_only=sum(by[j,first][endpoint] and not by[j,second][endpoint]
                                          for j in sorted({z['index'] for z in rows})),
                discordant_second_only=sum(by[j,second][endpoint] and not by[j,first][endpoint]
                                           for j in sorted({z['index'] for z in rows})))


def evaluate(all_fits, out):
    rows = []
    max_certificate_error = 0.
    max_certificate_coefficient = 0.
    for obj in all_fits:
        t = obj['task']
        d = make_data(t, evaluation=True)
        ptrue = np.array([t['m2'], t['q2'], t['m'], t['q'], t['d2'],
                          t['w'], t['p'], t['d'], 1/d['sd'], t['l']/d['sd'], -d['mu']/d['sd']])
        max_certificate_coefficient = max(max_certificate_coefficient, float(np.max(np.abs(ptrue))))
        for xx, yy in [(d['x'],d['y']), (d['xv'],d['yv']), (d['xt'],d['yt']), (d['xo'],d['yo'])]:
            max_certificate_error = max(max_certificate_error, float(np.max(np.abs(predict(ptrue, xx)-yy))))
        for name in ARM_NAMES:
            arm = obj['arms'][name]
            f = arm['fits'][arm['selected']]
            va = errors(predict(f['p'], d['xv']), d['yv'])
            te = errors(predict(f['p'], d['xt']), d['yt'])
            oe = errors(predict(f['p'], d['xo']), d['yo'])
            ok = int(risk(va) <= 1 and risk(te) <= 1)
            rows.append(dict(task=t['id'], index=t['index'], arm=name, selected=f['id'],
                val_rmse=va[0], val_max=va[1], test_rmse=te[0], test_max=te[1],
                outer_rmse=oe[0], outer_max=oe[1], passed=ok,
                outer_pass=int(ok and risk(oe) <= 1),
                nfev=sum(z['nfev'] for z in arm['fits']), njev=sum(z['njev'] for z in arm['fits']),
                cap_hits=sum(z['status']==0 for z in arm['fits']),
                ls_calls=sum(arm['initialization']['ls_by_columns'].values()),
                clipped_ls=arm['initialization']['clipped_ls'],
                rank_deficient_ls=arm['initialization']['rank_deficient'], seconds=arm['seconds'],
                cpu_seconds=arm['cpu_seconds']))
    with (out/'metrics.csv').open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    arm_stats = {}
    for name in ARM_NAMES:
        rr = [r for r in rows if r['arm']==name]
        arm_stats[name] = dict(n=len(rr), passed=sum(r['passed'] for r in rr),
            outer_pass=sum(r['outer_pass'] for r in rr),
            test_rmse_quantiles=np.percentile([r['test_rmse'] for r in rr], [0,25,50,75,100]).tolist(),
            outer_rmse_quantiles=np.percentile([r['outer_rmse'] for r in rr], [0,25,50,75,100]).tolist(),
            nfev_quantiles=np.percentile([r['nfev'] for r in rr], [0,25,50,75,100]).tolist(),
            njev_quantiles=np.percentile([r['njev'] for r in rr], [0,25,50,75,100]).tolist(),
            seconds_quantiles=np.percentile([r['seconds'] for r in rr], [0,25,50,75,100]).tolist(),
            cpu_seconds_quantiles=np.percentile([r['cpu_seconds'] for r in rr], [0,25,50,75,100]).tolist(),
            cap_hits=sum(r['cap_hits'] for r in rr), clipped_ls=sum(r['clipped_ls'] for r in rr),
            rank_deficient_ls=sum(r['rank_deficient_ls'] for r in rr))
    return dict(n=len(all_fits), physical_fits=72*len(all_fits), physical_ls=3648*len(all_fits),
        arms=arm_stats, primary=contrast(rows,'staged_tangent','direct'),
        secondary_tangent_vs_random=contrast(rows,'staged_tangent','staged_random'),
        secondary_random_vs_direct=contrast(rows,'staged_random','direct'),
        secondary_outer=contrast(rows,'staged_tangent','direct','outer_pass'),
        exact_representation=dict(max_abs_error=max_certificate_error, max_abs_coefficient=max_certificate_coefficient),
        metrics_sha256=sha(out/'metrics.csv'))


def environment():
    p = Path('/proc/cpuinfo')
    lines = p.read_text().splitlines() if p.exists() else []
    cpu = next((s.split(':',1)[1].strip() for s in lines if s.startswith('model name')), 'unknown')
    freqs = [float(s.split(':',1)[1]) for s in lines if s.startswith('cpu MHz')]
    quota_path = Path('/sys/fs/cgroup/cpu.max')
    return dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                platform=platform.platform(), cpu=cpu,
                affinity_cpus=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                cpu_quota=quota_path.read_text().strip() if quota_path.exists() else 'not exposed',
                cpu_clock_mhz_snapshot_range=[min(freqs),max(freqs)] if freqs else None,
                workers=4, blas_threads=1, floating_point='float64', threadpools=threadpool_info())


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--phase',choices=PHASES,required=True)
    args=ap.parse_args(); seed,n=PHASES[args.phase]
    out=ROOT/f'results_{args.phase}'; out.mkdir(exist_ok=False)
    st=time.perf_counter(); validation=checks()
    protocol=ROOT/('protocol.md' if args.phase=='confirm' else 'development_plan.md')
    dump(out/'pre_run.json',dict(phase=args.phase, seed=seed, n=n, code_sha256=sha(__file__),
        protocol_sha256=sha(protocol), environment=environment(), numeric_checks=validation,
        budget=dict(ls_per_arm=1216, fits_per_arm=24, max_nfev_per_fit=MAX_NFEV,
                    level_fits=LEVEL_FITS, single_grid=N_SINGLE_GRID, insert_grid=N_INSERT_GRID),
        thresholds=THRESHOLDS, bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS))
    all_fits=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for obj in pool.map(run_one,[(seed,j) for j in range(n)]):
            all_fits.append(obj)
            if len(all_fits)%4==0:
                print(f'fit {len(all_fits)}/{n} elapsed={time.perf_counter()-st:.2f}s',flush=True)
    with gzip.open(out/'frozen_fits.json.gz','xt',compresslevel=5) as f:
        json.dump(all_fits,f,separators=(',',':'),allow_nan=False)
    dump(out/'seal.json',dict(fits_sha256=sha(out/'frozen_fits.json.gz'),
        pre_run_sha256=sha(out/'pre_run.json'), elapsed_before_evaluation=time.perf_counter()-st))
    # Evaluation data are first created after the parameters and choices are sealed.
    with gzip.open(out/'frozen_fits.json.gz','rt') as f: all_fits=json.load(f)
    summary=evaluate(all_fits,out); summary.update(wall_seconds=time.perf_counter()-st,numeric_checks=validation)
    dump(out/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
