"""Direction-of-curvature oracle experiment on paired 32D quadratics.

Reproduce with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_curvature_toy.py
No explicit matrix inverse is formed. Protocol is fixed separately.
"""
from __future__ import annotations
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import csv, hashlib, json, platform, time
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import scipy
from scipy.linalg import cholesky, cho_solve, eigvalsh
from scipy.stats import beta
from threadpoolctl import threadpool_limits, threadpool_info

ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'protocol.json').read_text())
N=P['dimension']

def qframe(draw):
    q,r=np.linalg.qr(draw)
    signs=np.where(np.diag(r)<0.,-1.,1.)
    return q*signs

@dataclass
class Problem:
    condition:int
    seed:int
    orientation:str
    H:np.ndarray
    center:np.ndarray
    initial:np.ndarray
    negative_draw:np.ndarray
    rotation:np.ndarray

    def loss(self,w):
        d=w-self.center
        return .5*float(d@(self.H@d))

    def grad(self,w):
        return self.H@(w-self.center)

def make_pair(condition,seed):
    rng=np.random.default_rng(np.random.SeedSequence([927461,int(condition),int(seed)]))
    eig=np.geomspace(1.,float(condition),N)
    center=rng.normal(scale=.5,size=N)
    error=rng.normal(size=N)
    rotation=qframe(rng.normal(size=(N,N)))
    negative=rng.normal(size=(N,N))
    H=np.diag(eig)
    return {
        'aligned':Problem(condition,seed,'aligned',H,center,center+error,negative,np.eye(N)),
        'rotated':Problem(condition,seed,'rotated',(rotation*eig)@rotation.T,
                          rotation@center,rotation@(center+error),rotation@negative,rotation)
    }

def prepare(H,method,negative_draw):
    damping=.001*float(np.trace(H))/N
    if method in ['gd','momentum09']:
        spectrum=eigvalsh(H,check_finite=False)
        return lambda g:g,float(spectrum[0]),float(spectrum[-1]),damping,None
    if method=='diagonal':
        diagonal=np.diag(H).copy()+damping
        roots=np.sqrt(diagonal)
        normalized=(H/roots[:,None])/roots[None,:]
        spectrum=eigvalsh(normalized,check_finite=False)
        return lambda g:g/diagonal,float(spectrum[0]),float(spectrum[-1]),damping,np.diag(diagonal)
    if method=='full':
        preconditioner=H+damping*np.eye(N)
    elif method=='scrambled_eigenvectors':
        values=eigvalsh(H,check_finite=False)+damping
        U=qframe(negative_draw)
        preconditioner=(U*values)@U.T
    else:
        raise ValueError(method)
    factor=cholesky(preconditioner,lower=True,check_finite=False)
    spectrum=eigvalsh(H,preconditioner,check_finite=False,driver='gv')
    return lambda g:cho_solve((factor,True),g,check_finite=False),float(spectrum[0]),float(spectrum[-1]),damping,preconditioner

def fit(problem,method,alpha,force_steps=None,trace=False):
    w=problem.initial.copy()
    v=np.zeros(N)
    start=time.perf_counter_ns()
    L0=problem.loss(w)
    solve,small,large,damping,_=prepare(problem.H,method,problem.negative_draw)
    eta=float(alpha)/large
    after_setup=time.perf_counter_ns()
    loss=L0;hit=P['max_updates']+1;diverged=False
    losses=[L0];path=[w.copy()] if trace else None
    steps=force_steps if force_steps is not None else P['max_updates']
    executed=0
    for t in range(steps):
        gradient=problem.grad(w)
        direction=solve(gradient)
        if method=='momentum09':
            v=.9*v+direction
            w-=eta*v
        else:
            w-=eta*direction
        executed=t+1
        loss=problem.loss(w)
        if trace:
            losses.append(loss);path.append(w.copy())
        if not np.isfinite(loss) or loss>1e20 or np.linalg.norm(w)>1e12:
            diverged=True;loss=float('inf');break
        if hit==P['max_updates']+1 and loss/L0<=P['target_relative_loss']:
            hit=t+1
            if force_steps is None:break
    end=time.perf_counter_ns()
    row={'condition':problem.condition,'orientation':problem.orientation,'seed':problem.seed,
      'method':method,'alpha':float(alpha),'eta':eta,'damping':damping,
      'effective_lambda_min':small,'effective_lambda_max':large,'effective_condition':large/small,
      'initial_loss':L0,'final_loss':loss,'relative_final_loss':loss/L0,
      'target_relative_loss':P['target_relative_loss'],'hit_step':hit,
      'success':int(hit<=P['max_updates']),'diverged':int(diverged),'executed_updates':executed,
      'setup_seconds':(after_setup-start)*1e-9,'updates_seconds':(end-after_setup)*1e-9,
      'total_seconds':(end-start)*1e-9,'time_to_target_seconds':(end-start)*1e-9 if hit<=P['max_updates'] else '',
      'timing_complete_fit':True}
    if trace:return row,np.array(path),np.array(losses)
    return row

def diagnostics():
    maxgrad=0.;maxspectrum=0.;maxsolve=0.;maxinvariance=0.;maxdiagfull=0.;worstorth=0.
    inversion_tests=0
    for condition in P['condition_numbers']:
        pair=make_pair(condition,901)
        pr=pair['rotated'];w=pr.initial
        analytic=pr.grad(w)
        h=1e-6
        numerical=np.array([(pr.loss(w+h*np.eye(N)[j])-pr.loss(w-h*np.eye(N)[j]))/(2*h) for j in range(N)])
        maxgrad=max(maxgrad,float(np.max(abs(numerical-analytic))/(1+np.max(abs(analytic)))))
        full,_,_,_,A=prepare(pr.H,'full',pr.negative_draw)
        bad,_,_,_,B=prepare(pr.H,'scrambled_eigenvectors',pr.negative_draw)
        ea=eigvalsh(A,check_finite=False);eb=eigvalsh(B,check_finite=False)
        maxspectrum=max(maxspectrum,float(np.max(abs(ea-eb))/ea[-1]))
        maxsolve=max(maxsolve,float(np.linalg.norm(A@full(analytic)-analytic)/(1+np.linalg.norm(analytic))))
        maxsolve=max(maxsolve,float(np.linalg.norm(B@bad(analytic)-analytic)/(1+np.linalg.norm(analytic))))
        worstorth=max(worstorth,float(np.linalg.norm(pr.rotation.T@pr.rotation-np.eye(N),ord=2)))
        for method in ['gd','momentum09','full','scrambled_eigenvectors']:
            _,pa,la=fit(pair['aligned'],method,1.,force_steps=30,trace=True)
            _,pb,lb=fit(pair['rotated'],method,1.,force_steps=30,trace=True)
            maxinvariance=max(maxinvariance,float(np.max(abs(la-lb))/la[0]))
            inversion_tests+=1
        _,_,lf=fit(pair['aligned'],'full',1.,force_steps=30,trace=True)
        _,_,ld=fit(pair['aligned'],'diagonal',1.,force_steps=30,trace=True)
        maxdiagfull=max(maxdiagfull,float(np.max(abs(lf-ld))/lf[0]))
    result={'gradient_finite_difference_max_relative_error':maxgrad,
      'full_vs_scrambled_max_relative_eigenvalue_error':maxspectrum,
      'cholesky_solve_max_relative_residual':maxsolve,
      'orthogonal_pair_max_normalized_trajectory_loss_difference':maxinvariance,
      'aligned_diagonal_vs_full_max_normalized_trajectory_loss_difference':maxdiagfull,
      'rotation_orthogonality_max_spectral_error':worstorth,
      'orthogonal_invariance_comparisons':inversion_tests,'diagnostic_trajectory_runs':30,
      'explicit_matrix_inverse_calls':0,
      'PASS':bool(maxgrad<1e-7 and maxspectrum<1e-10 and maxsolve<1e-9 and maxinvariance<1e-9 and maxdiagfull<1e-10)}
    return result

def exact_binomial_interval(k,n):
    # Descriptive two-sided Clopper-Pearson for a single fixed cell, not pooled inference.
    return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,
            float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]

def rows_to_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def summarize(rows,selected):
    summaries=[]
    for condition in P['condition_numbers']:
        for orientation in P['orientations']:
            block=[r for r in rows if r['condition']==condition and r['orientation']==orientation]
            for method in P['methods']:
                q=[r for r in block if r['method']==method];q.sort(key=lambda r:r['seed'])
                step=np.array([r['hit_step'] for r in q]);total=np.array([r['total_seconds'] for r in q]);
                summaries.append({'condition':condition,'orientation':orientation,'method':method,'n':len(q),
                  'alpha':selected[str(condition)][orientation][method]['alpha'],
                  'successes':sum(r['success'] for r in q),'divergences':sum(r['diverged'] for r in q),
                  'median_censored_hit_step':float(np.median(step)),
                  'min_censored_hit_step':int(np.min(step)),'max_censored_hit_step':int(np.max(step)),
                  'median_relative_final_loss':float(np.median([r['relative_final_loss'] for r in q])),
                  'median_effective_condition':float(np.median([r['effective_condition'] for r in q])),
                  'median_setup_ms':1000*float(np.median([r['setup_seconds'] for r in q])),
                  'median_updates_ms':1000*float(np.median([r['updates_seconds'] for r in q])),
                  'median_total_ms':1000*float(np.median(total)),
                  'min_total_ms':1000*float(np.min(total)),'max_total_ms':1000*float(np.max(total)),
                  'median_total_time_is_time_to_target':bool(all(r['success'] for r in q)),
                  'total_time_caveat':'For failures this is consumed budget time, not a successful time-to-target; interpret jointly with success counts.'})
    comparisons=[]
    for condition in P['condition_numbers']:
        for orientation in P['orientations']:
            full={r['seed']:r for r in rows if r['condition']==condition and r['orientation']==orientation and r['method']=='full'}
            for ref in ['gd','momentum09','diagonal','scrambled_eigenvectors']:
                baseline={r['seed']:r for r in rows if r['condition']==condition and r['orientation']==orientation and r['method']==ref}
                successes=sum(full[s]['success'] and full[s]['hit_step']<=.8*baseline[s]['hit_step'] for s in full)
                timewins=sum(full[s]['success'] and full[s]['total_seconds']<=.8*baseline[s]['total_seconds'] for s in full)
                comparisons.append({'condition':condition,'orientation':orientation,'candidate':'full','reference':ref,
                  'n':len(full),'at_least_20pct_fewer_censored_updates_and_success':int(successes),
                  'descriptive_95pct_exact_interval_for_step_event':exact_binomial_interval(successes,len(full)),
                  'at_least_20pct_less_consumed_total_time_and_success':int(timewins),
                  'median_paired_censored_step_ratio':float(np.median([full[s]['hit_step']/baseline[s]['hit_step'] for s in full])),
                  'median_paired_consumed_total_time_ratio':float(np.median([full[s]['total_seconds']/baseline[s]['total_seconds'] for s in full])),
                  'warning':'A baseline failure is right censored at600 updates; the reported step ratio uses its assigned601 marker, not its unknown actual hitting time. Time ratios to failures compare consumed budgets.'})
    return summaries,comparisons

def main():
    started=time.perf_counter()
    environment={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
      'platform':platform.platform(),'dtype':'float64','blas':threadpool_info(),
      'dimension':N,'batch':'analytic scalar quadratic objective; no sampled batch',
      'known_H_acquisition_cost_included':False,'preconditioner_setup_and_solve_cost_included':True}
    try:
        lines=Path('/proc/cpuinfo').read_text().splitlines()
        environment['cpu_model']=next(x.split(':',1)[1].strip() for x in lines if x.startswith('model name'))
        environment['observed_cpu_MHz']=float(next(x.split(':',1)[1].strip() for x in lines if x.startswith('cpu MHz')))
    except Exception as e:environment['cpu_info_unavailable']=str(e)
    # Warm the numerical library before all measured fits; not an optimization fit.
    factor=cholesky(np.eye(N),lower=True,check_finite=False)
    cho_solve((factor,True),np.ones(N),check_finite=False);eigvalsh(np.eye(N),check_finite=False)
    validation=diagnostics();assert validation['PASS'],validation
    development=[];confirmation=[];selected={};inputs={}
    for condition in P['condition_numbers']:
        for seed in P['development_seeds']:
            pair=make_pair(condition,seed)
            jobs=[(orientation,method,alpha) for orientation in P['orientations'] for method in P['methods'] for alpha in P['learning_rate_multipliers']]
            ordering=np.random.default_rng(np.random.SeedSequence([16927,condition,seed]))
            ordering.shuffle(jobs)
            development.extend(fit(pair[o],m,a) for o,m,a in jobs)
        selected[str(condition)]={}
        for orientation in P['orientations']:
            selected[str(condition)][orientation]={}
            for method in P['methods']:
                scores=[]
                for alpha in P['learning_rate_multipliers']:
                    q=[r for r in development if r['condition']==condition and r['orientation']==orientation and r['method']==method and r['alpha']==alpha]
                    scores.append((float(np.median([r['hit_step'] for r in q])),float(np.median([r['relative_final_loss'] for r in q])),alpha))
                hit,loss,alpha=min(scores)
                selected[str(condition)][orientation][method]={'alpha':alpha,'development_median_censored_hit_step':hit,'development_median_relative_final_loss':loss}
    (ROOT/'selected_before_confirmation.json').write_text(json.dumps(selected,indent=2))
    rows_to_csv(ROOT/'development.csv',development)
    for condition in P['condition_numbers']:
        for seed in P['confirmation_seeds']:
            pair=make_pair(condition,seed)
            jobs=[(o,m) for o in P['orientations'] for m in P['methods']]
            ordering=np.random.default_rng(np.random.SeedSequence([43891,condition,seed]))
            ordering.shuffle(jobs)
            for orientation,method in jobs:
                alpha=selected[str(condition)][orientation][method]['alpha']
                confirmation.append(fit(pair[orientation],method,alpha))
            for orientation,pr in pair.items():
                key=f'k{condition}_s{seed}_{orientation}'
                inputs[key+'_H']=pr.H;inputs[key+'_initial']=pr.initial;inputs[key+'_center']=pr.center
        print('completed condition',condition,flush=True)
    rows_to_csv(ROOT/'per_run.csv',confirmation)
    np.savez_compressed(ROOT/'confirmation_inputs.npz',**inputs)
    summaries,comparisons=summarize(confirmation,selected)
    result={'study':P['study'],'protocol_sha256':hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),
       'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'environment':environment,'development_fits':len(development),'confirmation_fits':len(confirmation),
       'independent_confirmation_base_problems':72,'confirmation_coordinate_representations':144,
       'diagnostic_trajectory_fits':validation['diagnostic_trajectory_runs'],
       'selected':selected,'summaries':summaries,'paired_comparisons':comparisons,'validation':validation,
       'total_measured_fit_seconds':sum(r['total_seconds'] for r in development+confirmation),
       'wall_seconds':time.perf_counter()-started,
       'limitations':['Exact analytic Hessian is supplied; acquiring it from a real model is not timed.',
          'Maximum generalized eigenvalue is also known through an included eigensolve for LR normalization. This is an oracle mechanism experiment.',
          'Initial-loss-relative target and independent development tuning are used; no optimum is provided to update algorithms.',
          'For failed methods, consumed wall time is not a time to successful accuracy.',
          'Aligned and rotated views of a case are dependent; methods and tuning repeats are not additional independent data.',
          'CPU timings are local implementation observations, not a universal complexity claim; submillisecond runs are sensitive to noise.',
          'Cellwise confidence intervals are descriptive without a simultaneous multiple-comparison correction.']}
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'development_fits':len(development),'confirmation_fits':len(confirmation),'measured_fit_seconds':result['total_measured_fit_seconds'],'wall_seconds':result['wall_seconds'],'validation':validation},indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
