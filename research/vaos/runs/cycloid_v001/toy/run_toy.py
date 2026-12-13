"""Cycloid interpretations on small original objectives; all outputs are measured.

Run: OPENBLAS_NUM_THREADS=1 python run_toy.py
Protocol is frozen separately in protocol.json before execution.
"""
from __future__ import annotations
import csv, json, hashlib, math, os, platform, time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits, threadpool_info

ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT/'protocol.json').read_text())

def task(name, seed):
    task_id = P['tasks'].index(name)
    rng = np.random.default_rng(np.random.SeedSequence([853791, task_id, seed]))
    if name.startswith('quadratic'):
        k = int(name.split('_k')[1]); angle = rng.uniform(-np.pi,np.pi)
        R = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        H = R @ np.diag([1.,k]) @ R.T
        center = rng.uniform(-1.,1.,2)
        direction = rng.normal(size=2); direction /= np.linalg.norm(direction)
        w0 = center + 2*direction
        def fg(w):
            d = w-center; g = H@d
            return .5*float(d@g), g
        return fg,w0,1e-4,center
    if name == 'rosenbrock':
        w0 = np.array([rng.uniform(-1.6,-.8), rng.uniform(.5,1.5)])
        def fg(w):
            x,y=w; d=y-x*x
            return 100*d*d+(1-x)**2, np.array([-400*x*d+2*(x-1),200*d])
        return fg,w0,1e-4,np.ones(2)
    x = np.linspace(-1.5,1.5,129)
    truth = np.array([.3,-.2])+rng.uniform(-.06,.06,2)
    target = np.maximum(x+truth[0],0)-.7*np.maximum(-x+truth[1],0)
    w0 = np.array([-.7,.6])+rng.uniform(-.08,.08,2)
    def fg(w):
        z1=x+w[0];z2=-x+w[1]
        residual=np.maximum(z1,0)-.7*np.maximum(z2,0)-target
        grad=np.array([np.mean(residual*(z1>0)), -.7*np.mean(residual*(z2>0))])
        return .5*float(np.mean(residual**2)),grad
    return fg,w0,.1,truth

def invert_coordinate(w, rho=.5):
    z=np.array(w,dtype=float,copy=True)
    for _ in range(12):
        z -= (z-rho*np.sin(z)-w)/(1-rho*np.cos(z))
    return z

def schedules(T):
    q=np.linspace(0,1,T)
    theta=np.array([0. if u==0 else np.pi if u==1 else brentq(lambda z:z-np.sin(z)-np.pi*u,0,np.pi) for u in q])
    a=1+np.cos(np.pi*q); b=1+np.cos(theta)
    return {'schedule_theta':a/a.mean(),'schedule_x':b/b.mean()}
SCHEDULE=schedules(P['steps'])

def run(name, seed, method, eta, save_trace=False):
    fg,w0,target,_ = task(name,seed)
    w=w0.copy(); z=invert_coordinate(w); v=np.zeros_like(w)
    L0,_=fg(w); hit=P['steps']+1; hit_seconds=None; failed=False
    path=[w.copy()]; losses=[L0]
    clock=time.perf_counter()
    for t in range(P['steps']):
        L,g=fg(w)
        if not np.isfinite(L) or L>1e16 or np.linalg.norm(w)>1e8:
            failed=True;break
        if method.startswith('loss_cycloid'):
            rho=.5 if method.endswith('r05') else 1.
            w -= eta*(1-rho*np.cos(L/L0))*g
        elif method=='coordinate_cycloid_r05':
            z -= eta*(1-.5*np.cos(z))*g
            w=z-.5*np.sin(z)
        elif method=='momentum09':
            v=.9*v+g;w-=eta*v
        elif method in SCHEDULE:
            w-=eta*SCHEDULE[method][t]*g
        else:
            w-=eta*g
        newL,_=fg(w)
        if hit==P['steps']+1 and newL/L0<=target:
            hit=t+1;hit_seconds=time.perf_counter()-clock
        if save_trace:
            path.append(w.copy());losses.append(float(newL))
    elapsed=time.perf_counter()-clock
    finalL,_=fg(w)
    if failed or not np.isfinite(finalL):finalL=float('inf')
    row={'task':name,'seed':seed,'method':method,'lr':eta,'initial_loss':L0,'final_loss':finalL,
         'relative_loss':finalL/L0,'target_ratio':target,'hit_step':hit,'hit_seconds':hit_seconds or '',
         'success':int(hit<=P['steps']),'diverged':int(failed),'elapsed_seconds':elapsed,
         'capped_hit_seconds':hit_seconds if hit_seconds is not None else elapsed,
         'initial_w0':w0[0],'initial_w1':w0[1],'final_w0':w[0],'final_w1':w[1]}
    if save_trace:return row,np.array(path),np.array(losses)
    return row

def matching_validation():
    validations=[]
    maxgrad=0.;maxmatch=0.;maxinit=0.
    for name in P['tasks']:
        for seed in [16,31,47]:
            fg,w0,_,_=task(name,seed)
            _,g=fg(w0)
            eps=1e-6
            numeric=np.array([(fg(w0+eps*np.eye(2)[j])[0]-fg(w0-eps*np.eye(2)[j])[0])/(2*eps) for j in range(2)])
            err=float(np.max(abs(numeric-g))/(1+np.max(abs(g))))
            maxgrad=max(maxgrad,err)
            z=invert_coordinate(w0)
            maxinit=max(maxinit,float(np.max(abs(z-.5*np.sin(z)-w0))))
            eta=P['learning_rate_grid'][name][0]
            for rho in [.5,1.]:
                a=w0.copy();b=w0.copy();L0=fg(w0)[0]
                for _ in range(60):
                    La,ga=fg(a)
                    # Explicit derivative of transformed objective in one path.
                    transformed_gradient=ga-rho*np.cos(La/L0)*ga
                    a=a-eta*transformed_gradient
                    Lb,gb=fg(b)
                    # Independently express a scalar variable-learning-rate path.
                    rate=eta*(1-rho*math.cos(float(Lb/L0)))
                    b=b-rate*gb
                    maxmatch=max(maxmatch,float(np.max(abs(a-b))))
    ggrav=9.81; X=1.;Y=1.
    theta=brentq(lambda t:(t-np.sin(t))/(1-np.cos(t))-X/Y,1e-7,np.pi)
    radius=Y/(1-np.cos(theta))
    t_analytic=theta*np.sqrt(radius/ggrav)
    # Direct parametric time integrand with nonsingular endpoint limit.
    def dt(t):
        if abs(t)<1e-7:return np.sqrt(radius/ggrav)
        dx=radius*(1-np.cos(t));dy=radius*np.sin(t);depth=radius*(1-np.cos(t))
        return np.sqrt(dx*dx+dy*dy)/np.sqrt(2*ggrav*depth)
    t_num,quad_err=quad(dt,0,theta,epsabs=1e-12,epsrel=1e-12)
    t_line=np.sqrt(2/ggrav)*np.hypot(X,Y)/np.sqrt(Y)
    overdamped=[]
    for epsilon in [1e-1,1e-2,1e-3,1e-4]:
        endpoint=np.pi-epsilon
        numerical,estimated=quad(lambda t:2*np.tan(t/2),0,endpoint,epsabs=1e-10,epsrel=1e-10)
        analytic=-4*np.log(np.cos(endpoint/2))
        # The straight segment uses exactly the same truncated endpoint.
        xp=endpoint-np.sin(endpoint);yp=1-np.cos(endpoint)
        straight=(xp*xp+yp*yp)/yp
        overdamped.append({'epsilon':epsilon,'endpoint_theta':endpoint,'cycloid_overdamped_time':numerical,
           'analytic_overdamped_time':analytic,'quadrature_estimated_error':estimated,
           'same_endpoint_straight_overdamped_time':straight})
    # Exact cycloid parameterization has a zero Jacobian at z=0.
    z=0.;w=z-np.sin(z);before=.5*(w-1)**2
    for _ in range(100):
        gradient=(w-1)*(1-np.cos(z));z-=.1*gradient;w=z-np.sin(z)
    result={'finite_difference_gradient_max_relative_error':maxgrad,
            'loss_transform_vs_scalar_lr_max_abs_parameter_difference':maxmatch,
            'coordinate_initialization_max_abs_difference':maxinit,
            'physical':{'X_m':X,'Y_down_m':Y,'gravity_m_per_s2':ggrav,'theta_radians':theta,
              'radius_m':radius,'cycloid_time_analytic_s':t_analytic,'cycloid_time_quadrature_s':t_num,
              'quadrature_estimated_absolute_error_s':quad_err,'straight_time_s':t_line,
              'physical_time_reduction_fraction':1-t_analytic/t_line,
              'caveat':'Known-endpoint physical constrained-path comparison, not gradient optimization evidence.'},
            'semicycloid_contrast':{'radius_a':1.,'X':float(np.pi),'Y_down':2.,'gravity_g':ggrav,
               'gravity_cycloid_seconds':float(np.pi/np.sqrt(ggrav)),
               'gravity_straight_seconds':float(np.sqrt(np.pi**2+4)/np.sqrt(ggrav)),
               'gravity_relative_time_reduction':float(1-np.pi/np.sqrt(np.pi**2+4)),
               'overdamped_mobility_k':1.,'straight_overdamped_time':float((np.pi**2+4)/2),
               'cycloid_overdamped_time_at_exact_endpoint':'infinite',
               'near_endpoint_quadratures':overdamped,
               'units':'For overdamped diagnostic use a in arbitrary length units and mobility k in length/time; a=k=1. Gravity diagnostic uses a=1 m and g=9.81 m/s^2.'},
            'exact_coordinate_stall':{'rho':1.,'z0':0.,'w0':0.,'target_w':1.,'steps':100,'eta':.1,
              'initial_original_loss':before,'final_original_loss':.5*(w-1)**2,'final_original_gradient':w-1,
              'final_parameter_gradient':(w-1)*(1-np.cos(z))}}
    result['checks_pass']=bool(maxgrad<1e-6 and maxmatch<1e-10 and maxinit<1e-12 and abs(t_num-t_analytic)<1e-10)
    return result

def main():
    started=time.perf_counter()
    environment={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
       'platform':platform.platform(),'blas':threadpool_info(),'dtype':'float64','batch':'analytic quadratics/Rosenbrock; 129 full-batch data points for ReLU'}
    try:
        cpuinfo=Path('/proc/cpuinfo').read_text().splitlines()
        environment['cpu_model']=next(x.split(':',1)[1].strip() for x in cpuinfo if x.startswith('model name'))
        environment['observed_cpu_MHz']=float(next(x.split(':',1)[1].strip() for x in cpuinfo if x.startswith('cpu MHz')))
    except Exception:pass
    development=[];selected={};confirmation=[]
    recover=os.environ.get('TOY_SUMMARIZE_ONLY')=='1'
    validation=matching_validation()
    assert validation['checks_pass'],validation
    if recover:
        def read_rows(name):
            with (ROOT/name).open() as f:rows=list(csv.DictReader(f))
            for r in rows:
                for k in r:
                    if k in ['task','method'] or r[k]=='':continue
                    r[k]=int(r[k]) if k in ['seed','hit_step','success','diverged'] else float(r[k])
            return rows
        development=read_rows('development.csv');confirmation=read_rows('per_run.csv')
        selected=json.loads((ROOT/'checkpoint_selected.json').read_text())
    for name in ([] if recover else P['tasks']):
        selected[name]={}
        for method in P['methods']:
            choices=[]
            for eta in P['learning_rate_grid'][name]:
                rows=[run(name,seed,method,eta) for seed in P['development_seeds']]
                development.extend(rows)
                score=float(np.median([r['relative_loss'] for r in rows]))
                choices.append((score,eta))
            score,eta=min(choices)
            selected[name][method]={'lr':eta,'development_median_relative_loss':score}
            confirmation.extend(run(name,seed,method,eta) for seed in P['confirmation_seeds'])
        print('finished',name,flush=True)
        (ROOT/'checkpoint_selected.json').write_text(json.dumps(selected,indent=2))
    for filename,rows in [('development.csv',development),('per_run.csv',confirmation)]:
        with (ROOT/filename).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    summaries=[]
    for name in P['tasks']:
        baseline=[r for r in confirmation if r['task']==name and r['method']=='gd']
        for method in P['methods']:
            rows=[r for r in confirmation if r['task']==name and r['method']==method]
            hit=np.array([r['hit_step'] for r in rows]);basehit=np.array([r['hit_step'] for r in baseline])
            summaries.append({'task':name,'method':method,'selected_lr':selected[name][method]['lr'],
               'n':len(rows),'successes':sum(r['success'] for r in rows),'diverged':sum(r['diverged'] for r in rows),
               'median_censored_hit_step':float(np.median(hit)),
               'median_relative_final_loss':float(np.median([r['relative_loss'] for r in rows])),
               'median_runtime_ms':1000*float(np.median([r['elapsed_seconds'] for r in rows])),
               'min_runtime_ms':1000*min(r['elapsed_seconds'] for r in rows),
               'max_runtime_ms':1000*max(r['elapsed_seconds'] for r in rows),
               'at_least_20pct_fewer_steps_than_gd_and_success':int(sum((hit<=.8*basehit)&(hit<=P['steps']))),
               'strictly_faster_steps_than_gd_and_success':int(sum((hit<basehit)&(hit<=P['steps']))),
               'median_relative_loss_ratio_to_gd':None if any(min(r['relative_loss'],b['relative_loss'])<1e-20 for r,b in zip(rows,baseline)) else float(np.median([r['relative_loss']/b['relative_loss'] for r,b in zip(rows,baseline)])),
               'final_loss_ratio_display_rule':'Not reported when either paired relative loss falls below 1e-20; roundoff-floor ratios are not interpretable.'})
    traces={}
    for name in ([] if recover else P['tasks']):
        fg,w0,target,opt=task(name,100)
        traces[name+'_optimum']=opt
        for method in P['methods']:
            row,path,loss=run(name,100,method,selected[name][method]['lr'],True)
            traces[name+'_'+method+'_path']=path;traces[name+'_'+method+'_loss']=loss
    if not recover:np.savez_compressed(ROOT/'trajectories.npz',**traces)
    report={'study':'cycloid-toy-v001','protocol_sha256':hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),
      'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'environment':environment,
      'development_runs':len(development),'confirmation_runs':len(confirmation),'trajectory_reruns':len(P['tasks'])*len(P['methods']),
      'summaries':summaries,'selected':selected,'validation':validation,
      'elapsed_current_invocation_seconds':time.perf_counter()-started,
      'sum_training_fit_seconds':sum(r['elapsed_seconds'] for r in development+confirmation),
      'summary_recovered_without_refitting':recover,
      'limitations':['Only five synthetic objective families and 24 confirmation starts per family.',
        'LR grid is equal-size but small, so this is a budgeted tuning comparison, not globally optimized optimizer comparison.',
        'CPU timings include Python and original-objective monitoring overhead; interpret as local implementation costs.',
        'All 600 updates are run even after first hitting a target; first-hit speed does not imply persistent accuracy.',
        'Known-optimum and noiseless objectives do not establish deep-network speedup.']}
    (ROOT/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'development_runs':len(development),'confirmation_runs':len(confirmation),'summed_fit_seconds':report['sum_training_fit_seconds'],'validation':validation},indent=2),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
