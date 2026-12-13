"""Controlled, small CPU study of four interpretations of cycloid learning.

All computations are float64. Targets are normalized using training data only.
Run: OPENBLAS_NUM_THREADS=1 python nn_experiment.py --workers 4
"""
import os
for _env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_env] = '1'
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy
from scipy.special import expit
from scipy.stats import beta
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parent
ACTIVATIONS = ['relu', 'leaky_relu', 'softplus', 'quadratic_smooth',
               'hermite_matched', 'cycloid_arc', 'cycloid_ease']
OPTIMIZERS = ['momentum', 'loss_cycloid_half', 'loss_cycloid_exact',
              'coordinate_cycloid_half', 'lr_cosine', 'lr_cycloid_x']
METHODS = ACTIVATIONS + OPTIMIZERS
TASKS = ['smooth2', 'hinge2', 'interaction8', 'oscillation2']
WIDTH = 24
A = 0.5


def activation(x, name):
    if name == 'relu':
        return np.maximum(x, 0.0), (x > 0.0).astype(float)
    if name == 'leaky_relu':
        return np.where(x > 0, x, .05*x), np.where(x > 0, 1., .05)
    if name == 'softplus':
        return np.logaddexp(0., 4*x)/4, expit(4*x)
    if name == 'quadratic_smooth':
        s = np.clip((x+A)/(2*A), 0., 1.)
        return np.where(x <= -A, 0., np.where(x >= A, x, A*s*s)), s
    if name == 'hermite_matched':
        left, right = -np.pi*A/2, A
        width = right-left
        s = np.clip((x-left)/width, 0., 1.)
        c3, c2 = width-2*right, 3*right-width
        v = c3*s**3+c2*s**2
        d = (3*c3*s*s+2*c2*s)/width
        return np.where(x <= left, 0., np.where(x >= right, x, v)), d
    if name == 'cycloid_ease':
        s = np.clip((x+A)/(2*A), 0., 1.)
        v = A*s*s + A*(np.cos(2*np.pi*s)-1)/(2*np.pi*np.pi)
        d = s-np.sin(2*np.pi*s)/(2*np.pi)
        return np.where(x <= -A, 0., np.where(x >= A, x, v)), d
    if name == 'cycloid_arc':
        left = -np.pi*A/2
        out = np.maximum(x, 0.)
        deriv = (x >= A).astype(float)
        mask = (x > left) & (x < A)
        b = x[mask]/A + np.pi/2
        theta = b/(1+2/np.pi)
        for _ in range(6):
            theta -= (theta+np.sin(theta)-b)/(1+np.cos(theta))
        out[mask] = A*(1-np.cos(theta))
        deriv[mask] = np.tan(theta/2)
        return out, deriv
    raise ValueError(name)


def target(x, task):
    if task == 'smooth2':
        return np.sin(np.pi*x[:,0]) + .5*np.cos(1.5*np.pi*x[:,1]) + .4*x[:,0]*x[:,1]
    if task == 'hinge2':
        return (np.maximum(x[:,0]+.5*x[:,1]-.2,0)
                -.8*np.maximum(-x[:,0]+.3*x[:,1]-.1,0)
                +.5*np.maximum(x[:,1]+.1,0))
    if task == 'interaction8':
        return (np.sin(.7*np.pi*(x[:,0]+x[:,1]))+.7*x[:,2]*x[:,3]
                +.5*(x[:,4]**2-x[:,5]**2)+.3*np.tanh(2*(x[:,6]-x[:,7])))
    if task == 'oscillation2':
        return np.sin(3*np.pi*x[:,0])*np.cos(2*np.pi*x[:,1])+.3*np.sin(np.pi*(x[:,0]+x[:,1]))
    raise ValueError(task)


def make_data(task, seed):
    d = 8 if task == 'interaction8' else 2
    rng = np.random.default_rng(np.random.SeedSequence([seed, TASKS.index(task), 41091]))
    xs = [rng.uniform(-1, 1, size=(n,d)) for n in (256,256,1024)]
    ys = [target(x,task) for x in xs]
    mean, scale = float(ys[0].mean()), float(ys[0].std())
    ys = [(y-mean)/scale for y in ys]
    return xs, ys, {'target_mean':mean,'target_scale':scale}


def init_params(d, seed, task):
    rng = np.random.default_rng(np.random.SeedSequence([seed,TASKS.index(task),62873]))
    return [rng.normal(size=(d,WIDTH))*np.sqrt(2/d),
            rng.normal(scale=.1,size=WIDTH),
            rng.normal(size=WIDTH)/np.sqrt(WIDTH), np.array([0.])]


def predict(params, x, act):
    w,b,v,c = params
    h,_ = activation(x@w+b, act)
    return h@v+c[0]


def loss_grad(params, x, y, act):
    w,b,v,c = params
    h,dh = activation(x@w+b, act)
    residual = h@v+c[0]-y
    loss = float(np.mean(residual*residual))
    g = 2*residual/len(y)
    pre = g[:,None]*v[None,:]*dh
    return loss, [x.T@pre, pre.sum(axis=0), h.T@g, np.array([g.sum()])]


def inverse_coordinate(w, rho=.5):
    z = w.copy()
    for _ in range(14):
        z -= (z-rho*np.sin(z)-w)/(1-rho*np.cos(z))
    return z


def schedules(steps):
    t = np.linspace(0.,1.,steps)
    cosine = 1+np.cos(np.pi*t)
    # Monotone bisection avoids the zero derivative at theta=0.
    lo = np.zeros(steps)
    hi = np.full(steps,np.pi)
    for _ in range(55):
        middle = (lo+hi)/2
        below = middle-np.sin(middle) < np.pi*t
        lo = np.where(below,middle,lo)
        hi = np.where(below,hi,middle)
    theta = (lo+hi)/2
    theta[0],theta[-1] = 0.,np.pi
    cycloid = 1+np.cos(theta)
    return {'lr_cosine':cosine/cosine.mean(), 'lr_cycloid_x':cycloid/cycloid.mean()}


def fit(task, seed, method, learning_rate, steps=600, keep_curve=True):
    xs,ys,normalization = make_data(task,seed)
    params = init_params(xs[0].shape[1],seed,task)
    act = method if method in ACTIVATIONS else 'relu'
    z = [inverse_coordinate(w) for w in params] if method == 'coordinate_cycloid_half' else None
    velocity = [np.zeros_like(w) for w in params]
    schedule = schedules(steps)[method] if method.startswith('lr_') else None
    initial_loss,_ = loss_grad(params,xs[0],ys[0],act)
    loss_scale = max(initial_loss,1e-15)
    val_first = train_first = steps+1
    val_hit_time = train_hit_time = None
    curve = []
    diverged = False
    start = time.perf_counter()
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for step in range(steps+1):
            loss, grads = loss_grad(params,xs[0],ys[0],act)
            if not np.isfinite(loss) or loss > 1e12:
                diverged = True
                break
            if step % 10 == 0 or step == steps:
                val = float(np.mean((predict(params,xs[1],act)-ys[1])**2))
                elapsed = time.perf_counter()-start
                if train_first == steps+1 and loss <= .1:
                    train_first,train_hit_time = step,elapsed
                if val_first == steps+1 and val <= .1:
                    val_first,val_hit_time = step,elapsed
                if keep_curve:
                    curve.append({'task':task,'seed':seed,'method':method,'step':step,
                                  'train_mse':loss,'validation_mse':val})
            if step == steps:
                break
            if method == 'momentum':
                velocity = [.9*v+g for v,g in zip(velocity,grads)]
                params = [w-learning_rate*v for w,v in zip(params,velocity)]
            elif method == 'coordinate_cycloid_half':
                z = [u-learning_rate*(1-.5*np.cos(u))*g for u,g in zip(z,grads)]
                params = [u-.5*np.sin(u) for u in z]
            else:
                factor = 1.
                if method in ('loss_cycloid_half','loss_cycloid_exact'):
                    rho = .5 if method == 'loss_cycloid_half' else 1.
                    # Stable form of 1-rho*cos(loss/scale).
                    factor = 1-rho + 2*rho*np.sin(loss/(2*loss_scale))**2
                elif schedule is not None:
                    factor = float(schedule[step])
                params = [w-learning_rate*factor*g for w,g in zip(params,grads)]
    seconds = time.perf_counter()-start
    if diverged:
        final_train = final_val = final_test = 1e12
        # Divergence is a failure even if the run briefly passed a threshold.
        train_first = val_first = steps+1
        train_hit_time = val_hit_time = None
    else:
        final_train = float(np.mean((predict(params,xs[0],act)-ys[0])**2))
        final_val = float(np.mean((predict(params,xs[1],act)-ys[1])**2))
        final_test = float(np.mean((predict(params,xs[2],act)-ys[2])**2))
    row = {'task':task,'seed':seed,'method':method,'learning_rate':learning_rate,
           'parameter_count':sum(p.size for p in params),'initial_train_mse':initial_loss,
           'train_mse':final_train,'validation_mse':final_val,'test_mse':final_test,
           'train_hit_step_capped':train_first,'validation_hit_step_capped':val_first,
           'train_hit':int(train_first <= steps),'validation_hit':int(val_first <= steps),
           'train_hit_seconds':train_hit_time,'validation_hit_seconds':val_hit_time,
           'run_seconds':seconds,'diverged':int(diverged),**normalization}
    return row,curve,params


def write_csv(path,rows):
    if not rows: return
    with open(path,'w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_task(task):
    protocol=json.loads((ROOT/'protocol.json').read_text())
    folder=ROOT/'parts'/task
    folder.mkdir(parents=True,exist_ok=True)
    dev,confirm,curves = [],[],[]
    selection={}
    weights={}
    with threadpool_limits(limits=1):
        for method in METHODS:
            scores=[]
            for lr in protocol['learning_rates']:
                selected=[]
                selected_steps=[]
                for seed in protocol['dev_seeds']:
                    row,_,_=fit(task,seed,method,lr,steps=protocol['steps'],keep_curve=False)
                    row['phase']='development'
                    dev.append(row)
                    selected.append(row['validation_mse'])
                    selected_steps.append(row['validation_hit_step_capped'])
                scores.append((float(np.median(selected_steps)),float(np.median(selected)),lr))
            hit_score,score,chosen=min(scores)
            selection[method]={'learning_rate':chosen,'development_median_validation_mse':score,
                               'development_median_capped_hit_step':hit_score,
                               'grid_scores':[{'learning_rate':lr,'capped_step_score':h,'final_mse_score':s} for h,s,lr in scores]}
            # All confirmation settings depend solely on the development records.
            for seed in protocol['confirm_seeds']:
                row,curve,params=fit(task,seed,method,chosen,steps=protocol['steps'])
                row['phase']='confirmation'
                confirm.append(row)
                curves.extend(curve)
                weights[f'{method}__{seed}']=np.concatenate([p.ravel() for p in params])
            print(f'completed {task} {method} lr={chosen}',flush=True)
    write_csv(folder/'development.csv',dev)
    write_csv(folder/'confirmation.csv',confirm)
    write_csv(folder/'curves.csv',curves)
    (folder/'selection.json').write_text(json.dumps(selection,indent=2))
    np.savez_compressed(folder/'weights.npz',**weights)
    return task


def read_csv(path):
    return list(csv.DictReader(open(path)))


def combine():
    for filename in ('development.csv','confirmation.csv','curves.csv'):
        rows=[]
        for task in TASKS:
            rows.extend(read_csv(ROOT/'parts'/task/filename))
        write_csv(ROOT/filename,rows)
    records=read_csv(ROOT/'confirmation.csv')
    lookup={(r['task'],int(r['seed']),r['method']):r for r in records}
    summary={}
    for method in METHODS:
        rs=[r for r in records if r['method']==method]
        paired=[float(r['test_mse'])/float(lookup[(r['task'],int(r['seed']),'relu')]['test_mse']) for r in rs]
        seed_stats=[]
        for seed in range(2001,2017):
            step_ratios=[]
            error_ratios=[]
            for task in TASKS:
                r=lookup[(task,seed,method)]
                b=lookup[(task,seed,'relu')]
                step_ratios.append((float(r['validation_hit_step_capped'])+.5)/(float(b['validation_hit_step_capped'])+.5))
                error_ratios.append(float(r['test_mse'])/float(b['test_mse']))
            speed_geo=float(np.exp(np.mean(np.log(step_ratios))))
            mse_geo=float(np.exp(np.mean(np.log(error_ratios))))
            seed_stats.append({'seed':seed,'capped_step_geomean_ratio':speed_geo,
                               'test_mse_geomean_ratio':mse_geo,
                               'success':bool(speed_geo<=.8 and mse_geo<=1)})
        k=sum(s['success'] for s in seed_stats)
        n=len(seed_stats)
        alpha=.05/8
        low=0. if k==0 else float(beta.ppf(alpha,k,n-k+1))
        high=1. if k==n else float(beta.ppf(1-alpha,k+1,n-k))
        status='PASS' if low>.5 else 'FAIL' if high<.5 else 'UNCERTAIN'
        per_task={}
        for task in TASKS:
            selected=[r for r in rs if r['task']==task]
            per_task[task]={'median_test_mse':float(np.median([float(r['test_mse']) for r in selected])),
                            'validation_hits':sum(int(r['validation_hit']) for r in selected),
                            'median_capped_steps':float(np.median([float(r['validation_hit_step_capped']) for r in selected]))}
        summary[method]={'runs':len(rs),'median_test_mse':float(np.median([float(r['test_mse']) for r in rs])),
            'paired_test_mse_ratio_median':float(np.median(paired)),
            'validation_hits':sum(int(r['validation_hit']) for r in rs),
            'median_capped_validation_steps':float(np.median([float(r['validation_hit_step_capped']) for r in rs])),
            'diverged_runs':sum(int(r['diverged']) for r in rs),
            'success_seed_blocks':k,'n_seed_blocks':n,'adjusted_one_sided_lower':low,
            'adjusted_one_sided_upper':high,'screening_verdict':status,
            'seed_blocks':seed_stats,'per_task':per_task}
    selections={task:json.loads((ROOT/'parts'/task/'selection.json').read_text()) for task in TASKS}
    (ROOT/'selected_learning_rates.json').write_text(json.dumps(selections,indent=2))
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
    write_csv(ROOT/'summary.csv',[{'method':m,**{k:v for k,v in s.items() if k not in ('seed_blocks','per_task')}} for m,s in summary.items()])
    return summary


def environment():
    cpuinfo=Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else ''
    model=next((l.split(':',1)[1].strip() for l in cpuinfo.splitlines() if l.startswith('model name')),'unavailable')
    mhz=next((l.split(':',1)[1].strip() for l in cpuinfo.splitlines() if l.startswith('cpu MHz')),'unavailable')
    return {'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
            'platform':platform.platform(),'cpu_model':model,'observed_cpu_mhz':mhz,
            'clock_locked':False,'dtype':'float64','training_batch':256,
            'blas':threadpool_info(),'protocol_sha256':hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--task',choices=TASKS)
    p.add_argument('--combine-only',action='store_true')
    args=p.parse_args()
    if args.combine_only:
        combine(); return
    (ROOT/'environment.json').write_text(json.dumps(environment(),indent=2))
    if args.task:
        run_task(args.task); return
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_task,TASKS))
    combine()
    (ROOT/'run_wall_time.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'workers':args.workers}))
    print('COMPLETED',flush=True)


if __name__=='__main__':
    main()
