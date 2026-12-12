"""ReLU curvature/inertia study. Serial wall-budgeted fits, float64, BLAS1.

Run --stage development, then --stage confirmation, then --stage summarize.
All optimizer work and validation monitoring are charged to the wall budget.
Use fixed_steps for deterministic replay of a saved in-budget state.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
import argparse,csv,hashlib,json,platform,time
from pathlib import Path
import numpy as np
import scipy
from scipy.linalg import cho_factor,cho_solve,LinAlgError
from scipy.stats import beta
from threadpoolctl import threadpool_info,threadpool_limits
import reference_network_v001 as reference

ROOT=Path(__file__).resolve().parent
PROTOCOL=json.loads((ROOT/'protocol.json').read_text())
METHODS=PROTOCOL['methods']
TASKS=PROTOCOL['fixed_task_types']
CONTROLS=PROTOCOL['controls']
CANDIDATES=PROTOCOL['curvature_candidates']
WIDTH=24


def flatten(params):
    return np.concatenate([p.ravel() for p in params])


def unpack(w,d):
    q=d*WIDTH
    return w[:q].reshape(d,WIDTH),w[q:q+WIDTH],w[q+WIDTH:q+2*WIDTH],w[-1]


def predict(w,x):
    W,b,v,c=unpack(w,x.shape[1])
    return np.maximum(x@W+b,0.)@v+c


def loss_gradient(w,x,y):
    W,b,v,c=unpack(w,x.shape[1])
    h=np.maximum(x@W+b,0.)
    a=(h>0.)*v[None,:]
    r=h@v+c-y
    loss=float(np.mean(r*r))
    rscale=2*r/len(y)
    back=rscale[:,None]*a
    grad=np.concatenate([(x.T@back).ravel(),back.sum(axis=0),h.T@rscale,np.array([rscale.sum()])])
    return loss,grad,(h,a,r)


def jacobian(w,x,cache=None):
    if cache is None:
        W,b,v,c=unpack(w,x.shape[1]);h=np.maximum(x@W+b,0.);a=(h>0.)*v[None,:]
    else:h,a,_=cache
    return np.concatenate([(x[:,:,None]*a[:,None,:]).reshape(len(x),-1),a,h,np.ones((len(x),1))],axis=1)


def diagonal_gn(x,cache):
    h,a,_=cache
    return (2/len(x))*np.concatenate([((x*x).T@(a*a)).ravel(),np.sum(a*a,axis=0),np.sum(h*h,axis=0),np.array([len(x)])])


def gauss_newton(w,x,cache=None):
    J=jacobian(w,x,cache)
    return (2/len(x))*(J.T@J)


def prepare(task,seed):
    xs,ys,normalization=reference.make_data(task,seed)
    w0=flatten(reference.init_params(xs[0].shape[1],seed,task))
    return xs,ys,w0,normalization


def armijo(w,loss,grad,direction,x,y,initial_step,max_trials=12):
    slope=float(grad@direction)
    if not np.isfinite(slope) or slope>=0:
        return w,loss,0.,0,False
    eta=initial_step
    for attempt in range(max_trials):
        proposed=w+eta*direction
        residual=predict(proposed,x)-y
        trial=float(np.mean(residual*residual))
        if np.isfinite(trial) and trial<=loss+1e-4*eta*slope:
            return proposed,trial,eta,attempt+1,True
        eta*=.5
    return w,loss,0.,max_trials,False


def fit(task,seed,method,config,repeat=0,budget=None,prepared=None,
        fixed_steps=None,clock=time.perf_counter,debug=False):
    if prepared is None:prepared=prepare(task,seed)
    xs,ys,w0,normalization=prepared
    budget=PROTOCOL['budget_seconds'] if budget is None else float(budget)
    deadline=np.inf if fixed_steps is not None else budget
    max_iterations=int(fixed_steps) if fixed_steps is not None else PROTOCOL['max_iterations']
    start=clock()
    w=w0.copy()
    velocity=np.zeros_like(w);adam_m=np.zeros_like(w);adam_v=np.zeros_like(w)
    factor=None;damping=np.nan;force_refresh=True;fail_streak=0
    counters={'gradient_evaluations':0,'curvature_builds':0,'cholesky_factors':0,'linear_solves':0,
              'line_search_evaluations':0,'line_search_rejections':0,'line_search_failures':0,
              'momentum_resets':0,'iterations_attempted':0,'iterations_completed':0,'accepted_updates':0}
    last_time=0.;hit_time=None;hit_step=None;curves=[];history=[]
    trace_next=.01;curvature_seconds=0.;last_step_size=0.
    status='budget';bad=False
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        loss,grad,cache=loss_gradient(w,xs[0],ys[0])
        counters['gradient_evaluations']+=1
        val=float(np.mean((predict(w,xs[1])-ys[1])**2))
        initial_loss,initial_val=loss,val
        elapsed=clock()-start
        if elapsed<=deadline:
            last_time=elapsed
            if val<=.1:hit_time=elapsed;hit_step=0
        curves.append({'step':0,'elapsed_seconds':elapsed,'train_mse':loss,'validation_mse':val,'committed':int(elapsed<=deadline)})
        if debug:history.append(w.copy())
        if elapsed>deadline:status='budget_before_first_update'
        for iteration in range(max_iterations):
            if clock()-start>=deadline:break
            if not np.isfinite(loss) or loss>1e12 or not np.all(np.isfinite(grad)):
                status='nonfinite';bad=True;break
            if np.max(np.abs(grad))<=1e-10:
                status='gradient_tolerance';break
            counters['iterations_attempted']+=1
            direction=None
            if method=='gd' or method=='gd_armijo':direction=-grad
            elif method=='momentum':
                velocity=.9*velocity+grad;direction=-velocity
            elif method=='adam':
                adam_m=.9*adam_m+.1*grad
                adam_v=.999*adam_v+.001*grad*grad
                direction=-(adam_m/(1-.9**(iteration+1)))/(np.sqrt(adam_v/(1-.999**(iteration+1)))+1e-8)
            else:
                if method=='diag_gn':
                    curvature_start=clock()
                    diag=diagonal_gn(xs[0],cache)
                    damping=config*float(diag.mean())+1e-8
                    direction=-grad/(diag+damping)
                    counters['curvature_builds']+=1
                    curvature_seconds+=clock()-curvature_start
                else:
                    if method=='full_gn' or force_refresh or iteration%10==0:
                        curvature_start=clock()
                        G=gauss_newton(w,xs[0],cache)
                        damping=config*float(np.trace(G))/len(w)+1e-8
                        G.flat[::len(w)+1]+=damping
                        counters['curvature_builds']+=1
                        try:factor=cho_factor(G,lower=True,check_finite=False)
                        except (LinAlgError,ValueError):
                            status='solver_failure';bad=True;break
                        counters['cholesky_factors']+=1
                        curvature_seconds+=clock()-curvature_start
                        force_refresh=False
                    direction=-cho_solve(factor,grad,check_finite=False)
                    counters['linear_solves']+=1
                    if method=='cached_gn_momentum':
                        proposed_direction=direction+.9*velocity
                        if float(grad@proposed_direction)<0:direction=proposed_direction
                        else:counters['momentum_resets']+=1
            needs_line_search=method=='gd_armijo' or method in CANDIDATES
            if needs_line_search:
                initial_eta=config if method=='gd_armijo' else 1.
                proposed,trial,eta,trials,accepted=armijo(w,loss,grad,direction,xs[0],ys[0],initial_eta)
                counters['line_search_evaluations']+=trials
                counters['line_search_rejections']+=trials-int(accepted)
                if not accepted:
                    counters['line_search_failures']+=1
                    fail_streak+=1;force_refresh=True
                else:fail_streak=0
            else:
                eta=config;proposed=w+eta*direction;accepted=True
            trial_loss,trial_grad,trial_cache=loss_gradient(proposed,xs[0],ys[0])
            counters['gradient_evaluations']+=1
            trial_val=float(np.mean((predict(proposed,xs[1])-ys[1])**2))
            elapsed=clock()-start
            # The final training and validation evaluation is charged BEFORE commit.
            if elapsed>deadline:
                status='budget';break
            if not np.isfinite(trial_loss) or trial_loss>1e12 or not np.isfinite(trial_val):
                status='nonfinite';bad=True;break
            displacement=proposed-w
            w=proposed;loss=trial_loss;grad=trial_grad;cache=trial_cache;val=trial_val
            last_time=elapsed;last_step_size=eta
            counters['iterations_completed']+=1
            counters['accepted_updates']+=int(accepted)
            if method=='cached_gn_momentum':
                velocity=displacement.copy() if accepted else np.zeros_like(w)
            if hit_time is None and val<=.1:
                hit_time=elapsed;hit_step=counters['iterations_completed']
                curves.append({'step':counters['iterations_completed'],'elapsed_seconds':elapsed,'train_mse':loss,'validation_mse':val,'committed':1})
            if elapsed>=trace_next:
                curves.append({'step':counters['iterations_completed'],'elapsed_seconds':elapsed,'train_mse':loss,'validation_mse':val,'committed':1})
                trace_next=elapsed+.01
            if debug:history.append(w.copy())
            if fail_streak>=3:
                status='line_search_stall';break
        else:status='fixed_steps' if fixed_steps is not None else 'iteration_guard'
    wall_seconds=clock()-start
    curves.append({'step':counters['iterations_completed'],'elapsed_seconds':last_time,'train_mse':loss,'validation_mse':val,'committed':int(last_time>0)})
    test=float(np.mean((predict(w,xs[2])-ys[2])**2))
    actual_train=float(np.mean((predict(w,xs[0])-ys[0])**2))
    actual_val=float(np.mean((predict(w,xs[1])-ys[1])**2))
    if bad:
        hit_time=None;hit_step=None
        score_test=score_val=1e12
    else:score_test=test;score_val=actual_val
    row={'task':task,'seed':seed,'repeat':repeat,'method':method,'configuration':float(config),
        'parameter_count':len(w),'budget_seconds':budget,'initial_train_mse':initial_loss,
        'initial_validation_mse':initial_val,'final_train_mse':actual_train,'final_validation_mse':actual_val,
        'final_test_mse':test,'scored_test_mse':score_test,'scored_validation_mse':score_val,
        'hit':int(hit_time is not None),'hit_seconds':hit_time,'capped_hit_seconds':budget if hit_time is None else hit_time,
        'hit_step':hit_step,'wall_seconds':wall_seconds,'last_committed_seconds':last_time,
        'overshoot_seconds':max(0.,wall_seconds-budget),'status':status,'numerical_failure':int(bad),
        'last_damping':None if not np.isfinite(damping) else damping,'curvature_build_seconds':curvature_seconds,
        'last_step_size':last_step_size,**counters,**normalization}
    return row,w,curves,history


def write_csv(path,rows):
    if not rows:return
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def read_csv(path):return list(csv.DictReader(open(path)))


def warmup():
    prepared=prepare('interaction8',989898)
    for method in METHODS:
        fit('interaction8',989898,method,PROTOCOL['configurations'][method][1],prepared=prepared,fixed_steps=5)


def development():
    rows=[];sequence=0
    warmup()
    for task_id,task in enumerate(TASKS):
        for seed in PROTOCOL['development_seeds']:
            prepared=prepare(task,seed)
            cases=[(m,c) for m in METHODS for c in PROTOCOL['configurations'][m]]
            order=np.random.default_rng(np.random.SeedSequence([730119,task_id,seed])).permutation(len(cases))
            for idx in order:
                method,config=cases[idx]
                row,_,_,_=fit(task,seed,method,config,prepared=prepared)
                row['phase']='development';row['execution_order']=sequence;sequence+=1;rows.append(row)
            write_csv(ROOT/'development.csv',rows)
            print(f'development {task} seed{seed} rows={len(rows)}',flush=True)
    selections={};best_control={}
    for task in TASKS:
        selections[task]={}
        for method in METHODS:
            scores=[]
            for config in PROTOCOL['configurations'][method]:
                rr=[r for r in rows if r['task']==task and r['method']==method and r['configuration']==config]
                scores.append((float(np.median([r['capped_hit_seconds'] for r in rr])),
                               float(np.median([r['scored_validation_mse'] for r in rr])),config))
            sec,error,chosen=min(scores)
            selections[task][method]={'configuration':chosen,'median_capped_hit_seconds':sec,
                 'median_final_validation_mse':error,'grid_scores':[{'config':c,'time':a,'validation':v} for a,v,c in scores]}
        best_control[task]=min(CONTROLS,key=lambda m:(selections[task][m]['median_capped_hit_seconds'],selections[task][m]['median_final_validation_mse'],m))
    (ROOT/'selection.json').write_text(json.dumps({'selected':selections,'best_control':best_control},indent=2))
    (ROOT/'selection.sha256').write_text(hashlib.sha256((ROOT/'selection.json').read_bytes()).hexdigest()+'  selection.json\n')
    print('DEVELOPMENT COMPLETE',flush=True)


def confirmation():
    selection=json.loads((ROOT/'selection.json').read_text())
    rows=[];curves=[];sequence=0
    saved=ROOT/'saved_models';saved.mkdir(exist_ok=True)
    warmup()
    for task_id,task in enumerate(TASKS):
        weights={}
        for seed in PROTOCOL['confirmation_seeds']:
            prepared=prepare(task,seed)
            for repeat in range(PROTOCOL['confirmation_timing_repeats']):
                order=np.random.default_rng(np.random.SeedSequence([651201,task_id,seed,repeat])).permutation(METHODS)
                for method in order:
                    config=selection['selected'][task][method]['configuration']
                    row,w,curve,_=fit(task,seed,method,config,repeat=repeat,prepared=prepared)
                    row['phase']='confirmation';row['execution_order']=sequence;sequence+=1;rows.append(row)
                    for c in curve:c.update({'task':task,'seed':seed,'repeat':repeat,'method':method})
                    curves.extend(curve)
                    weights[f'{method}__{seed}__{repeat}']=w
            if (seed-PROTOCOL['confirmation_seeds'][0]+1)%4==0:
                write_csv(ROOT/'confirmation.csv',rows)
                print(f'confirmation {task} seed{seed} rows={len(rows)}',flush=True)
        np.savez_compressed(saved/(task+'.npz'),**weights)
        write_csv(ROOT/'confirmation.csv',rows);write_csv(ROOT/'curves.csv',curves)
    print('CONFIRMATION COMPLETE',flush=True)


def summarize():
    rows=read_csv(ROOT/'confirmation.csv')
    selection=json.loads((ROOT/'selection.json').read_text())
    aggregated={};case_rows=[]
    for task in TASKS:
        for seed in PROTOCOL['confirmation_seeds']:
            for method in METHODS:
                rr=[r for r in rows if r['task']==task and int(r['seed'])==seed and r['method']==method]
                assert len(rr)==2
                times=[float(r['capped_hit_seconds']) for r in rr]
                entry={'task':task,'seed':seed,'method':method,'capped_hit_seconds':float(np.median(times)),
                    'test_mse':float(np.median([float(r['scored_test_mse']) for r in rr])),
                    'train_mse':float(np.median([float(r['final_train_mse']) for r in rr])),
                    'validation_mse':float(np.median([float(r['scored_validation_mse']) for r in rr])),
                    'hit':int(all(int(r['hit']) for r in rr)),
                    'median_completed_updates':float(np.median([float(r['iterations_completed']) for r in rr])),
                    'median_hit_step':None if not all(int(r['hit']) for r in rr) else float(np.median([float(r['hit_step']) for r in rr])),
                    'failure':int(any(int(r['numerical_failure']) for r in rr)),
                    'time_repeat_absolute_spread':float(max(times)-min(times))}
                aggregated[(task,seed,method)]=entry;case_rows.append(entry)
    write_csv(ROOT/'case_results.csv',case_rows)
    summary={};blocks=[]
    for method in METHODS:
        paired=[];errors=[];method_cases=[c for c in case_rows if c['method']==method]
        method_blocks=[]
        for seed in PROTOCOL['confirmation_seeds']:
            tr=[];er=[];hits=basehits=0;fail=False
            for task in TASKS:
                r=aggregated[(task,seed,method)];b=aggregated[(task,seed,selection['best_control'][task])]
                ratio=(r['capped_hit_seconds']+1e-6)/(b['capped_hit_seconds']+1e-6)
                errorratio=max(r['test_mse'],1e-15)/max(b['test_mse'],1e-15)
                tr.append(ratio);er.append(errorratio);paired.append(ratio);errors.append(errorratio)
                hits+=r['hit'];basehits+=b['hit'];fail=fail or bool(r['failure'])
            tgeo=float(np.exp(np.mean(np.log(tr))));egeo=float(np.exp(np.mean(np.log(er))))
            success=bool(tgeo<=.8 and egeo<=1 and hits>=basehits and not fail)
            block={'method':method,'seed':seed,'geometric_time_ratio':tgeo,'geometric_test_error_ratio':egeo,
                   'candidate_hits':hits,'baseline_hits':basehits,'success':int(success)}
            blocks.append(block);method_blocks.append(block)
        k=sum(r['success'] for r in method_blocks);n=len(method_blocks);alpha=.05/4
        lower=0. if k==0 else float(beta.ppf(alpha,k,n-k+1))
        upper=1. if k==n else float(beta.ppf(1-alpha,k+1,n-k))
        verdict='PASS' if lower>.5 else 'FAIL' if upper<.5 else 'UNCERTAIN'
        per_task={}
        for task in TASKS:
            cc=[c for c in method_cases if c['task']==task]
            per_task[task]={'median_test_mse':float(np.median([c['test_mse'] for c in cc])),
                 'median_capped_hit_seconds':float(np.median([c['capped_hit_seconds'] for c in cc])),
                 'hits_both_repeats':sum(c['hit'] for c in cc),
                 'median_completed_updates':float(np.median([c['median_completed_updates'] for c in cc]))}
        summary[method]={'role':'candidate' if method in CANDIDATES else 'control','cases':len(method_cases),
             'hits_both_repeats':sum(c['hit'] for c in method_cases),
             'paired_capped_time_ratio_median':float(np.median(paired)),
             'paired_test_mse_ratio_median':float(np.median(errors)),
             'seed_block_time_ratio_median':float(np.median([b['geometric_time_ratio'] for b in method_blocks])),
             'seed_block_error_ratio_median':float(np.median([b['geometric_test_error_ratio'] for b in method_blocks])),
             'successful_seed_blocks':k,'n_seed_blocks':n,'adjusted_one_sided_lower':lower,'adjusted_one_sided_upper':upper,
             'verdict':verdict if method in CANDIDATES else 'CONTROL','per_task':per_task}
    write_csv(ROOT/'seed_blocks.csv',blocks)
    (ROOT/'summary.json').write_text(json.dumps({'best_control':selection['best_control'],'methods':summary},indent=2))
    write_csv(ROOT/'comparison.csv',[{'method':m,**{k:v for k,v in info.items() if k!='per_task'}} for m,info in summary.items()])
    diagnostics={'confirmation_records':len(rows),'cases':len(case_rows),'seed_blocks':24,
       'maximum_wall_seconds':max(float(r['wall_seconds']) for r in rows),
       'maximum_overshoot_seconds':max(float(r['overshoot_seconds']) for r in rows),
       'p95_overshoot_seconds':float(np.quantile([float(r['overshoot_seconds']) for r in rows],.95)),
       'max_committed_seconds':max(float(r['last_committed_seconds']) for r in rows),
       'numerical_failures':sum(int(r['numerical_failure']) for r in rows),
       'line_search_failures':sum(int(r['line_search_failures']) for r in rows),
       'momentum_resets':sum(int(r['momentum_resets']) for r in rows),
       'status_counts':{s:sum(r['status']==s for r in rows) for s in sorted(set(r['status'] for r in rows))}}
    (ROOT/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))


def environment():
    cpuinfo=Path('/proc/cpuinfo').read_text() if Path('/proc/cpuinfo').exists() else ''
    return {'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
       'platform':platform.platform(),'dtype':'float64','batch':256,'blas':threadpool_info(),
       'cpu_model':next((r.split(':',1)[1].strip() for r in cpuinfo.splitlines() if r.startswith('model name')),'unavailable'),
       'observed_cpu_mhz':next((r.split(':',1)[1].strip() for r in cpuinfo.splitlines() if r.startswith('cpu MHz')),'unavailable'),
       'clock_locked':False,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'protocol_sha256':hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['development','confirmation','summarize'],required=True)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage=='development':
            (ROOT/'environment.json').write_text(json.dumps(environment(),indent=2));development()
        elif args.stage=='confirmation':confirmation()
        else:summarize()


if __name__=='__main__':main()
