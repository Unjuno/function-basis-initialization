"""Independent pre-benchmark numerical, optimizer, and deadline checks."""
from __future__ import annotations
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys
sys.dont_write_bytecode=True
import importlib.util
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from independent_reference import loop_predict,loop_jacobian,residual_gradient_gram
from independent_reference import armijo_reference,SequenceClock

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'network.py'
sys.path.insert(0,str(SOURCE.parent))
spec=importlib.util.spec_from_file_location('curvature_network',SOURCE)
net=importlib.util.module_from_spec(spec)
spec.loader.exec_module(net)


def derivatives_and_solves():
    rows=[]
    for task in net.TASKS:
        xs,ys,w0,_=net.prepare(task,81001)
        x,y=xs[0][:17],ys[0][:17]
        pred=net.predict(w0,x)
        loss,grad,cache=net.loss_gradient(w0,x,y)
        jac=net.jacobian(w0,x,cache)
        jac_uncached=net.jacobian(w0,x)
        gram=net.gauss_newton(w0,x,cache)
        diagonal=net.diagonal_gn(x,cache)
        ref_loss,ref_grad,ref_gram,ref_jac=residual_gradient_gram(w0,x,y)
        fd_jac=np.empty_like(jac)
        fd_grad=np.empty_like(grad)
        for j in range(len(w0)):
            eps=1e-6*(1+abs(w0[j]))
            up=w0.copy();down=w0.copy();up[j]+=eps;down[j]-=eps
            p_up=net.predict(up,x);p_down=net.predict(down,x)
            fd_jac[:,j]=(p_up-p_down)/(2*eps)
            fd_grad[j]=(np.mean((p_up-y)**2)-np.mean((p_down-y)**2))/(2*eps)
        damp=.01*np.trace(gram)/len(w0)+1e-8
        matrix=gram+damp*np.eye(len(w0))
        factor=net.cho_factor(matrix,lower=True,check_finite=False)
        solved=net.cho_solve(factor,grad,check_finite=False)
        independently_solved=np.linalg.solve(matrix,ref_grad)
        W,b,_,_=net.unpack(w0,x.shape[1])
        eigen=np.linalg.eigvalsh(gram)
        rows.append({
            'task':task,'parameters':len(w0),'samples':len(x),
            'min_abs_preactivation':float(np.min(abs(x@W+b))),
            'prediction_vs_scalar_loop_max_abs_error':float(np.max(abs(pred-loop_predict(w0,x)))),
            'jacobian_vs_scalar_loop_max_abs_error':float(np.max(abs(jac-ref_jac))),
            'jacobian_cached_vs_uncached_max_abs_error':float(np.max(abs(jac-jac_uncached))),
            'jacobian_finite_difference_max_abs_error':float(np.max(abs(jac-fd_jac))),
            'gradient_finite_difference_max_scaled_error':float(np.max(abs(grad-fd_grad)/(1+abs(grad)))),
            'gradient_vs_residual_jacobian_max_abs_error':float(np.max(abs(grad-ref_grad))),
            'gram_vs_sum_outer_products_max_abs_error':float(np.max(abs(gram-ref_gram))),
            'diagonal_vs_full_gram_max_abs_error':float(np.max(abs(diagonal-np.diag(gram)))),
            'gram_symmetry_max_abs_error':float(np.max(abs(gram-gram.T))),
            'gram_min_eigenvalue':float(eigen[0]),'gram_max_eigenvalue':float(eigen[-1]),
            'linear_solve_relative_residual':float(np.linalg.norm(matrix@solved-grad)/(1+np.linalg.norm(grad))),
            'linear_solve_max_scaled_reference_error':float(np.max(abs(solved-independently_solved)/(1+abs(independently_solved)))),
            'loss_vs_reference_abs_error':abs(loss-ref_loss),
        })
    return rows


def independent_updates(task,seed,method,config,steps):
    xs,ys,w,_=net.prepare(task,seed)
    w=w.copy();velocity=np.zeros_like(w);first=np.zeros_like(w);second=np.zeros_like(w)
    matrix=None;force_refresh=True;fail_streak=0;resets=0;builds=0
    history=[w.copy()]
    for iteration in range(steps):
        loss,grad,cache=net.loss_gradient(w,xs[0],ys[0])
        if np.max(abs(grad))<=1e-10:break
        if method in ('gd','gd_armijo'):
            positive=grad
        elif method=='momentum':
            velocity=.9*velocity+grad;positive=velocity
        elif method=='adam':
            first=.9*first+.1*grad;second=.999*second+.001*grad**2
            corrected_first=first/(1-.9**(iteration+1))
            corrected_second=second/(1-.999**(iteration+1))
            positive=corrected_first/(np.sqrt(corrected_second)+1e-8)
        else:
            jac=net.jacobian(w,xs[0],cache)
            if method=='diag_gn':
                diag=2*np.mean(jac*jac,axis=0)
                damping=config*np.mean(diag)+1e-8
                positive=grad/(diag+damping);builds+=1
            else:
                if method=='full_gn' or force_refresh or iteration%10==0:
                    gram=(2/len(xs[0]))*jac.T@jac
                    damping=config*np.trace(gram)/len(w)+1e-8
                    matrix=gram+damping*np.eye(len(w));builds+=1;force_refresh=False
                positive=np.linalg.solve(matrix,grad)
                if method=='cached_gn_momentum':
                    trial_direction=-positive+.9*velocity
                    if grad@trial_direction<0:positive=-trial_direction
                    else:resets+=1
        if method in net.CANDIDATES or method=='gd_armijo':
            step=config if method=='gd_armijo' else 1.
            objective=lambda q:float(np.mean((net.predict(q,xs[0])-ys[0])**2))
            if grad@positive>0:
                proposed,eta,records=armijo_reference(objective,w,grad,positive,step=step)
            else:proposed=w.copy();eta=0.
            accepted=eta>0
            if accepted:fail_streak=0
            else:fail_streak+=1;force_refresh=True
        else:
            proposed=w-config*positive;accepted=True
        displacement=proposed-w
        w=proposed
        if method=='cached_gn_momentum':velocity=displacement.copy() if accepted else np.zeros_like(w)
        history.append(w.copy())
        if fail_streak>=3:break
    return history,{'curvature_builds':builds,'momentum_resets':resets}


def check_updates():
    rows=[]
    for method in net.METHODS:
        config=net.PROTOCOL['configurations'][method][1]
        row,w,curve,observed=net.fit('smooth2',81002,method,config,fixed_steps=15,debug=True)
        expected,counters=independent_updates('smooth2',81002,method,config,15)
        length_matches=len(expected)==len(observed)
        difference=float(max(np.max(abs(a-b)) for a,b in zip(expected,observed)))
        rows.append({'method':method,'steps':15,'history_length_matches':length_matches,
                     'trajectory_max_abs_difference':difference,
                     'production_curvature_builds':row['curvature_builds'],
                     'reference_curvature_builds':counters['curvature_builds'],
                     'production_momentum_resets':row['momentum_resets'],
                     'reference_momentum_resets':counters['momentum_resets'],
                     'completed_iterations':row['iterations_completed']})
    return rows


def check_armijo():
    xs,ys,w,_=net.prepare('smooth2',81003)
    loss,grad,_=net.loss_gradient(w,xs[0],ys[0])
    objective=lambda q:float(np.mean((net.predict(q,xs[0])-ys[0])**2))
    result=[]
    for initial in [.1,1.,100.,1e9]:
        wp,fp,eta,trials,ok=net.armijo(w,loss,grad,-grad,xs[0],ys[0],initial)
        wr,er,history=armijo_reference(objective,w,grad,grad,initial)
        bound=loss-1e-4*eta*float(grad@grad)
        result.append({'initial_step':initial,'accepted':ok,'trials':trials,
                       'reference_trials':len(history),'step_matches':eta==er,
                       'parameter_difference':float(np.max(abs(wp-wr))),
                       'armijo_satisfied_if_accepted':bool(not ok or fp<=bound),
                       'unchanged_if_rejected':bool(ok or np.array_equal(wp,w))})
    wp,fp,eta,trials,ok=net.armijo(w,loss,grad,grad,xs[0],ys[0],1.)
    result.append({'case':'non_descent_direction','rejected_without_forward':bool(not ok and trials==0 and np.array_equal(wp,w))})
    return result


def check_deadlines():
    cases=[]
    prepared=net.prepare('smooth2',81004)
    initial=prepared[2]
    sequences={
        'initial_monitor_exceeds_budget':[0.,.20,.21,.22],
        'first_candidate_monitor_exceeds_budget':[0.,.01,.02,.16,.17],
        'one_commit_then_candidate_exceeds_budget':[0.,.01,.02,.04,.05,.16,.17],
    }
    expected_steps={'initial_monitor_exceeds_budget':0,'first_candidate_monitor_exceeds_budget':0,
                    'one_commit_then_candidate_exceeds_budget':1}
    for name,values in sequences.items():
        clock=SequenceClock(values)
        row,w,curves,history=net.fit('smooth2',81004,'gd',.01,prepared=prepared,budget=.15,clock=clock,debug=True)
        count=expected_steps[name]
        _,reference,_,_=net.fit('smooth2',81004,'gd',.01,prepared=prepared,fixed_steps=count)
        cases.append({'case':name,'completed_iterations':row['iterations_completed'],
                      'expected_iterations':count,'parameters_match_in_budget_prefix':bool(np.array_equal(w,reference)),
                      'last_committed_seconds':row['last_committed_seconds'],
                      'actual_wall_seconds':row['wall_seconds'],'overshoot_seconds':row['overshoot_seconds'],
                      'hit':row['hit'],'status':row['status'],
                      'all_committed_points_within_budget':bool(all(c['elapsed_seconds']<=.15 for c in curves if c['committed']))})
    return cases


def check_reset_branch():
    # Isolate the safety branch with controlled gradient sign changes.
    # These artificial functions are never used in any benchmark run.
    originals=(net.loss_gradient,net.predict,net.gauss_newton,net.armijo)
    counter={'n':0}
    def fake_loss_gradient(w,x,y):
        index=counter['n'];counter['n']+=1
        gradient=np.array([1.,0.]) if index==0 else np.array([-.01,0.])
        return 1.-.1*index,gradient,None
    def fake_predict(w,x):return np.zeros(len(x))
    def fake_gram(w,x,cache=None):return np.eye(len(w))
    def fake_armijo(w,loss,grad,direction,x,y,initial_step,max_trials=12):
        return w+direction,loss-.1,1.,1,True
    try:
        net.loss_gradient=fake_loss_gradient;net.predict=fake_predict
        net.gauss_newton=fake_gram;net.armijo=fake_armijo
        prepared=([np.zeros((1,1)) for _ in range(3)],[np.zeros(1) for _ in range(3)],np.zeros(2),{})
        row,w,curve,history=net.fit('synthetic_branch_only',0,'cached_gn_momentum',.1,
                                  prepared=prepared,fixed_steps=2,debug=True)
        inverse=1/(1.1+1e-8)
        expected=np.array([-.99*inverse,0.])
        return {'momentum_resets':row['momentum_resets'],
                'expected_resets':1,'final_parameter_max_abs_difference':float(np.max(abs(w-expected))),
                'scope':'Artificial branch unit check; not a learning-performance observation.'}
    finally:
        net.loss_gradient,net.predict,net.gauss_newton,net.armijo=originals


def main():
    with threadpool_limits(limits=1):
        results={'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                 'derivative_and_solve_checks':derivatives_and_solves(),
                 'optimizer_update_checks':check_updates(),
                 'armijo_checks':check_armijo(),
                 'deadline_checks':check_deadlines(),
                 'momentum_reset_branch':check_reset_branch()}
    assertions=[]
    for r in results['derivative_and_solve_checks']:
        assertions.extend([r['jacobian_finite_difference_max_abs_error']<1e-7,
                           r['gradient_finite_difference_max_scaled_error']<1e-7,
                           r['prediction_vs_scalar_loop_max_abs_error']<1e-12,
                           r['jacobian_vs_scalar_loop_max_abs_error']<1e-12,
                           r['gradient_vs_residual_jacobian_max_abs_error']<1e-12,
                           r['diagonal_vs_full_gram_max_abs_error']<1e-12,
                           r['gram_vs_sum_outer_products_max_abs_error']<1e-12,
                           r['gram_min_eigenvalue']>=-1e-12*(1+r['gram_max_eigenvalue']),
                           r['linear_solve_relative_residual']<1e-9,
                           r['linear_solve_max_scaled_reference_error']<1e-9])
    for r in results['optimizer_update_checks']:
        assertions.extend([r['history_length_matches'],r['trajectory_max_abs_difference']<1e-8,
                           r['production_curvature_builds']==r['reference_curvature_builds'],
                           r['production_momentum_resets']==r['reference_momentum_resets']])
    for r in results['armijo_checks']:
        if 'case' in r:assertions.append(r['rejected_without_forward'])
        else:assertions.extend([r['step_matches'],r['parameter_difference']<1e-12,
                                r['trials']==r['reference_trials'],r['armijo_satisfied_if_accepted'],
                                r['unchanged_if_rejected']])
    for r in results['deadline_checks']:
        assertions.extend([r['parameters_match_in_budget_prefix'],r['completed_iterations']==r['expected_iterations'],
                           r['all_committed_points_within_budget'],r['last_committed_seconds']<=.15])
    r=results['momentum_reset_branch']
    assertions.extend([r['momentum_resets']==1,r['final_parameter_max_abs_difference']<1e-12])
    results['conditions_checked']=len(assertions)
    results['passed']=bool(all(assertions))
    (HERE/'implementation_checks.json').write_text(json.dumps(results,indent=2))
    compact={
        'passed':results['passed'],'conditions_checked':len(assertions),
        'finite_difference_jacobian_max_error':max(r['jacobian_finite_difference_max_abs_error'] for r in results['derivative_and_solve_checks']),
        'finite_difference_gradient_max_scaled_error':max(r['gradient_finite_difference_max_scaled_error'] for r in results['derivative_and_solve_checks']),
        'maximum_solve_residual':max(r['linear_solve_relative_residual'] for r in results['derivative_and_solve_checks']),
        'maximum_update_trajectory_difference':max(r['trajectory_max_abs_difference'] for r in results['optimizer_update_checks']),
        'deadline_checks':results['deadline_checks'],
        'reset_check':results['momentum_reset_branch'],
    }
    print(json.dumps(compact,indent=2))


if __name__=='__main__':main()
