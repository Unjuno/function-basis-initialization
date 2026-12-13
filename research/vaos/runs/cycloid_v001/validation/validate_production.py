"""Independent numerical validation of root's network implementation.

Run from any folder; it creates files in this validation folder only.
No benchmark confirmation result is used to change a hypothesis or algorithm.
"""
from __future__ import annotations

import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
sys.dont_write_bytecode=True
import importlib.util
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
from reference_checks import arc_scalar, arc_derivative_scalar
from reference_checks import easing_scalar, easing_derivative_scalar
from reference_checks import cubic_scalar, cubic_derivative_scalar

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'cycloid_study'/'nn_experiment.py'
spec=importlib.util.spec_from_file_location('production_nn',SOURCE)
nn=importlib.util.module_from_spec(spec)
spec.loader.exec_module(nn)


def check_activations():
    rng=np.random.default_rng(829391)
    points=rng.uniform(-3,3,1024)
    # Joins are separately tested, not central-differenced at a ReLU kink.
    points=points[abs(points)>1e-4]
    result={}
    scalar_refs={
        'cycloid_arc':(arc_scalar,arc_derivative_scalar),
        'cycloid_ease':(easing_scalar,easing_derivative_scalar),
        'hermite_matched':(cubic_scalar,cubic_derivative_scalar),
    }
    for method in nn.ACTIVATIONS:
        v,d=nn.activation(points.copy(),method)
        eps=1e-6
        plus,_=nn.activation(points+eps,method)
        minus,_=nn.activation(points-eps,method)
        numeric=(plus-minus)/(2*eps)
        item={
            'samples':len(points),
            'finite_difference_derivative_max_abs_error':float(max(abs(numeric-d))),
            'derivative_min':float(min(d)),
            'derivative_max':float(max(d)),
            'all_finite':bool(np.all(np.isfinite(v)) and np.all(np.isfinite(d))),
        }
        if method in scalar_refs:
            vf,df=scalar_refs[method]
            expected_v=np.array([vf(float(x)) for x in points])
            expected_d=np.array([df(float(x)) for x in points])
            item['independent_value_max_abs_error']=float(max(abs(v-expected_v)))
            item['independent_derivative_max_abs_error']=float(max(abs(d-expected_d)))
        if method in ('cycloid_arc','hermite_matched'):
            joins=np.array([-np.pi*.5/2,.5])
            vv,dd=nn.activation(joins,method)
            item['join_value_max_abs_error']=float(max(abs(vv-np.array([0.,.5]))))
            item['join_derivative_max_abs_error']=float(max(abs(dd-np.array([0.,1.]))))
        result[method]=item
    return result


def check_network_gradients():
    rng=np.random.default_rng(982361)
    result=[]
    for task in nn.TASKS:
        xs,ys,_=nn.make_data(task,4242)
        x,y=xs[0][:32],ys[0][:32]
        params=nn.init_params(x.shape[1],4242,task)
        pre=x@params[0]+params[1]
        for act in nn.ACTIVATIONS:
            loss,grads=nn.loss_grad(params,x,y,act)
            forward=float(np.mean((nn.predict(params,x,act)-y)**2))
            max_abs=0.;max_scaled=0.;checks=0
            for tensor,grad in zip(params,grads):
                flat=tensor.reshape(-1)
                analytic=grad.reshape(-1)
                for index in rng.choice(flat.size,min(flat.size,20),replace=False):
                    old=float(flat[index]);eps=1e-6*(1+abs(old))
                    flat[index]=old+eps
                    plus=float(np.mean((nn.predict(params,x,act)-y)**2))
                    flat[index]=old-eps
                    minus=float(np.mean((nn.predict(params,x,act)-y)**2))
                    flat[index]=old
                    numeric=(plus-minus)/(2*eps)
                    delta=abs(numeric-analytic[index])
                    max_abs=max(max_abs,delta)
                    max_scaled=max(max_scaled,delta/(1+abs(analytic[index])))
                    checks+=1
            result.append({'task':task,'activation':act,'coordinates_checked':checks,
                           'max_absolute_error':max_abs,'max_scaled_error':max_scaled,
                           'forward_loss_difference':abs(loss-forward),
                           'min_abs_preactivation':float(np.min(abs(pre)))})
    return result


def inverse_reference(w,rho=.5):
    # Since |rho*sin(z)|<=rho, every root is bracketed within w+-rho.
    out=np.empty_like(w)
    for i,value in enumerate(w.reshape(-1)):
        out.reshape(-1)[i]=brentq(lambda z:z-rho*math.sin(z)-value,
                                 value-rho-1e-12,value+rho+1e-12,
                                 xtol=5e-15,rtol=1e-14)
    return out


def check_coordinate_and_schedules():
    rng=np.random.default_rng(12823)
    points=np.r_[rng.normal(size=300)*10,np.arange(-10,11)*np.pi,0.]
    inverse=nn.inverse_coordinate(points)
    expected=inverse_reference(points)
    residual=inverse-.5*np.sin(inverse)-points
    sched=nn.schedules(600)
    q=np.linspace(0,1,600)
    theta=np.array([0. if u==0 else np.pi if u==1 else
                    brentq(lambda t:t-math.sin(t)-np.pi*u,0,np.pi,
                           xtol=5e-15,rtol=1e-14) for u in q])
    expected_cos=1+np.cos(np.pi*q);expected_cos/=expected_cos.mean()
    expected_x=1+np.cos(theta);expected_x/=expected_x.mean()
    return {
        'coordinate_samples':len(points),
        'coordinate_inverse_max_abs_reference_difference':float(np.max(abs(inverse-expected))),
        'coordinate_inverse_max_abs_residual':float(np.max(abs(residual))),
        'cosine_schedule_reference_max_abs_error':float(np.max(abs(sched['lr_cosine']-expected_cos))),
        'cycloid_x_schedule_reference_max_abs_error':float(np.max(abs(sched['lr_cycloid_x']-expected_x))),
        'cosine_mean':float(sched['lr_cosine'].mean()),
        'cycloid_x_mean':float(sched['lr_cycloid_x'].mean()),
        'cosine_min':float(sched['lr_cosine'].min()),
        'cycloid_x_min':float(sched['lr_cycloid_x'].min()),
    }


def independent_fit(task,seed,method,eta,steps):
    xs,ys,_=nn.make_data(task,seed)
    params=nn.init_params(xs[0].shape[1],seed,task)
    initial=nn.loss_grad(params,xs[0],ys[0],'relu')[0]
    z=[inverse_reference(v) for v in params]
    momentum=[np.zeros_like(v) for v in params]
    q=np.linspace(0.,1.,steps)
    if method=='lr_cosine':
        schedule=1+np.cos(np.pi*q)
        schedule/=schedule.mean()
    elif method=='lr_cycloid_x':
        theta=np.array([0. if u==0 else np.pi if u==1 else
                        brentq(lambda t:t-math.sin(t)-np.pi*u,0,np.pi)
                        for u in q])
        schedule=1+np.cos(theta)
        schedule/=schedule.mean()
    act=method if method in nn.ACTIVATIONS else 'relu'
    for t in range(steps):
        loss,grads=nn.loss_grad(params,xs[0],ys[0],act)
        if method.startswith('loss_cycloid_'):
            rho=.5 if method.endswith('half') else 1.
            scalar_rate=eta*(1-rho*math.cos(loss/initial))
            for i in range(len(params)):
                params[i]-=scalar_rate*grads[i]
        elif method=='coordinate_cycloid_half':
            for i in range(len(params)):
                j=1-.5*np.cos(z[i])
                z[i]-=eta*j*grads[i]
                params[i]=z[i]-.5*np.sin(z[i])
        elif method=='momentum':
            for i in range(len(params)):
                momentum[i]*=.9
                momentum[i]+=grads[i]
                params[i]-=eta*momentum[i]
        else:
            multiplier=schedule[t] if method.startswith('lr_') else 1.
            for i in range(len(params)):
                params[i]-=eta*multiplier*grads[i]
    return params


def check_fit_updates():
    checks=[]
    for method in nn.METHODS:
        task='smooth2';seed=9821;eta=.01;steps=30
        row,curve,observed=nn.fit(task,seed,method,eta,steps=steps)
        expected=independent_fit(task,seed,method,eta,steps)
        xs,ys,_=nn.make_data(task,seed)
        act=method if method in nn.ACTIVATIONS else 'relu'
        mse=float(np.mean((nn.predict(expected,xs[2],act)-ys[2])**2))
        checks.append({'method':method,'steps':steps,
                       'max_abs_parameter_difference':float(max(np.max(abs(a-b)) for a,b in zip(observed,expected))),
                       'final_test_mse_abs_difference':abs(mse-row['test_mse']),
                       'curve_length':len(curve),
                       'parameter_count':row['parameter_count']})
    return checks


def main():
    with threadpool_limits(limits=1):
        results={
            'production_path':str(SOURCE),
            'production_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            'activation_checks':check_activations(),
            'network_gradient_checks':check_network_gradients(),
            'coordinate_schedule_checks':check_coordinate_and_schedules(),
            'fit_update_checks':check_fit_updates(),
        }
    assertions=[]
    for r in results['activation_checks'].values():
        assertions.extend([r['all_finite'],
                           r['finite_difference_derivative_max_abs_error']<1e-7])
        if 'independent_value_max_abs_error' in r:
            assertions.extend([r['independent_value_max_abs_error']<1e-12,
                               r['independent_derivative_max_abs_error']<1e-12])
    assertions.extend(r['max_scaled_error']<1e-7 for r in results['network_gradient_checks'])
    r=results['coordinate_schedule_checks']
    assertions.extend([r['coordinate_inverse_max_abs_residual']<1e-12,
                       r['coordinate_inverse_max_abs_reference_difference']<1e-12,
                       r['cycloid_x_schedule_reference_max_abs_error']<1e-12,
                       abs(r['cosine_mean']-1)<1e-14,
                       abs(r['cycloid_x_mean']-1)<1e-14])
    assertions.extend(r['max_abs_parameter_difference']<1e-10 for r in results['fit_update_checks'])
    results['passed']=bool(all(assertions))
    results['conditions_checked']=len(assertions)
    results['gradient_coordinate_checks']=sum(r['coordinates_checked'] for r in results['network_gradient_checks'])
    (HERE/'production_validation.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    print(json.dumps({
        'passed':results['passed'],
        'conditions_checked':len(assertions),
        'gradient_coordinates':results['gradient_coordinate_checks'],
        'max_network_gradient_scaled_error':max(r['max_scaled_error'] for r in results['network_gradient_checks']),
        'max_activation_derivative_error':max(r['finite_difference_derivative_max_abs_error'] for r in results['activation_checks'].values()),
        'max_fit_parameter_difference':max(r['max_abs_parameter_difference'] for r in results['fit_update_checks']),
        'coordinate_schedule':results['coordinate_schedule_checks'],
    },indent=2))


if __name__=='__main__':
    main()
