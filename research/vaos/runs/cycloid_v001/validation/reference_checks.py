"""Independent scalar references for the cycloid interpretation experiments.

This code uses scipy's bracketed root solver instead of the production Newton
iteration and centered finite differences instead of production derivatives.
Only a numerical consistency check; it is not an independent performance study.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent


def arc_scalar(x: float, a: float = .5) -> float:
    if x <= -np.pi*a/2:
        return 0.
    if x >= a:
        return x
    target = x/a + np.pi/2
    theta = brentq(lambda t: t+np.sin(t)-target, 0., np.pi/2,
                   xtol=5e-15, rtol=1e-14)
    return float(a*(1-np.cos(theta)))


def arc_derivative_scalar(x: float, a: float = .5) -> float:
    if x <= -np.pi*a/2:
        return 0.
    if x >= a:
        return 1.
    theta = brentq(lambda t: t+np.sin(t)-x/a-np.pi/2, 0., np.pi/2,
                   xtol=5e-15, rtol=1e-14)
    return float(np.tan(theta/2))


def easing_scalar(x: float, a: float = .5) -> float:
    if x <= -a:
        return 0.
    if x >= a:
        return x
    u = (x+a)/(2*a)
    return float(a*u*u + a*(np.cos(2*np.pi*u)-1)/(2*np.pi*np.pi))


def easing_derivative_scalar(x: float, a: float = .5) -> float:
    if x <= -a:
        return 0.
    if x >= a:
        return 1.
    u = (x+a)/(2*a)
    return float(u - np.sin(2*np.pi*u)/(2*np.pi))


def cubic_scalar(x: float, a: float = .5) -> float:
    low, high = -np.pi*a/2, a
    width = high-low
    if x <= low:
        return 0.
    if x >= high:
        return x
    u = (x-low)/width
    return float((width-2*high)*u**3 + (3*high-width)*u**2)


def cubic_derivative_scalar(x: float, a: float = .5) -> float:
    low, high = -np.pi*a/2, a
    width = high-low
    if x <= low:
        return 0.
    if x >= high:
        return 1.
    u = (x-low)/width
    return float((3*(width-2*high)*u**2+2*(3*high-width)*u)/width)


def standalone_checks() -> dict:
    rng = np.random.default_rng(923981)
    results = {}
    for name, fun, deriv in [
            ('arc',arc_scalar,arc_derivative_scalar),
            ('ease',easing_scalar,easing_derivative_scalar),
            ('cubic',cubic_scalar,cubic_derivative_scalar)]:
        points = rng.uniform(-2,2,300)
        # Central derivatives at points away from joins.
        eps=1e-6
        numeric=np.array([(fun(x+eps)-fun(x-eps))/(2*eps) for x in points])
        analytic=np.array([deriv(x) for x in points])
        results[name] = {
            'n_points':len(points),
            'max_derivative_abs_error':float(np.max(abs(numeric-analytic))),
            'derivative_min':float(np.min(analytic)),
            'derivative_max':float(np.max(analytic)),
        }
    # Derive transformed gradients separately from the forward objective.
    loss_errors=[]
    scale=.8
    for rho in [.5,1.]:
        for w in np.linspace(-2.2,2.2,101):
            objective=lambda q: .5*q*q-rho*scale*np.sin(.5*q*q/scale)
            numeric=(objective(w+1e-6)-objective(w-1e-6))/(2e-6)
            analytic=w*(1-rho*np.cos(.5*w*w/scale))
            loss_errors.append(abs(numeric-analytic))
    results['loss_transform_gradient_max_abs_error']=float(max(loss_errors))
    # Derivative zero at a nonoptimal point despite a globally one-to-one map.
    z=0.
    mapped=z-np.sin(z)
    original_loss=.5*(mapped-1)**2
    original_gradient=mapped-1
    latent_gradient=original_gradient*(1-np.cos(z))
    results['exact_coordinate_counterexample']={
        'z':z, 'w':float(mapped),'loss':float(original_loss),
        'original_gradient':float(original_gradient),
        'latent_gradient':float(latent_gradient),
    }
    thresholds=[v['max_derivative_abs_error']<1e-7 for v in results.values()
                if isinstance(v,dict) and 'max_derivative_abs_error' in v]
    thresholds.append(max(loss_errors)<1e-7)
    thresholds.append(original_loss>0 and latent_gradient==0)
    results['pass']=bool(all(thresholds))
    return results


if __name__=='__main__':
    result=standalone_checks()
    path=ROOT/'reference_checks.json'
    path.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))
