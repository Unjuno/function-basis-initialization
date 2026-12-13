"""Exploratory secondary LR selection check; primary protocol remains unchanged.

Uses only existing development runs to choose LR by hitting steps, then reruns
the same confirmation cases. These are repetitions, NOT additional independent
statistical units. Motivated by machine-precision ties in final-loss tuning.
"""
import csv, json, time
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from threadpoolctl import threadpool_limits
from run_toy import run, P, ROOT

def main():
    rows=list(csv.DictReader((ROOT/'development.csv').open()))
    for r in rows:
        for key in ['lr','hit_step','relative_loss']:r[key]=float(r[key])
    selected={}
    for task in P['tasks']:
        selected[task]={}
        for method in P['methods']:
            scores=[]
            for lr in P['learning_rate_grid'][task]:
                block=[r for r in rows if r['task']==task and r['method']==method and r['lr']==lr]
                scores.append((float(np.median([r['hit_step'] for r in block])),
                               float(np.median([r['relative_loss'] for r in block])),lr))
            hit,final,lr=min(scores)
            selected[task][method]={'lr':lr,'development_median_hit_step':hit,'development_median_final_ratio':final}
    protocol={'status':'posthoc exploratory sensitivity, not primary confirmation',
       'reason':'Final-loss LR selection can prefer roundoff-equivalent solutions with slower first hitting times.',
       'selection':'Min development median censored hit step; then median final relative loss; then LR.',
       'development_data':'Same 560 original development runs; no confirmation result used to select individual LR.',
       'confirmation_data':'Same 120 objective/start cases as primary. Repeated evaluations are not independent samples.',
       'selected_before_sensitivity_rerun':selected,'same_updates_and_step_budget_as_primary':True}
    (ROOT/'speed_sensitivity_protocol.json').write_text(json.dumps(protocol,indent=2))
    out=[]
    for task in P['tasks']:
        for method in P['methods']:
            out.extend(run(task,seed,method,selected[task][method]['lr']) for seed in P['confirmation_seeds'])
    with (ROOT/'speed_sensitivity_per_run.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(out[0]));wr.writeheader();wr.writerows(out)
    summaries=[]
    for task in P['tasks']:
        b=[r for r in out if r['task']==task and r['method']=='gd']
        bhit=np.array([r['hit_step'] for r in b])
        for method in P['methods']:
            block=[r for r in out if r['task']==task and r['method']==method]
            hit=np.array([r['hit_step'] for r in block])
            summaries.append({'task':task,'method':method,'lr':selected[task][method]['lr'],
              'successes':sum(r['success'] for r in block),'n':len(block),
              'median_censored_hit_step':float(np.median(hit)),
              'median_final_relative_loss':float(np.median([r['relative_loss'] for r in block])),
              'median_runtime_ms':1000*float(np.median([r['elapsed_seconds'] for r in block])),
              'at_least_20pct_fewer_steps_than_gd_and_success':int(np.sum((hit<=.8*bhit)&(hit<=P['steps'])))})
    (ROOT/'speed_sensitivity_summary.json').write_text(json.dumps({'status':protocol['status'],
       'repeated_confirmation_fits':len(out),'additional_independent_cases':0,
       'sum_fit_seconds':sum(r['elapsed_seconds'] for r in out),'summaries':summaries},indent=2))
    # Finite-endpoint deterministic physics counterexample, independent of ML data.
    theta=2*np.pi/3;a=1.;k=1.;g=9.81
    X=a*(theta-np.sin(theta));Y=a*(1-np.cos(theta))
    gravity_cyc=theta*np.sqrt(a/g)
    gravity_line=np.hypot(X,Y)*np.sqrt(2/(g*Y))
    over_cyc,over_err=quad(lambda t:2*a/k*np.tan(t/2),0,theta,epsabs=1e-12,epsrel=1e-12)
    over_line=(X*X+Y*Y)/(k*Y)
    phys={'status':'supplementary deterministic verification; no training-data adaptation',
       'theta':theta,'a':a,'k':k,'g':g,'X':X,'Y_down':Y,
       'gravity_cycloid_seconds':gravity_cyc,'gravity_straight_seconds':gravity_line,
       'gravity_time_reduction_fraction':1-gravity_cyc/gravity_line,
       'overdamped_cycloid_time':over_cyc,'overdamped_straight_time':over_line,
       'overdamped_time_increase_fraction':over_cyc/over_line-1,
       'overdamped_analytic_time':-4*a/k*np.log(np.cos(theta/2)),
       'quadrature_estimated_absolute_error':over_err,
       'units':'Gravity: a=1 m, g=9.81 m/s^2, seconds. Overdamped: a=1 length unit, k=1 length/time, time units.'}
    (ROOT/'supplementary_physics.json').write_text(json.dumps(phys,indent=2))
    print(json.dumps({'reruns':len(out),'sum_fit_seconds':sum(r['elapsed_seconds'] for r in out),'physics':phys},indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
