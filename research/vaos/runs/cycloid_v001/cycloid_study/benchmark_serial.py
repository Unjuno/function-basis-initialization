"""Implementation-dependent, serial timing; these repeated fits add no independent data."""
import json
import time
import numpy as np
from nn_experiment import ROOT, TASKS, METHODS, fit, write_csv, threadpool_limits


def main():
    selected=json.loads((ROOT/'selected_learning_rates.json').read_text())
    rows=[]
    # Warm every path once; timing repetitions use a fixed public confirmation seed.
    with threadpool_limits(limits=1):
        for method in METHODS:
            fit('smooth2',2001,method,.01,steps=30,keep_curve=False)
        for task in TASKS:
            for rep in range(5):
                order=np.random.default_rng(7231+rep).permutation(METHODS)
                for method in order:
                    lr=selected[task][method]['learning_rate']
                    start=time.perf_counter()
                    row,_,_=fit(task,2001,method,lr,steps=600,keep_curve=False)
                    total=time.perf_counter()-start
                    rows.append({'task':task,'method':method,'repeat':rep,'seed':2001,
                                 'total_seconds_including_setup_and_final_test':total,
                                 'training_seconds':row['run_seconds'],
                                 'validation_hit_seconds':row['validation_hit_seconds'],
                                 'validation_hit_step_capped':row['validation_hit_step_capped'],
                                 'test_mse':row['test_mse']})
            print('timed',task,flush=True)
    write_csv(ROOT/'serial_timing.csv',rows)
    bytask={}
    for task in TASKS:
        bytask[task]={}
        for method in METHODS:
            rr=[r for r in rows if r['task']==task and r['method']==method]
            x=np.array([r['training_seconds'] for r in rr])
            bytask[task][method]={'median_seconds':float(np.median(x)),
                    'p25_seconds':float(np.quantile(x,.25)),'p75_seconds':float(np.quantile(x,.75)),
                    'min_seconds':float(x.min()),'max_seconds':float(x.max()),
                    'median_hit_seconds':None if rr[0]['validation_hit_seconds'] is None else float(np.median([r['validation_hit_seconds'] for r in rr])),
                    'n_timing_repetitions':len(rr)}
    aggregate={}
    for method in METHODS:
        ratios=[bytask[t][method]['median_seconds']/bytask[t]['relu']['median_seconds'] for t in TASKS]
        aggregate[method]={'median_cost_ratio_to_relu':float(np.median(ratios)),
                           'min_task_cost_ratio':float(min(ratios)), 'max_task_cost_ratio':float(max(ratios))}
    data={'by_task':bytask,'aggregate':aggregate,'timed_fits':len(rows),'warmup_fits':len(METHODS),
          'note':'Serial process, BLAS1. No model training by other agents at timing stage. Training includes periodic validation, excludes setup and final test; total_seconds column includes both. Five repeats of same seed are timing observations, not independent learning trials.'}
    (ROOT/'serial_timing_summary.json').write_text(json.dumps(data,indent=2))
    print('TIMING COMPLETE',flush=True)


if __name__=='__main__': main()
