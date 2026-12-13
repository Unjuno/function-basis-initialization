"""Deterministic iteration-prefix replay of one wall-budgeted observation."""
import argparse,csv,json
import numpy as np
from network import ROOT,fit,threadpool_limits

p=argparse.ArgumentParser()
p.add_argument('--task',default='smooth2')
p.add_argument('--method',default='full_gn')
p.add_argument('--seed',type=int,default=5001)
p.add_argument('--repeat',type=int,default=0)
a=p.parse_args()
records=list(csv.DictReader(open(ROOT/'confirmation.csv')))
r=next(r for r in records if r['task']==a.task and r['method']==a.method and int(r['seed'])==a.seed and int(r['repeat'])==a.repeat)
with threadpool_limits(limits=1):
    replay,w,_,_=fit(a.task,a.seed,a.method,float(r['configuration']),repeat=a.repeat,
                    fixed_steps=int(r['iterations_completed']))
saved=np.load(ROOT/'saved_models'/(a.task+'.npz'))[f'{a.method}__{a.seed}__{a.repeat}']
error=float(np.max(np.abs(w-saved)))
print(json.dumps({'task':a.task,'method':a.method,'seed':a.seed,'repeat':a.repeat,
                  'completed_iterations':int(r['iterations_completed']),
                  'maximum_parameter_difference':error,'original_test_mse':float(r['final_test_mse']),
                  'replayed_test_mse':replay['final_test_mse'],
                  'note':'Timing is not replayed; the saved committed iteration prefix is replayed.'},indent=2))
if error>1e-8*(1+float(np.max(np.abs(saved)))):
    raise SystemExit('Replay discrepancy exceeds tolerance; inspect platform/BLAS differences.')
