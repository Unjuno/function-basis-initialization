import run
import numpy as np,json,csv,glob,hashlib
from pathlib import Path
from scipy.linalg import solve as direct
R=Path(__file__).parent
max_abs=max_rel=0.; n=0; bad=[]
for stage in ('confirm','wide'):
 for fn in sorted(R.glob(stage+'_6*.csv')):
  rows=list(csv.DictReader(fn.open())); z=np.load(fn.with_name(fn.stem+'_weights.npz')); prep={}
  assert len(rows)==len(z.files)
  for a in rows:
   seed=int(a['seed']);width=int(a['width']);task=a['task']; key=task,seed,width
   if key not in prep:prep[key]=run.prepare(*key)
   xs,ys,w0,_=prep[key];w=z['w'+a['row_id']]; assert len(w)==int(a['p']) and np.all(np.isfinite(w))
   # independent forward in explicit neuron summation, not old.predict
   d=xs[0].shape[1]; W=w[:d*width].reshape(d,width); b=w[d*width:d*width+width]; v=w[d*width+width:-1];c=w[-1]
   for x,y,field in zip(xs,ys,('train','val','test')):
    pred=np.full(len(y),c)
    for j in range(width):pred+=np.maximum(x@W[:,j]+b[j],0)*v[j]
    actual=float(np.mean((pred-y)**2)); expected=float(a[field]); ae=abs(actual-expected); re=ae/max(abs(expected),1e-12);max_abs=max(max_abs,ae);max_rel=max(max_rel,re);n+=1
    assert np.isclose(actual,expected,atol=1e-12,rtol=1e-9),(fn,a,field,actual,expected)
   assert float(a['last_commit'])<=float(a['budget']) and int(a['bad'])==0
   if int(a['hit']):assert float(a['hit_seconds'])<=float(a['budget']) and int(a['hit_step'])<=int(a['steps'])
# fixed 20 step replay on independent fresh cases, and compare exact primal/damped dual solve at initialization
replays=0; replay_diff=0.; solve_rel=0.; residual=0.; nsol=0; descent=0
for width in (24,96):
 for seed in (6301,6302):
  for task in run.P['tasks']:
   prep=run.prepare(task,seed,width);x=prep[0][0];y=prep[1][0];w=prep[2]; loss,g,c=run.old.loss_gradient(w,x,y);rng=np.random.default_rng(seed)
   for idx in (np.arange(len(x)),rng.choice(len(x),64,replace=False)):
    J,A,lam,dual,f=run.build(w,x,c,idx,run.prior[task]['full_gn']['configuration']);d=run.solve(A,lam,dual,f,g); B=A.T@A;B.flat[::len(w)+1]+=lam; d0=direct(B,-g,assume_a='pos'); solve_rel=max(solve_rel,float(np.linalg.norm(d-d0)/max(np.linalg.norm(d0),1e-15))); residual=max(residual,float(np.linalg.norm(B@d+g)/max(np.linalg.norm(g),1e-15))); descent+=int(g@d<0);nsol+=1
   for method in run.P['methods']:
    a,u=run.fit(task,seed,width,method,0,1.,prep,steps=20);b,v=run.fit(task,seed,width,method,0,1.,prep,steps=20); assert a['steps']==b['steps'] and a['builds']==b['builds'];replay_diff=max(replay_diff,float(np.max(np.abs(u-v)))); replays+=1
assert solve_rel<1e-7 and residual<1e-7 and descent==nsol and replay_diff==0
out=dict(saved_models=n//3,mse_checks=n,max_abs_mse=max_abs,max_relative_mse_floor_1e_12=max_rel,solve_checks=nsol,max_relative_direction_difference=solve_rel,max_relative_linear_residual=residual,descent=descent,fixed20_replay_pairs=replays,max_weight_replay_difference=replay_diff)
print(json.dumps(out,indent=2));json.dump(out,open('verification.json','w'),indent=2)
