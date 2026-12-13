"""Recompute all comparisons from raw records; group by seed, not timed repetitions."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[v]='1'
from pathlib import Path
import json,csv,math,hashlib
from collections import defaultdict
import numpy as np
from scipy.stats import beta
import run as R
ROOT=Path(__file__).resolve().parent
P=R.P

def median(a):return float(np.median(list(a)))
def geo(a):return float(np.exp(np.mean(np.log(list(a)))))
def interval(k,n):return [float(beta.ppf(.05,k,n-k+1)) if k else 0.,float(beta.ppf(.95,k+1,n-k)) if k<n else 1.]
def verdict(k,n):
 l,h=interval(k,n);return 'PASS' if l>.5 else ('FAIL' if h<.5 else 'UNCERTAIN')
def collect(stage,seeds):
 rows=[]
 for s in seeds:rows.extend(R.csv_read(ROOT/f'{stage}_{s}.csv'))
 R.csv_write(ROOT/f'{stage}_all.csv',rows)
 return rows

def main():
 dev=collect('dev',P['development_seeds']);a=collect('confirm',P['confirmation_seeds']);b=collect('learning',P['learning_seeds']);base=json.loads((ROOT/'baseline.json').read_text())
 assert len(dev)==216 and len(a)==2304 and len(b)==192
 assert base=={str(i):min(('dense','kernel'),key=lambda m:median(float(r['seconds']) for r in dev if int(r['shape'])==i and r['method']==m)) for i in range(12)}
 g=defaultdict(list)
 for r in a:g[int(r['seed']),int(r['shape']),r['method']].append(r)
 rows=[]
 for s in P['confirmation_seeds']:
  for i,shape in enumerate(R.SHAPES):
   z={m:g[s,i,m] for m in P['methods']};assert all(len(q)==3 and len({r['repeat'] for r in q})==3 for q in z.values())
   t={m:median(float(r['seconds']) for r in q) for m,q in z.items()};u=z['route'][0];k=int(u['k']);n=int(u['n'])
   rows.append(dict(seed=s,shape=i,d=shape[0],depth=shape[1],width=shape[2],n=n,p=int(u['p']),baseline=base[str(i)],used=u['used'],groups=int(u['groups']),k=k,compressed_ratio=k/n,**{m+'_seconds':v for m,v in t.items()},baseline_seconds=t[base[str(i)]],ratio=t['route']/t[base[str(i)]],cell_ratio=t['cell']/t[base[str(i)]],max_error=max(float(r['relative_direction_error']) for q in z.values() for r in q)))
 R.csv_write(ROOT/'confirm_per_state.csv',rows)
 seed=[]
 for s in P['confirmation_seeds']:
  z=[r for r in rows if r['seed']==s];q=geo(r['ratio'] for r in z);e=max(r['max_error'] for r in z);seed.append(dict(seed=s,ratio=q,max_error=e,success=int(q<=.8 and e<=1e-7)))
 R.csv_write(ROOT/'confirm_seed_blocks.csv',seed)
 shape_rows=[]
 for i in range(12):
  z=[r for r in rows if r['shape']==i];r=z[0];shape_rows.append(dict(**{k:r[k] for k in ['shape','d','depth','width','n','p','baseline']},route_ratio=median(r['ratio'] for r in z),cell_ratio=median(r['cell_ratio'] for r in z),compressed_ratio=median(r['compressed_ratio'] for r in z),median_k=median(r['k'] for r in z),cell_used=sum(r['used']=='cell' for r in z),baseline_ms=1000*median(r['baseline_seconds'] for r in z),route_ms=1000*median(r['route_seconds'] for r in z)))
 R.csv_write(ROOT/'confirm_shape_summary.csv',shape_rows)
 g=defaultdict(list)
 for r in b:g[int(r['seed']),r['task'],r['method']].append(r)
 tasks=[]
 for s in P['learning_seeds']:
  for task in P['learning_tasks']:
   z={m:g[s,task,m] for m in ('baseline','route')};assert all(len(q)==2 and len({r['repeat'] for r in q})==2 for q in z.values())
   stats={m:{v:median(float(r[v]) for r in q) for v in ('capped','test','steps','mean_compressed_ratio')}|{'hit':min(int(r['hit']) for r in q),'bad':max(int(r['bad']) for r in q),'cells':sum(int(r['cell_steps']) for r in q),'total_steps':sum(int(r['steps']) for r in q)} for m,q in z.items()}
   a0,a1=stats['baseline'],stats['route'];tasks.append(dict(seed=s,task=task,ratio=a1['capped']/a0['capped'],error_ratio=a1['test']/a0['test'],**{'base_'+k:v for k,v in a0.items()},**{'route_'+k:v for k,v in a1.items()}))
 R.csv_write(ROOT/'learning_per_task.csv',tasks)
 blocks=[]
 for s in P['learning_seeds']:
  z=[r for r in tasks if r['seed']==s];t=geo(r['ratio'] for r in z);e=geo(r['error_ratio'] for r in z);h0=sum(r['base_hit'] for r in z);h1=sum(r['route_hit'] for r in z);bad=max(max(r['base_bad'],r['route_bad']) for r in z);blocks.append(dict(seed=s,ratio=t,error_ratio=e,base_hits=h0,route_hits=h1,bad=bad,success=int(t<=.8 and e<=1 and h1>=h0 and bad==0)))
 R.csv_write(ROOT/'learning_seed_blocks.csv',blocks)
 taskrows=[]
 for task in P['learning_tasks']:
  z=[r for r in tasks if r['task']==task];taskrows.append(dict(task=task,ratio=median(r['ratio'] for r in z),error_ratio=median(r['error_ratio'] for r in z),base_hits=sum(r['base_hit'] for r in z),route_hits=sum(r['route_hit'] for r in z),base_ms=1000*median(r['base_capped'] for r in z),route_ms=1000*median(r['route_capped'] for r in z),base_test=median(r['base_test'] for r in z),route_test=median(r['route_test'] for r in z),base_steps=median(r['base_steps'] for r in z),route_steps=median(r['route_steps'] for r in z),route_cells=sum(r['route_cells'] for r in z),route_total_steps=sum(r['route_total_steps'] for r in z),compressed_ratio=median(r['route_mean_compressed_ratio'] for r in z)))
 R.csv_write(ROOT/'learning_task_summary.csv',taskrows)
 k=sum(r['success'] for r in seed);l=sum(r['success'] for r in blocks)
 out=dict(fixed=dict(n=16,success=k,interval_one_sided_95=interval(k,16),verdict=verdict(k,16),median_time_ratio=median(r['ratio'] for r in seed),range_time_ratio=[min(r['ratio'] for r in seed),max(r['ratio'] for r in seed)],states=len(rows),timings=2304,cell_used=sum(r['used']=='cell' for r in rows),max_direction_error=max(r['max_error'] for r in rows),shape_summary=shape_rows),learning=dict(n=16,success=l,interval_one_sided_95=interval(l,16),verdict=verdict(l,16),median_time_ratio=median(r['ratio'] for r in blocks),range_time_ratio=[min(r['ratio'] for r in blocks),max(r['ratio'] for r in blocks)],median_error_ratio=median(r['error_ratio'] for r in blocks),base_hits=sum(r['base_hits'] for r in blocks),route_hits=sum(r['route_hits'] for r in blocks),fits=len(b),bad=sum(int(r['bad']) for r in b),max_overshoot=max(float(r['overshoot']) for r in b),task_summary=taskrows))
 (ROOT/'summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
