"""Post-hoc mechanism diagnostic, not a new learning-speed confirmation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import csv,json,time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_solve
from threadpoolctl import threadpool_info
import run_v003 as m
R=Path(__file__).resolve().parent
WIDTHS=[24,96,384,1536]; TASKS=['smooth2','interaction8']; SEEDS=[79001,79002,79003]; REPS=7

def main():
    assert all(i['num_threads']==1 for i in threadpool_info() if i['user_api']=='blas')
    rows=[];rng=np.random.default_rng(8801)
    for width in WIDTHS:
        for task in TASKS:
            for seed in SEEDS:
                xs,ys,w,_=m.prepare(task,seed,width);x=xs[0];n=len(x);_,g,cache=m.old.loss_gradient(w,x,ys[0]);h,a,r=cache
                lam=float(m.prior[task]['full_gn']['configuration']*m.old.diagonal_gn(x,cache).mean()+1e-8)
                def full():return m.explicit_direction(w,x,cache,lam,g)
                def direct_dual():
                    J=m.old.jacobian(w,x,cache);B=(2/n)*(J@J.T)
                    return -(2/n)*(J.T@cho_solve(m.factor(B,lam),r,check_finite=False))
                def structured():return -(2/n)*m.vjp(x,h,a,cho_solve(m.factor(m.kernel(x@x.T+1,h,a,n),lam),r,check_finite=False))
                fs={'full':full,'explicit_dual_rhs':direct_dual,'kernel_exact':structured}
                ref=full()
                for name,f in fs.items():
                    q=f(); assert np.linalg.norm(q-ref)/max(np.linalg.norm(ref),1e-30)<1e-6
                for rep in range(REPS):
                    for name in rng.permutation(list(fs)):
                        t=time.perf_counter_ns();q=fs[name]();ns=time.perf_counter_ns()-t
                        rel=float(np.linalg.norm(q-ref)/max(np.linalg.norm(ref),1e-30));rows.append(dict(width=width,task=task,seed=seed,repeat=rep,p=len(w),n=n,method=name,ns=ns,relative_direction_error=rel))
    with (R/'direction_benchmark.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    out=[]
    for width in WIDTHS:
        for task in TASKS:
            q=[r for r in rows if r['width']==width and r['task']==task];med={};per={}
            for name in ['full','explicit_dual_rhs','kernel_exact']:
                z=[r for r in q if r['method']==name];med[name]=float(np.median([r['ns'] for r in z]))/1e6
                per[name]=[float(np.median([r['ns'] for r in z if r['seed']==s])) for s in SEEDS]
            a=np.array(per['kernel_exact']);b=np.array(per['full']);c=np.array(per['explicit_dual_rhs']);out.append(dict(width=width,task=task,p=q[0]['p'],n=q[0]['n'],median_ms=med,kernel_over_full=float(np.median(a/b)),kernel_over_explicit_dual_rhs=float(np.median(a/c)),kernel_over_full_range=[float(np.min(a/b)),float(np.max(a/b))]))
    report=dict(status='posthoc mechanism diagnostic, 24 independent initial states, no training',repeats=REPS,timed='direction from precomputed h,a,r,g,damping; J build, Gram build, solves included; structured recomputes input Gram each call',rows=len(rows),max_relative_direction_error=max(r['relative_direction_error'] for r in rows),results=out)
    (R/'direction_benchmark_summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=1))
if __name__=='__main__':main()
