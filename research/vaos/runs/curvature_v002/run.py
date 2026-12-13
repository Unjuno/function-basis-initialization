import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time,csv,sys,platform
from pathlib import Path
import numpy as np,scipy
from scipy.linalg import cho_factor,cho_solve
from threadpoolctl import threadpool_info
import previous_network as old
import reference_network_v001 as ref
R=Path(__file__).resolve().parent; P=json.loads((R/'protocol_v002.json').read_text()); prior=json.loads((R/'prior_selection.json').read_text())['selected']
def prepare(task,seed,width):
    old.WIDTH=ref.WIDTH=width
    return old.prepare(task,seed)
def build(w,x,cache,idx,alpha):
    h,a,r=cache; J=old.jacobian(w,x[idx],(h[idx],a[idx],r[idx])); A=J*np.sqrt(2/len(idx)); lam=float(alpha*old.diagonal_gn(x,cache).mean()+1e-8); dual=A.shape[0]<A.shape[1]; B=A@A.T if dual else A.T@A; B.flat[::len(B)+1]+=lam
    return J,A,lam,dual,cho_factor(B,lower=True,check_finite=False)
def solve(A,lam,dual,fac,g):
    if dual:return -(g-A.T@cho_solve(fac,A@g,check_finite=False))/lam
    return -cho_solve(fac,g,check_finite=False)
def fit(task,seed,width,method,repeat,budget,prep,steps=None):
    old.WIDTH=ref.WIDTH=width; xs,ys,w0,_=prep; x=xs[0]; y=ys[0]; alpha=prior[task]['full_gn']['configuration']; lr=prior[task]['adam']['configuration']; sketch=method.startswith('sketch'); adaptive='adaptive' in method
    start=time.perf_counter(); w=w0.copy(); rng=np.random.default_rng(np.random.SeedSequence([seed,P['tasks'].index(task),width,12379])); m=np.zeros_like(w); v=m.copy(); loss,g,cache=old.loss_gradient(w,x,y); val=float(np.mean((old.predict(w,xs[1])-ys[1])**2)); elapsed=time.perf_counter()-start; deadline=budget if steps is None else np.inf; hit=elapsed if val<=P['target'] and elapsed<=deadline else None; hit_step=0 if hit is not None else -1
    done=attempted=builds=committed_builds=evals=rejects=accepted_count=fail=age=mismatch_n=mismatch_triggers=bt_triggers=age_triggers=0; bad=False; last=elapsed if elapsed<=deadline else 0.; force=True; mismatch_sum=build_s=monitor_s=max_rho=0.
    for k in range(steps if steps is not None else P['max_steps']):
        if time.perf_counter()-start>=deadline:break
        if not np.all(np.isfinite(g)) or not np.isfinite(loss) or loss>1e12:bad=True;break
        if np.max(np.abs(g))<=1e-10:break
        attempted+=1
        if method=='adam':
            m=.9*m+.1*g; v=.999*v+.001*g*g; proposed=w-lr*(m/(1-.9**(k+1)))/(np.sqrt(v/(1-.999**(k+1)))+1e-8); trials=0; accepted=True
        else:
            refresh=force or method in ('full','sketch_fresh') or ('fixed10' in method and k%10==0) or (adaptive and age>=32)
            if refresh:
                if adaptive and age>=32 and not force:age_triggers+=1
                t0=time.perf_counter(); idx=rng.choice(len(x),64,replace=False) if sketch else np.arange(len(x)); J,A,lam,dual,fac=build(w,x,cache,idx,alpha); builds+=1; build_s+=time.perf_counter()-t0; age=0; force=False
            d=solve(A,lam,dual,fac,g); proposed,_,eta,trials,accepted=old.armijo(w,loss,g,d,x,y,1.); evals+=trials; rejects+=trials-int(accepted)
        trial,gg,cc=old.loss_gradient(proposed,x,y); vv=float(np.mean((old.predict(proposed,xs[1])-ys[1])**2))
        if adaptive and accepted:
            t0=time.perf_counter(); delta=cc[2][idx]-cache[2][idx]; pred=J@(proposed-w); rho=float(np.linalg.norm(delta-pred)/max(np.linalg.norm(delta),np.linalg.norm(pred),1e-12)); monitor_s+=time.perf_counter()-t0; force=rho>.25 or trials>2
        elif method!='adam' and not accepted:force=True
        elapsed=time.perf_counter()-start
        if elapsed>deadline:break
        if not np.isfinite(trial) or trial>1e12 or not np.isfinite(vv) or not np.all(np.isfinite(gg)):bad=True;break
        if adaptive and accepted:mismatch_sum+=rho; mismatch_n+=1; max_rho=max(max_rho,rho); mismatch_triggers+=int(rho>.25); bt_triggers+=int(trials>2)
        done+=1; age+=1; committed_builds=builds; accepted_count+=int(accepted); fail=0 if accepted else fail+1; w,loss,g,cache,val=proposed,trial,gg,cc,vv; last=elapsed
        if hit is None and val<=P['target']:hit=elapsed;hit_step=done
        if fail>=3:break
    wall=time.perf_counter()-start; test=float(np.mean((old.predict(w,xs[2])-ys[2])**2))
    return dict(task=task,seed=seed,width=width,p=len(w),method=method,repeat=repeat,budget=budget,alpha=float(alpha),lr=float(lr),steps=done,attempted=attempted,accepted=accepted_count,builds=builds,committed_builds=committed_builds,line_evals=evals,rejects=rejects,hit=int(hit is not None and not bad),hit_step=hit_step if not bad else -1,hit_seconds=hit if hit is not None and not bad else '',capped=hit if hit is not None and not bad else budget,train=loss,val=val,test=test,scored_test=test if not bad else 1e12,bad=int(bad),last_commit=last,wall=wall,overshoot=max(0,wall-budget) if steps is None else 0,build_s=build_s,monitor_s=monitor_s,mismatch_mean=mismatch_sum/max(1,mismatch_n),mismatch_max=max_rho,mismatch_triggers=mismatch_triggers,bt_triggers=bt_triggers,age_triggers=age_triggers),w
def run(stage,lo,hi):
    methods=P['methods']; width=24 if stage=='confirm' else 96; seeds=P['seeds'] if stage=='confirm' else list(range(6201,6209)); repeats=2 if stage=='confirm' else 1; budget=P['budget'] if stage=='confirm' else .08
    prep=prepare('interaction8',99991,width)
    for method in methods:fit('interaction8',99991,width,method,0,budget,prep,steps=4)
    for seed in seeds[lo:hi]:
        rows=[]; weights=[]
        for task in P['tasks']:
            prep=prepare(task,seed,width)
            for repeat in range(repeats):
                order=np.random.default_rng(np.random.SeedSequence([77719,seed,P['tasks'].index(task),repeat,width])).permutation(len(methods))
                for i in order:
                    row,w=fit(task,seed,width,methods[i],repeat,budget,prep); row['row_id']=len(rows); rows.append(row); weights.append(w)
        path=R/f'{stage}_{seed}.csv'; tmp=path.with_suffix('.tmp')
        with tmp.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader();writer.writerows(rows)
        np.savez_compressed(R/f'{stage}_{seed}_weights.npz',**{f'w{i}':w for i,w in enumerate(weights)}); tmp.replace(path); print(stage,seed,len(rows),flush=True)
if __name__=='__main__':
    if not (R/'environment.json').exists():(R/'environment.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),cpu=open('/proc/cpuinfo').read().splitlines()[:12],blas=threadpool_info()),indent=2))
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
