import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import csv, json, sys, time, platform
from pathlib import Path
import numpy as np
import scipy
from scipy.linalg import cho_factor,cho_solve
from threadpoolctl import threadpool_info
import previous_network as old
import reference_network_v001 as ref
R=Path(__file__).resolve().parent
P=json.loads((R/'protocol_v003.json').read_text())
prior=json.loads((R/'prior_selection.json').read_text())['selected']

def prepare(task,seed,width):
    old.WIDTH=ref.WIDTH=width
    return old.prepare(task,seed)

def jvp(x,h,a,v):
    W,b,c,d=old.unpack(v,x.shape[1])
    return np.sum(a*(x@W+b),axis=1)+h@c+d

def vjp(x,h,a,u):
    t=a*u[:,None]
    return np.concatenate([(x.T@t).ravel(),t.sum(axis=0),h.T@u,[u.sum()]])

def kernel(input_gram,h,a,n):
    return (2/n)*(input_gram*(a@a.T)+h@h.T+1.)

def factor(B,lam):
    B.flat[::len(B)+1]+=lam
    return cho_factor(B,lower=True,check_finite=False)

def explicit_direction(w,x,cache,lam,g):
    A=old.jacobian(w,x,cache)*np.sqrt(2/len(x))
    if A.shape[0]<A.shape[1]:
        fac=factor(A@A.T,lam)
        return -(g-A.T@cho_solve(fac,A@g,check_finite=False))/lam
    return -cho_solve(factor(A.T@A,lam),g,check_finite=False)

def pcg(op,b,pre,maxit=24,tol=.001):
    # Fixed SPD preconditioner within each solve; current operator held fixed.
    u=np.zeros_like(b); r=b.copy(); norm=max(np.linalg.norm(b),1e-30)
    if np.linalg.norm(r)<=tol*norm:return u,0,0.
    z=pre(r); p=z.copy(); rz=float(r@z); i=0
    for i in range(1,maxit+1):
        Ap=op(p); denom=float(p@Ap)
        if not np.isfinite(denom) or denom<=0 or not np.isfinite(rz) or rz<=0:break
        alpha=rz/denom;u+=alpha*p;r-=alpha*Ap
        if np.linalg.norm(r)<=tol*norm:break
        z=pre(r); new=float(r@z);p=z+(new/rz)*p;rz=new
    return u,i,float(np.linalg.norm(op(u)-b)/norm)

def fit(task,seed,width,method,repeat,budget,prep,fixed_steps=None):
    old.WIDTH=ref.WIDTH=width
    xs,ys,w0,_=prep;x=xs[0];y=ys[0];n=len(x)
    alpha=prior[task]['full_gn']['configuration']
    start=time.perf_counter();deadline=budget if fixed_steps is None else float('inf')
    w=w0.copy();rng=np.random.default_rng(np.random.SeedSequence([seed,P['tasks'].index(task),width,9917]))
    input_gram=x@x.T+1 if method in ('kernel_exact','dual_cache_pcg') else None
    loss,g,cache=old.loss_gradient(w,x,y);val=float(np.mean((old.predict(w,xs[1])-ys[1])**2))
    elapsed=time.perf_counter()-start;last=elapsed if elapsed<=deadline else 0.
    hit=elapsed if val<=P['target'] and elapsed<=deadline else None;hit_step=0 if hit is not None else -1
    done=attempted=accepted_count=builds=committed_builds=evals=fail=age=cg_total=cg_slow=cg_bad=0
    max_res=0.;res_sum=0.;solve_s=0.;bad=False;force=True;pre=None
    for k in range(P['max_steps'] if fixed_steps is None else fixed_steps):
        if time.perf_counter()-start>=deadline:break
        if not np.all(np.isfinite(g)) or not np.isfinite(loss) or loss>1e12:bad=True;break
        if np.max(np.abs(g))<=1e-10:break
        attempted+=1;t0=time.perf_counter();h,a,r=cache
        diag=old.diagonal_gn(x,cache);lam=float(alpha*diag.mean()+1e-8)
        def primal(v):return (2/n)*vjp(x,h,a,jvp(x,h,a,v))+lam*v
        def dual(u):return (2/n)*jvp(x,h,a,vjp(x,h,a,u))+lam*u
        iterations=0;res=0.
        if method=='full':
            d=explicit_direction(w,x,cache,lam,g);builds+=1
        elif method=='kernel_exact':
            fac=factor(kernel(input_gram,h,a,n),lam);builds+=1
            d=-(2/n)*vjp(x,h,a,cho_solve(fac,r,check_finite=False))
        elif method=='cg_diag':
            d,iterations,res=pcg(primal,-g,lambda v:v/(diag+lam));builds+=1
        elif method=='cg_sketch32':
            if force or age>=8:
                idx=rng.choice(n,32,replace=False);A=old.jacobian(w,x[idx],(h[idx],a[idx],r[idx]))*np.sqrt(2/len(idx))
                lam0=lam;fac=factor(A@A.T,lam0);builds+=1;age=0;force=False
                pre=lambda v,A=A,lam0=lam0,fac=fac:(v-A.T@cho_solve(fac,A@v,check_finite=False))/lam0
            d,iterations,res=pcg(primal,-g,pre)
        elif method=='dual_cache_pcg':
            if force or age>=8:
                fac=factor(kernel(input_gram,h,a,n),lam);builds+=1;age=0;force=False
                pre=lambda u,fac=fac:cho_solve(fac,u,check_finite=False)
            u,iterations,res=pcg(dual,r,pre);d=-(2/n)*vjp(x,h,a,u)
        else:raise ValueError(method)
        # For every iterative arm, measure true current *primal* residual.
        if method not in ('full','kernel_exact'):
            pres=float(np.linalg.norm(primal(d)+g)/max(np.linalg.norm(g),1e-30))
            force=iterations>12 or res>.001 or pres>.001
        else:pres=0.
        solve_s+=time.perf_counter()-t0
        proposed,_,eta,trials,accepted=old.armijo(w,loss,g,d,x,y,1.)
        evals+=trials
        trial,gg,cc=old.loss_gradient(proposed,x,y);vv=float(np.mean((old.predict(proposed,xs[1])-ys[1])**2))
        elapsed=time.perf_counter()-start
        if elapsed>deadline:break
        if not np.isfinite(trial) or not np.isfinite(vv) or not np.all(np.isfinite(gg)):bad=True;break
        done+=1;accepted_count+=int(accepted);committed_builds=builds;age+=1
        cg_total+=iterations;cg_slow+=int(iterations>12);cg_bad+=int(pres>.001);res_sum+=pres;max_res=max(max_res,pres)
        fail=0 if accepted else fail+1
        if not accepted:force=True
        w,loss,g,cache,val=proposed,trial,gg,cc,vv;last=elapsed
        if hit is None and val<=P['target']:hit=elapsed;hit_step=done
        if fail>=3:break
    wall=time.perf_counter()-start;test=float(np.mean((old.predict(w,xs[2])-ys[2])**2))
    return dict(task=task,seed=seed,width=width,p=len(w),method=method,repeat=repeat,budget=budget,alpha=float(alpha),steps=done,attempted=attempted,accepted=accepted_count,builds=committed_builds,hit=int(hit is not None and not bad),hit_step=hit_step if not bad else -1,hit_seconds=hit if hit is not None and not bad else '',capped=hit if hit is not None and not bad else budget,train=loss,val=val,test=test,scored_test=test if not bad else 1e12,bad=int(bad),last_commit=last,wall=wall,overshoot=max(0,wall-budget) if fixed_steps is None else 0,solve_s=solve_s,line_evals=evals,cg_iters=cg_total,cg_slow_steps=cg_slow,cg_bad_residual_steps=cg_bad,mean_primal_residual=res_sum/max(done,1),max_primal_residual=max_res),w

def run(stage,lo=0,hi=None):
    S=P[stage];width=S['width'];budget=S['budget'];repeats=S['repeats'];methods=P['methods']
    blas=threadpool_info();assert all(x['num_threads']==1 for x in blas if x['user_api']=='blas'),blas
    if not (R/'environment.json').exists():
        (R/'environment.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),cpu=Path('/proc/cpuinfo').read_text().splitlines()[:12],blas=blas),indent=2))
    prep=prepare('interaction8',79991,width)
    for method in methods:fit('interaction8',79991,width,method,0,budget,prep,fixed_steps=3)
    for seed in S['seeds'][lo:hi]:
        path=R/f'{stage}_{seed}.csv'
        if path.exists():raise FileExistsError(path)
        rows=[];weights=[]
        for task in P['tasks']:
            prep=prepare(task,seed,width)
            for repeat in range(repeats):
                order=np.random.default_rng(np.random.SeedSequence([83719,seed,P['tasks'].index(task),repeat,width])).permutation(len(methods))
                for i in order:
                    row,w=fit(task,seed,width,methods[i],repeat,budget,prep);row['row_id']=len(rows);rows.append(row);weights.append(w)
        tmp=path.with_suffix('.tmp')
        with tmp.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        np.savez_compressed(R/f'{stage}_{seed}_weights.npz',**{f'w{i}':w for i,w in enumerate(weights)});tmp.replace(path)
        print(stage,seed,len(rows),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0,int(sys.argv[3]) if len(sys.argv)>3 else None)
