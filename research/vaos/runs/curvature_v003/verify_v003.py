"""Independent prediction check, algebraic checks and descriptive frozen-state microbenchmark."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import csv, hashlib, json, math, time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from threadpoolctl import threadpool_info
import run_v003 as m
R=Path(__file__).resolve().parent
P=m.P

def predict(w,x,width):
    k=x.shape[1]*width
    W=w[:k].reshape(x.shape[1],width);b=w[k:k+width];v=w[k+width:k+2*width]
    return np.sum(np.maximum(x@W+b,0)*v,axis=1)+w[-1]

def algebra(w,x,y,width):
    n=len(x); k=x.shape[1]*width
    z=x@w[:k].reshape(x.shape[1],width)+w[k:k+width];h=np.maximum(z,0);a=(z>0)*w[k+width:k+2*width]
    J=np.column_stack([np.einsum('ni,nj->nij',x,a).reshape(n,-1),a,h,np.ones(n)])
    rng=np.random.default_rng(1291);v=rng.normal(size=len(w));u=rng.normal(size=n)
    ker=m.kernel(x@x.T+1,h,a,n);r=predict(w,x,width)-y
    g=(2/n)*J.T@r;lam=.001*np.mean((2/n)*np.sum(J*J,axis=0))+1e-8
    direct=m.explicit_direction(w,x,(h,a,r),lam,g)
    analytic=-(2/n)*m.vjp(x,h,a,cho_solve(m.factor(ker.copy(),lam),r,check_finite=False))
    scale=lambda a,b:float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
    return dict(jvp=scale(m.jvp(x,h,a,v),J@v),vjp=scale(m.vjp(x,h,a,u),J.T@u),kernel=scale(ker,2/n*(J@J.T)),direction=scale(analytic,direct),direct_residual=float(np.linalg.norm((2/n)*(J.T@(J@direct))+lam*direct+g)/max(np.linalg.norm(g),1e-30)),analytic_residual=float(np.linalg.norm((2/n)*(J.T@(J@analytic))+lam*analytic+g)/max(np.linalg.norm(g),1e-30)))

def main():
    assert all(i['num_threads']==1 for i in threadpool_info() if i['user_api']=='blas')
    max_mse=0.;checks=0;fitcount=0;max_alg={};algn=0;keys=set();summary_checks=0
    for line in (R/'frozen.sha256').read_text().splitlines():
        h,path=line.split();assert hashlib.sha256((R/path).read_bytes()).hexdigest()==h
    for stage in ['confirm','small','large']:
        S=P[stage];width=S['width'];raw=[]
        for seed in S['seeds']:
            with (R/f'{stage}_{seed}.csv').open() as f:rows=list(csv.DictReader(f))
            assert len(rows)==4*5*S['repeats']
            with np.load(R/f'{stage}_{seed}_weights.npz',allow_pickle=False) as ws:
                assert len(ws.files)==len(rows)
                for j,row in enumerate(rows):
                    assert int(row['row_id'])==j
                    key=(stage,seed,row['task'],row['method'],int(row['repeat']));assert key not in keys;keys.add(key)
                    xs,ys,w0,_=m.prepare(row['task'],seed,width);w=ws[f'w{j}'];assert w.shape==w0.shape and np.isfinite(w).all();fitcount+=1
                    for x,y,k in zip(xs,ys,('train','val','test')):
                        val=float(np.mean((predict(w,x,width)-y)**2));err=abs(val-float(row[k]));max_mse=max(max_mse,err);checks+=1;assert err<=1e-10*max(1.,abs(val))
                    assert float(row['last_commit'])<=S['budget']+1e-12
                    assert int(row['accepted'])<=int(row['steps'])<=int(row['attempted'])
                    assert int(row['bad'])==0
                    if int(row['hit']):assert 0<=float(row['hit_seconds'])<=S['budget'] and int(row['hit_step'])<=int(row['steps'])
                    else:assert float(row['capped'])==S['budget']
                    # Two seeds per size, all four tasks, both initial and final full-GN states.
                    if seed in S['seeds'][:2] and row['method']=='full' and int(row['repeat'])==0:
                        for state in [w0,w]:
                            a=algebra(state,xs[0],ys[0],width);algn+=1
                            for k,v in a.items():max_alg[k]=max(v,max_alg.get(k,0));assert v<1e-7,(k,v)
            raw.extend(rows)
        expected=len(S['seeds'])*4*5*S['repeats'];assert len(raw)==expected
        # Independently rebuild seed-block success counts from raw records using math + median.
        from statistics import median,geometric_mean
        counts={}
        for method in P['methods']:
            k=0
            for seed in S['seeds']:
                tr=[];er=[];hits=0;basehits=0
                for task in P['tasks']:
                    a=[r for r in raw if int(r['seed'])==seed and r['task']==task and r['method']==method];b=[r for r in raw if int(r['seed'])==seed and r['task']==task and r['method']=='full']
                    tr.append((median(float(r['capped']) for r in a)+1e-6)/(median(float(r['capped']) for r in b)+1e-6));er.append(max(median(float(r['scored_test']) for r in a),1e-15)/max(median(float(r['scored_test']) for r in b),1e-15));hits+=all(int(r['hit']) for r in a);basehits+=all(int(r['hit']) for r in b)
                k+=geometric_mean(tr)<=.8 and geometric_mean(er)<=1 and hits>=basehits
            counts[method]=k
            assert k==json.loads((R/f'{stage}_summary.json').read_text())['primary'][method]['k'];summary_checks+=1
    report=dict(fits=fitcount,independent_prediction_mse_checks=checks,max_abs_mse_difference=max_mse,algebra_states=algn,max_relative_errors=max_alg,independent_success_count_checks=summary_checks,frozen_hashes='PASS',status='PASS')
    (R/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
