"""Independent checks of the algebra and saved results; no fitting or tuning."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import csv,json,hashlib
from pathlib import Path
import numpy as np
import run as R
from scipy.stats import beta
ROOT=Path(__file__).resolve().parent

def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def pred_independent(x,w):
    h=np.asarray(x)
    for i,W in enumerate(w):
        z=h@W[:-1]+W[-1,:]
        h=(z+np.abs(z))*.5 if i<len(w)-1 else z
    return h.ravel()
def verify():
    errors={k:0. for k in ['finite_difference','projected_j','normal_matrix','normal_rhs','kernel','direction','residual','saved_mse_absolute']}
    states=0;fd_components=0;projection_rows=0;rank_deficient=0
    for dim in (1,2,8):
      for depth in (1,2,3):
       for case in range(3):
        shape=(dim,depth,5,48);seed=9900+100*dim+10*depth+case
        w=R.init(shape,seed);x,y=R.data(shape,seed);x=x[0];y=y[0]
        if case==2: x=np.repeat(x[:8],6,axis=0)
        pred,A,masks=R.forward(x,w);B=R.signals(w,masks,len(x));r=pred-y;J=R.explicit(A,B);p=J.shape[1]
        # Independent group reconstruction from Python boolean tuples, and explicit Q.
        cells={}
        for i,pattern in enumerate(np.concatenate(masks,axis=1)):cells.setdefault(tuple(pattern),[]).append(i)
        info=R.groups(masks,dim+1);inv,cnt,k=info
        # Match projected ordering without relying on factorized projection logic.
        qcols=[];small=np.flatnonzero(cnt[inv]<=dim+1)
        if len(small):qcols.append(np.eye(len(x))[:,small])
        for gid in np.flatnonzero(cnt>dim+1):
            ii=np.flatnonzero(inv==gid);q,_=np.linalg.qr(np.column_stack((x[ii],np.ones(len(ii)))))
            if np.linalg.matrix_rank(np.column_stack((x[ii],np.ones(len(ii)))))<q.shape[1]:rank_deficient+=1
            Q=np.zeros((len(x),q.shape[1]));Q[ii,:]=q;qcols.append(Q)
        Q=np.concatenate(qcols,axis=1);assert Q.shape==(len(x),k) and len(cells)==len(cnt)
        a,b,z=R.project(A,B,r,info);Jc=R.explicit(a,b)
        assert np.max(np.abs(Q.T@Q-np.eye(k)))<1e-12
        errors['projected_j']=max(errors['projected_j'],rel(Jc,Q.T@J));errors['normal_matrix']=max(errors['normal_matrix'],rel(Jc.T@Jc,J.T@J));errors['normal_rhs']=max(errors['normal_rhs'],rel(Jc.T@z,J.T@r))
        K=R.kernel(a,b);Ks=np.tril(K)+np.tril(K,-1).T;errors['kernel']=max(errors['kernel'],rel(Ks,Jc@Jc.T))
        mu=R.damping(A,B,p);d0=np.linalg.solve(J.T@J+mu*np.eye(p),-J.T@r);d1,_=R.direction(x,w,y,'cell');errors['direction']=max(errors['direction'],rel(d1,d0));errors['residual']=max(errors['residual'],rel((J.T@J+mu*np.eye(p))@d1,-J.T@r))
        flat=np.concatenate([W.ravel() for W in w]);fd=np.empty_like(J);eps=1e-6
        for j in range(p):
            e=np.zeros(p);e[j]=eps;fd[:,j]=(pred_independent(x,R.unflatten(flat+e,w))-pred_independent(x,R.unflatten(flat-e,w)))/(2*eps)
        errors['finite_difference']=max(errors['finite_difference'],rel(fd,J));fd_components+=fd.size;projection_rows+=k;states+=1
    assert errors['finite_difference']<1e-6,errors
    assert max(errors[key] for key in ['projected_j','normal_matrix','normal_rhs','kernel','direction','residual'])<1e-9,errors
    count=0
    for seed in R.P['learning_seeds']:
      with np.load(ROOT/f'learning_{seed}_weights.npz',allow_pickle=False) as ar:
       for row in R.csv_read(ROOT/f'learning_{seed}.csv'):
        s=tuple(map(int,[row['d'],row['depth'],row['width'],row['n']]));w=R.unflatten(ar[row['weight_key']],R.init(s,seed));xs,ys=R.data(s,seed,row['task'])
        for x,y,metric in zip(xs,ys,['train','val','test']):errors['saved_mse_absolute']=max(errors['saved_mse_absolute'],abs(np.mean((pred_independent(x,w)-y)**2)-float(row[metric])));count+=1
    assert count==576 and errors['saved_mse_absolute']<1e-10
    for line in (ROOT/'frozen.sha256').read_text().splitlines():
        h,p=line.split();assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    out={'status':'PASS','states':states,'finite_difference_components':fd_components,'projected_rows':projection_rows,'rank_deficient_compressed_cells':rank_deficient,'saved_mse_checks':count,'frozen_source_protocol_hashes':'PASS','max_errors':errors}
    (ROOT/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':verify()
