import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import argparse,json,time,csv,sys,platform
from pathlib import Path
import numpy as np
import scipy
from scipy.linalg import cho_factor,cho_solve
from scipy.linalg.blas import dsyrk
from scipy.stats import beta
from threadpoolctl import threadpool_info
R=Path(__file__).resolve().parent;P=json.loads((R/'cell_reference_protocol.json').read_text());SHAPES=[tuple(s) for s in P['shapes']]
def rng_for(*seed):return np.random.default_rng(np.random.SeedSequence(seed))
def init(shape,seed):
 d,L,m,n=shape;r=rng_for(seed,d,L,m,n,98817);dims=[d]+[m]*L+[1]
 return [r.normal(size=(a+1,b))*np.sqrt(2/a if i<L else 1/a) for i,(a,b) in enumerate(zip(dims,dims[1:]))]
def forward(x,w):
 h=x;A=[];masks=[]
 for l,W in enumerate(w):
  A.append(np.column_stack((h,np.ones(len(x)))));z=A[-1]@W
  if l<len(w)-1:masks.append(z>0);h=np.maximum(z,0.)
  else:h=z
 return h[:,0],A,masks
def predict(x,w):
 h=x
 for i,W in enumerate(w):
  h=h@W[:-1]+W[-1]
  if i<len(w)-1:h=np.maximum(h,0)
 return h[:,0]
def signals(w,masks,n):
 B=[None]*len(w);B[-1]=np.ones((n,1))
 for l in range(len(w)-2,-1,-1):B[l]=(B[l+1]@w[l+1][:-1].T)*masks[l]
 return B
def explicit(A,B):return np.concatenate([(a[:,:,None]*b[:,None,:]).reshape(len(a),-1) for a,b in zip(A,B)],axis=1)
def vjp(A,B,u):return np.concatenate([(a.T@(u[:,None]*b)).ravel() for a,b in zip(A,B)])
def lower_gram(a):return dsyrk(1.,a,lower=1)
def kernel(A,B):
 K=np.zeros((len(A[0]),len(A[0])))
 for a,b in zip(A,B):K+=lower_gram(a)*lower_gram(b)
 return K
def damping(A,B,p):return .1*sum(np.sum(np.einsum('ij,ij->i',a,a)*np.einsum('ij,ij->i',b,b)) for a,b in zip(A,B))/p+1e-8
def solve(K,r,mu):
 K.flat[::len(K)+1]+=mu
 return cho_solve(cho_factor(K,lower=True,check_finite=False,overwrite_a=True),r,check_finite=False)
def groups(masks,q):
 packed=np.ascontiguousarray(np.packbits(np.concatenate(masks,axis=1),axis=1));key=packed.view(np.dtype((np.void,packed.shape[1]))).ravel()
 _,inv,cnt=np.unique(key,return_inverse=True,return_counts=True);return inv,cnt,int(np.minimum(cnt,q).sum())
def project(A,B,r,info):
 inv,cnt,k=info;q=A[0].shape[1];small=np.flatnonzero(cnt[inv]<=q);order=np.argsort(inv,kind='stable');ends=np.cumsum(cnt);starts=ends-cnt
 aa=[[a[small]] for a in A];bb=[[b[small]] for b in B];rr=[r[small]]
 for j in np.flatnonzero(cnt>q):
  ii=order[starts[j]:ends[j]];Q,_=np.linalg.qr(A[0][ii],mode='reduced')
  for l,(a,b) in enumerate(zip(A,B)):aa[l].append(Q.T@a[ii]);bb[l].append(np.repeat(b[ii[:1]],q,axis=0))
  rr.append(Q.T@r[ii])
 return [np.concatenate(a) for a in aa],[np.concatenate(b) for b in bb],np.concatenate(rr)
def direction(x,w,y,method,baseline=None):
 pred,A,masks=forward(x,w);B=signals(w,masks,len(x));r=pred-y;p=sum(a.size for a in w);n=len(x);mu=damping(A,B,p);k=n;ng=-1;used=method
 if method in ('cell','route'):
  info=groups(masks,x.shape[1]+1);k=info[2];ng=len(info[1]);used='cell' if method=='cell' or (k<=.6*n and k<=.8*p) else baseline
 if used=='dense':
  J=explicit(A,B)
  if p<=n:d=-solve(dsyrk(1.,J,trans=1,lower=1),J.T@r,mu)
  else:d=-J.T@solve(lower_gram(J),r,mu)
 elif used=='kernel':d=-vjp(A,B,solve(kernel(A,B),r,mu))
 elif used=='cell':
  a,b,z=project(A,B,r,info);d=-vjp(a,b,solve(kernel(a,b),z,mu))
 else:raise ValueError(used)
 return d,dict(k=k,groups=ng,used=used,mu=mu)
def data(shape,seed,task=None):
 d,L,m,n=shape;r=rng_for(seed,d,L,m,n,44793);xs=[r.uniform(-1,1,(nn,d)) for nn in (n,256,1024)]
 def fn(x):
  if task=='hinge1':return np.maximum(x[:,0]-.15,0)-.7*np.maximum(-x[:,0]-.3,0)+.2*x[:,0]
  if task=='smooth2':return np.sin(np.pi*x[:,0])+.5*np.cos(1.5*np.pi*x[:,1])+.4*x[:,0]*x[:,1]
  return np.sin(2.5*x[:,0])+.25*np.cos(7*x[:,0])+.2*x[:,0]
 ys=[fn(x) for x in xs];mean=ys[0].mean();std=ys[0].std();return xs,[(y-mean)/std for y in ys]
def csv_write(path,rows):
 with open(path,'w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def csv_read(path):
 with open(path) as f:return list(csv.DictReader(f))
def environment():
 blas=threadpool_info();assert all(x['num_threads']==1 for x in blas if x['user_api']=='blas'),blas
 if not (R/'environment.json').exists():(R/'environment.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),cpu=Path('/proc/cpuinfo').read_text().splitlines()[:12],blas=blas),indent=2))
def fixed(stage,lo,hi):
 seeds=P['development_seeds' if stage=='dev' else 'confirmation_seeds'];methods=['dense','kernel'] if stage=='dev' else P['methods'];base={} if stage=='dev' else json.loads((R/'baseline.json').read_text())
 for seed in seeds[lo:hi]:
  path=R/f'{stage}_{seed}.csv'
  if path.exists():raise FileExistsError(path)
  rows=[]
  for i,s in enumerate(SHAPES):
   xs,ys=data(s,seed);x,y=xs[0],ys[0];w=init(s,seed);p=sum(a.size for a in w);ref,_=direction(x,w,y,'dense')
   for m in methods:direction(x,w,y,m,base.get(str(i)))
   rr=rng_for(seed,i,9817)
   for rep in range(P['fixed_repeats']):
    for m in rr.permutation(methods):
     t=time.perf_counter();v,info=direction(x,w,y,m,base.get(str(i)));elapsed=time.perf_counter()-t;rel=float(np.linalg.norm(v-ref)/max(np.linalg.norm(ref),1e-30))
     rows.append(dict(seed=seed,shape=i,d=s[0],depth=s[1],width=s[2],n=s[3],p=p,method=m,repeat=rep,seconds=elapsed,relative_direction_error=rel,**info))
  csv_write(path,rows);print(stage,seed,len(rows),flush=True)
def choose():
 rows=sum([csv_read(R/f'dev_{seed}.csv') for seed in P['development_seeds']],[])
 b={str(i):min(['dense','kernel'],key=lambda m:np.median([float(r['seconds']) for r in rows if int(r['shape'])==i and r['method']==m])) for i in range(len(SHAPES))}
 (R/'baseline.json').write_text(json.dumps(b,indent=2));print(b,flush=True)
def unflatten(v,w):
 out=[];p=0
 for a in w:out.append(v[p:p+a.size].reshape(a.shape));p+=a.size
 return out
def fit(shape,task,seed,method,rep,base):
 xs,ys=data(shape,seed,task);x,y=xs[0],ys[0];w=init(shape,seed);n=len(x);budget=P['learning_budget'];target=P['learning_target'];start=time.perf_counter();loss=float(np.mean((predict(x,w)-y)**2));val=float(np.mean((predict(xs[1],w)-ys[1])**2));last=time.perf_counter()-start
 hit=last if val<=target and last<=budget else None;steps=0;attempt=0;cells=0;ks=[];bad=False;fail=0;ls_evals=0
 for step in range(200):
  if time.perf_counter()-start>=budget:break
  attempt+=1;pred,A,masks=forward(x,w);B=signals(w,masks,len(x));g=2/n*vjp(A,B,pred-y);u,info=direction(x,w,y,base if method=='baseline' else 'route',base);gd=float(g@u);dw=unflatten(u,w)
  if not np.isfinite(gd) or not np.all(np.isfinite(u)):bad=True;break
  if gd>=0:break
  accepted=False;eta=1.
  for _ in range(12):
   wp=[a+eta*b for a,b in zip(w,dw)];lp=float(np.mean((predict(x,wp)-y)**2));ls_evals+=1
   if np.isfinite(lp) and lp<=loss+1e-4*eta*gd:accepted=True;break
   eta*=.5
  if not accepted:wp=w;lp=loss
  vv=float(np.mean((predict(xs[1],wp)-ys[1])**2));elapsed=time.perf_counter()-start
  if elapsed>budget:break
  if not np.isfinite(vv):bad=True;break
  w,loss,val=wp,lp,vv;steps+=1;last=elapsed;cells+=int(info['used']=='cell');ks.append(info['k']/n)
  if hit is None and val<=target:hit=elapsed
  fail=0 if accepted else fail+1
  if fail>=3:break
 wall=time.perf_counter()-start;test=float(np.mean((predict(xs[2],w)-ys[2])**2))
 row=dict(seed=seed,task=task,d=shape[0],depth=shape[1],width=shape[2],n=n,p=sum(a.size for a in w),method=method,repeat=rep,base=base,budget=budget,hit=int(hit is not None and not bad),capped=hit if hit is not None and not bad else budget,train=loss,val=val,test=test,bad=int(bad),steps=steps,attempt=attempt,cell_steps=cells,mean_compressed_ratio=float(np.mean(ks)) if ks else 1.,last_commit=last,wall=wall,overshoot=max(0.,wall-budget),line_evals=ls_evals)
 return row,np.concatenate([a.ravel() for a in w])
def learning(lo,hi):
 b=json.loads((R/'baseline.json').read_text());shapes=[tuple(s) for s in P['learning_shapes']]
 for seed in P['learning_seeds'][lo:hi]:
  path=R/f'learning_{seed}.csv'
  if path.exists():raise FileExistsError(path)
  rows=[];weights={}
  for i,(s,task) in enumerate(zip(shapes,P['learning_tasks'])):
   base=b[str(SHAPES.index(s))];rng=rng_for(seed,i,5571)
   for rep in range(P['learning_repeats']):
    for method in rng.permutation(['baseline','route']):
     row,w=fit(s,task,seed,method,rep,base);key=f'{task}_{method}_{rep}';row['weight_key']=key;rows.append(row);weights[key]=w
  csv_write(path,rows);np.savez_compressed(R/f'learning_{seed}_weights.npz',**weights);print('learning',seed,len(rows),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['dev','choose','confirm','learning']);ap.add_argument('lo',type=int,nargs='?',default=0);ap.add_argument('hi',type=int,nargs='?',default=1000);args=ap.parse_args();environment()
 if args.stage=='choose':choose()
 elif args.stage=='learning':learning(args.lo,args.hi)
 else:fixed(args.stage,args.lo,args.hi)
if __name__=='__main__':main()
