import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import numpy as np, scipy, time, json, sys, argparse, platform
from scipy.linalg import svd
from scipy.linalg.blas import dsyrk
from threadpoolctl import threadpool_info
from pathlib import Path
import cell_reference as C
R=Path(__file__).resolve().parent;P=json.loads((R/'protocol.json').read_text());CONDS=[(d,k,f) for f in P['families'][:3] for d in P['dimensions'] for k in P['latent']]+[(d,d,'full') for d in P['dimensions']];shape=lambda d:(d,P['depth'],P['width'],P['n'])
def data(c,seed):
 d,k,f=c;g=C.rng_for(seed,d,k,P['families'].index(f),77519);X=[];Y=[]
 if f in ('affine','noisy'):V=np.linalg.qr(g.normal(size=(d,k)),mode='reduced')[0]*np.sqrt(d/k)
 if f=='curved':V=np.linalg.qr(g.normal(size=(d,d)))[0]
 for n in (P['n'],256,1024):
  z=g.uniform(-1,1,(n,k))
  if f in ('affine','noisy'):
   x=z@V.T
   if f=='noisy':x+=.01*g.normal(size=x.shape)
  elif f=='curved':
   cols=[z[:,i] for i in range(k)]
   for j in range(d-k):cols.append(np.sqrt(2/3)*(np.sin if (j//k)%2==0 else np.cos)(np.pi*(1+j//(2*k))*z[:,j%k]))
   x=np.column_stack(cols)@V
  else:x=z
  y=np.sin(2.5*z[:,0])+.25*np.cos(7*z[:,0])+.2*z[:,0]
  if k>=2:y+=.5*np.cos(2*z[:,1])+.35*z[:,0]*z[:,1]
  if k>=4:y+=.3*np.sin(3*z[:,2])+.25*z[:,2]*z[:,3]
  X.append(x);Y.append(y)
 mean=Y[0].mean();sd=Y[0].std();return X,[(y-mean)/sd for y in Y]
def prepare(x):
 t=time.perf_counter();a=np.column_stack((x,np.ones(len(x))));u,s,vt=svd(a,full_matrices=False,check_finite=False);q=int(np.sum(s>1e-12*s[0]));v=vt[:q].T;z=a@v;tail=float(np.linalg.norm(a-z@v.T)/np.linalg.norm(a));return v,z,q,tail,time.perf_counter()-t
def solve(A,B,r,mu,p,mode):
 if mode=='dense':
  J=C.explicit(A,B)
  if p<=len(r):return -C.solve(dsyrk(1.,J,trans=1,lower=1),J.T@r,mu)
  return -J.T@C.solve(C.lower_gram(J),r,mu)
 return -C.vjp(A,B,C.solve(C.kernel(A,B),r,mu))
def baseline(A,B,r,mu,p,masks,mode):
 if mode=='cell':
  info=C.groups(masks,A[0].shape[1]);k=info[2]
  if k<=.6*len(r) and k<=.8*p:
   a,b,z=C.project(A,B,r,info);return solve(a,b,z,mu,p,'kernel'),k,'cell'
  mode='kernel'
 return solve(A,B,r,mu,p,mode),len(r),mode
def jvp(A,B,d,w):return sum(np.einsum('ij,ij->i',a@u,b) for a,b,u in zip(A,B,C.unflatten(d,w)))
def direction(x,w,y,m,base='kernel',prep=None):
 pred,A,masks=C.forward(x,w);B=C.signals(w,masks,len(x));r=pred-y;p=sum(a.size for a in w);n=len(x);mu=C.damping(A,B,p);k=n;pe=p;fallback=0;cert=-1.;used=m
 if m in ('dense','kernel','cell'):d,k,used=baseline(A,B,r,mu,p,masks,m)
 else:
  v,z,q,tail,_=prep
  if q>.8*A[0].shape[1]:d,k,used=baseline(A,B,r,mu,p,masks,base)
  else:
   aa=[z]+A[1:];bb=B;rr=r;pe=p-(A[0].shape[1]-q)*B[0].shape[1];used='param'
   if m=='manifold':
    info=C.groups(masks,q);kk=info[2]
    if kk<=.6*n and kk<=.8*pe:aa,bb,rr=C.project(aa,bb,rr,info);k=kk;used='manifold_cell'
   dr=solve(aa,bb,rr,mu,pe,'dense' if pe<=len(rr) else 'kernel');cut=q*B[0].shape[1];d=np.concatenate(((v@dr[:cut].reshape(q,-1)).ravel(),dr[cut:]))
   g=C.vjp(A,B,r);e=C.vjp(A,B,r+jvp(A,B,d,w))+mu*d;cert=float(np.linalg.norm(e)/max(np.linalg.norm(g),1e-30))
   if not np.isfinite(cert) or cert>1e-7:fallback=1;d=solve(A,B,r,mu,p,'kernel');used='fallback';k=n;pe=p
 return d,dict(k=k,pe=pe,used=used,fallback=fallback,normal_residual=cert)
def env():
 info=threadpool_info();assert all(a['num_threads']==1 for a in info if a['user_api']=='blas'),info
 if not (R/'environment.json').exists():(R/'environment.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),cpu=Path('/proc/cpuinfo').read_text().splitlines()[:12],blas=info),indent=2))
def fixed(stage,lo,hi):
 seeds=P['development' if stage=='dev' else 'confirmation'];methods=P['methods'][:3] if stage=='dev' else P['methods'];bm={} if stage=='dev' else json.loads((R/'baseline.json').read_text())
 for seed in seeds[lo:hi]:
  path=R/f'{stage}_{seed}.csv';assert not path.exists();rows=[]
  for i,c in enumerate(CONDS):
   d,lk,f=c;xs,ys=data(c,seed);x,y=xs[0],ys[0];w=C.init(shape(d),seed+31);prep=prepare(x);base=bm.get(str(i),'kernel');ref,_=direction(x,w,y,'kernel')
   for m in methods:direction(x,w,y,m,base,prep)
   rng=C.rng_for(seed,i,16271)
   for rep in range(P['repeats']):
    for m in rng.permutation(methods):
     t=time.perf_counter();v,info=direction(x,w,y,m,base,prep);elapsed=time.perf_counter()-t;rel=float(np.linalg.norm(v-ref)/max(np.linalg.norm(ref),1e-30));rows.append(dict(seed=seed,condition=i,d=d,latent=lk,family=f,n=len(x),p=sum(a.size for a in w),method=m,repeat=rep,seconds=elapsed,prep_seconds=prep[4],input_rank=prep[2],input_tail=prep[3],rel_direction=rel,**info))
  C.csv_write(path,rows);print(stage,seed,len(rows),flush=True)
def choose():
 rows=sum([C.csv_read(R/f'dev_{s}.csv') for s in P['development']],[]);b={str(i):min(P['methods'][:3],key=lambda m:np.median([float(r['seconds']) for r in rows if int(r['condition'])==i and r['method']==m])) for i in range(len(CONDS))};(R/'baseline.json').write_text(json.dumps(b,indent=2))
def fit(c,seed,m,rep,base):
 d,k,f=c;xs,ys=data(c,seed);x,y=xs[0],ys[0];w=C.init(shape(d),seed+31);n=len(x);budget=P['budget'];start=time.perf_counter();prep=prepare(x) if m=='manifold' else None
 loss=float(np.mean((C.predict(x,w)-y)**2));val=float(np.mean((C.predict(xs[1],w)-ys[1])**2));last=time.perf_counter()-start;hit=last if val<=P['target'] and last<=budget else None;steps=attempt=bad=fail=cells=params=fallbacks=ls=0;ks=[];certmax=0.
 for _ in range(150):
  if time.perf_counter()-start>=budget:break
  attempt+=1;pred,A,mask=C.forward(x,w);B=C.signals(w,mask,n);g=2/n*C.vjp(A,B,pred-y);u,info=direction(x,w,y,base if m=='baseline' else m,base,prep);gd=float(g@u);dw=C.unflatten(u,w)
  if not np.isfinite(gd) or not np.all(np.isfinite(u)):bad=1;break
  if gd>=0:break
  accepted=False;eta=1.
  for _ in range(12):
   wp=[a+eta*z for a,z in zip(w,dw)];lp=float(np.mean((C.predict(x,wp)-y)**2));ls+=1
   if np.isfinite(lp) and lp<=loss+1e-4*eta*gd:accepted=True;break
   eta*=.5
  if not accepted:wp=w;lp=loss
  vv=float(np.mean((C.predict(xs[1],wp)-ys[1])**2));elapsed=time.perf_counter()-start
  if elapsed>budget:break
  if not np.isfinite(vv):bad=1;break
  w,loss,val=wp,lp,vv;steps+=1;last=elapsed;cells+=int(info['used'] in ('manifold_cell','cell'));params+=int(info['used'] in ('param','manifold_cell'));fallbacks+=info['fallback'];ks.append(info['k']/n);certmax=max(certmax,info['normal_residual'])
  if hit is None and val<=P['target']:hit=elapsed
  fail=0 if accepted else fail+1
  if fail>=3:break
 wall=time.perf_counter()-start;test=float(np.mean((C.predict(xs[2],w)-ys[2])**2));return dict(seed=seed,d=d,latent=k,family=f,method=m,repeat=rep,baseline=base,hit=int(hit is not None and not bad),capped=hit if hit is not None and not bad else budget,train=loss,val=val,test=test,bad=bad,steps=steps,attempt=attempt,cell_steps=cells,param_steps=params,fallbacks=fallbacks,mean_k_ratio=float(np.mean(ks)) if ks else 1.,certmax=certmax,prep_seconds=prep[4] if prep else 0.,last_commit=last,wall=wall,overshoot=max(0,wall-budget),line_evals=ls),np.concatenate([a.ravel() for a in w])
def learning(lo,hi):
 b=json.loads((R/'baseline.json').read_text());conds=[tuple(c) for c in P['learning_conditions']]
 for seed in P['learning_seeds'][lo:hi]:
  path=R/f'learning_{seed}.csv';assert not path.exists();rows=[];weights={}
  for i,c in enumerate(conds):
   rng=C.rng_for(seed,i,21781)
   for rep in range(P['repeats']):
    for m in rng.permutation(['baseline','manifold']):
     row,w=fit(c,seed,m,rep,b[str(CONDS.index(c))]);key=f'{i}_{m}_{rep}';row.update(condition=i,weight_key=key);rows.append(row);weights[key]=w
  C.csv_write(path,rows);np.savez_compressed(R/f'learning_{seed}_weights.npz',**weights);print('learning',seed,len(rows),flush=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['dev','choose','confirm','learning']);a.add_argument('lo',type=int,nargs='?',default=0);a.add_argument('hi',type=int,nargs='?',default=1000);z=a.parse_args();env()
 if z.stage=='choose':choose()
 elif z.stage=='learning':learning(z.lo,z.hi)
 else:fixed(z.stage,z.lo,z.hi)
if __name__=='__main__':main()
