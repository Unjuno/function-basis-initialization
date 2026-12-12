# Deployment audit: direct raw feature contractions, independent of fit/design/pack implementation.
from prior import *
from itertools import product
import sys
names=['fixed','metric','pareto5','cut20'];combs=np.array(list(product(range(4),repeat=3)));D=np.load(P/'dictionary.npz');bases=np.stack([D['T']@D[a] for a in names]);offsets=-D['mu']@bases;ss=specs(202612110901,32)
lo,hi=map(int,sys.argv[1:]);assert lo%16==0 and hi%16==0;ma=0.;mr=0.;rank_bad=0;n=0;t=time.perf_counter()
for a in range(lo,hi,16):
 z=np.load(P/f'shard_{a:03}.npz');assert z['compact'].shape==(16,64,77) and z['pivots'].shape==(16,64,3,2);assert np.array_equal(z['seeds'],[r[0] for r in ss[a:a+16]])
 for i,(seed,d,f) in enumerate(ss[a:a+16]):
  data,supp=task(seed,d,f);assert np.array_equal(supp,z['support'][i]);packed=z['compact'][i];piv=z['pivots'][i];coeff=packed[:,41:].reshape(64,3,12);R=coeff[:,:,:8].reshape(64,3,2,4);W=coeff[:,:,8:].reshape(64,3,2,2);L=np.zeros((64,3,4,2));idx=np.arange(64)[:,None,None];p=np.arange(3)[None,:,None];L[idx,p,piv]=np.eye(2)[None,None,:,:];other=np.argsort(np.isin(np.arange(4),[]))[None,None,:] # construct complements below independently
  rem=np.argsort(np.any(np.arange(4)[None,None,:,None]==piv[:,:,None,:],axis=-1),axis=-1)[:,:,:2];L[idx,p,rem]=W
  C=L@R;sv=np.linalg.svd(C,compute_uv=False);rank_bad+=int(np.sum(sv[...,2]>1e-10*np.maximum(1,sv[...,0])))
  for k,(x,m,y) in enumerate(data):
   ff=raw(x[:,:6]);pred=m@packed[:,:41].T
   for pair in range(3):
    for arm in range(4):
     ids=np.flatnonzero(combs[:,pair]==arm);u=ff[:,2*pair]@bases[arm]+offsets[arm];v=ff[:,2*pair+1]@bases[arm]+offsets[arm];left=np.einsum('ni,cir->ncr',u,L[ids,pair]);right=np.einsum('nj,crj->ncr',v,R[ids,pair]);pred[:,ids]+=np.sum(left*right,axis=-1)
   e=np.mean((pred-y[:,None])**2,axis=0);diff=abs(e-z['errors'][i,:,k]);ma=max(ma,float(diff.max()));mr=max(mr,float((diff/np.maximum(abs(z['errors'][i,:,k]),1e-30)).max()));assert np.all(diff<=1e-8*np.maximum(1,abs(z['errors'][i,:,k])));n+=64
out={'lo':lo,'hi':hi,'mse_checks':n,'rank_checks':(hi-lo)*64*3,'rank_fail':rank_bad,'max_abs_mse_diff':ma,'max_rel_mse_diff':mr,'wall_seconds':time.perf_counter()-t};(P/f'verify_{lo:03}.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
