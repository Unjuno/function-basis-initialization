from prior import *
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
NAMES=['fixed','metric','pareto5','cut20'];COMB=np.array(list(product(range(4),repeat=3)));HOM=np.flatnonzero(np.all(COMB==COMB[:,:1],axis=1));SEED=202612110901;AUDIT=202612110902
D=np.load(P/'dictionary.npz');B=np.array([D[k] for k in NAMES]);assert np.allclose(D['mu'],MU) and np.allclose(D['T'],T)
IX=(np.arange(3)[None,:,None]*64+COMB[:,:,None]*16+np.arange(16)[None,None,:]).reshape(64,48)
def designs(x):
 f=np.einsum('npi,aij->npaj',phi(x[:,:6]),B,optimize=True);return np.einsum('npai,npaj->npaij',f[:,::2],f[:,1::2]).reshape(len(x),192)
def one_design(x,comb):
 f=phi(x[:,:6]);l=np.einsum('npi,pij->npj',f[:,::2],B[comb]);r=np.einsum('npi,pij->npj',f[:,1::2],B[comb]);return np.einsum('npi,npj->npij',l,r).reshape(len(x),48)
def bat_solve(h,g):
 l,v=np.linalg.eigh((h+np.swapaxes(h,-1,-2))*.5);k=l>np.maximum(l[:,-1:]*1e-12,1e-14);inv=np.divide(1.,l,out=np.zeros_like(l),where=k);return (v@((np.swapaxes(v,-1,-2)@g[...,None])*inv[...,None]))[...,0]
def scatter(C,ix):
 w=np.zeros((len(ix),192));w[np.arange(len(ix))[:,None],ix]=C.reshape(len(ix),48);return w

def fit_all(train,ix=IX):
 x,m,y=train;z=designs(x);q,_=np.linalg.qr(m,mode='reduced');zr=z-q@(q.T@z);yr=y-q@(q.T@y);h0=zr.T@zr;g0=zr.T@yr;h=h0[ix[:,:,None],ix[:,None,:]];g=g0[ix];n=len(ix)
 C=bat_solve(h,g).reshape(n,3,4,4);u,s,vh=np.linalg.svd(C,full_matrices=False);U=u[:,:,:,:2]*np.sqrt(s[:,:,:2])[:,:,None,:];V=vh[:,:,:2,:].swapaxes(-1,-2)*np.sqrt(s[:,:,:2])[:,:,None,:];eye=np.eye(4)
 for _ in range(12):
  V=np.linalg.qr(V)[0];J=np.zeros((n,48,24))
  for p in range(3):J[:,p*16:(p+1)*16,p*8:(p+1)*8]=np.einsum('ij,nkl->nikjl',eye,V[:,p]).reshape(n,16,8)
  jt=J.swapaxes(-1,-2);U=bat_solve(jt@h@J,(jt@g[...,None])[...,0]).reshape(n,3,4,2);U=np.linalg.qr(U)[0];J=np.zeros((n,48,24))
  for p in range(3):J[:,p*16:(p+1)*16,p*8:(p+1)*8]=np.einsum('nij,kl->nikjl',U[:,p],eye).reshape(n,16,8)
  jt=J.swapaxes(-1,-2);V=bat_solve(jt@h@J,(jt@g[...,None])[...,0]).reshape(n,3,2,4).swapaxes(-1,-2)
 C=U@V.swapaxes(-1,-2);res=y[:,None]-z@scatter(C,ix).T;b=np.linalg.lstsq(m,res,rcond=1e-10)[0].T;return C,b
PAIR=np.array(list(itertools.combinations(range(4),2)));OTHER=np.array([[i for i in range(4) if i not in p] for p in PAIR]);
def pack(C,b):
 v=C.reshape(-1,4,4);rs=v[:,PAIR,:];s=np.linalg.svd(rs,compute_uv=False);p=np.argmax(s.prod(axis=-1),axis=-1);ids=np.arange(len(v));r=rs[ids,p];w=v[ids[:,None],OTHER[p]]@np.linalg.pinv(r,rcond=1e-12);rec=np.empty_like(v);rec[ids[:,None],PAIR[p]]=r;rec[ids[:,None],OTHER[p]]=w@r;packed=np.concatenate([b,np.concatenate([r.reshape(-1,8),w.reshape(-1,4)],axis=1).reshape(len(b),36)],axis=1);return packed,PAIR[p].reshape(-1,3,2),rec.reshape(C.shape)
def errors(data,C,b,ix=IX):
 out=[];w=scatter(C,ix)
 for x,m,y in data:
  pred=m@b.T+designs(x)@w.T;out.append(np.mean((pred-y[:,None])**2,axis=0))
 return np.array(out).T
def audit():
 inds=np.unique(np.r_[HOM,[6,27,42,57]]);mse_abs=0.;pred_abs=0.;t=time.perf_counter()
 import prior
 orig=prior.tensors
 for seed,d,f in specs(AUDIT,1):
  data,_=task(seed,d,f);C,b=fit_all(data[0],IX[inds]);E=errors(data,C,b,IX[inds]);piv=pack(C,b)
  for j,idx in enumerate(inds):
   co=COMB[idx];prior.tensors=lambda x,_:one_design(x,co);c,h=prior.fit(data[0],None);prior.tensors=orig
   for k,(x,m,y) in enumerate(data):
    z=one_design(x,co);pr=m@h+z@c.ravel();pp=m@b[j]+z@C[j].ravel();mse_abs=max(mse_abs,abs(np.mean((pr-y)**2)-E[j,k]));pred_abs=max(pred_abs,np.max(abs(pr-pp)))
 print('audit',mse_abs,pred_abs,'sec',time.perf_counter()-t,flush=True)
 (P/'reference_audit.json').write_text(json.dumps({'tasks':16,'candidate_comparisons':16*len(inds),'mse_max_abs':float(mse_abs),'prediction_max_abs':float(pred_abs)},indent=2))
def shard(lohi):
 lo,hi=lohi;t=time.perf_counter();rows=[];coeff=[];pivs=[];supports=[];seeds=[];maxrec=0.
 for seed,d,f in specs(SEED,32)[lo:hi]:
  data,supp=task(seed,d,f);C,b=fit_all(data[0]);packed,piv,rec=pack(C,b);maxrec=max(maxrec,float(np.max(abs(C-rec))));E=errors(data,rec,b);assert np.all(np.isfinite(E));rows.append(E);coeff.append(packed);pivs.append(piv);supports.append(supp);seeds.append(seed)
 np.savez_compressed(P/f'shard_{lo:03}.npz',errors=rows,compact=coeff,pivots=pivs,support=supports,seeds=seeds,max_chart_diff=maxrec);print('shard',lo,hi,'sec',round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='audit':audit()
 else:
  ss=specs(SEED,32);old=sum([specs(s,n) for s,n in [(20261210601,4),(20261210602,32),(20261210701,4),(20261210702,32),(20261210801,16),(AUDIT,1)]],[]);assert len(set(s[0] for s in ss))==512 and not set(s[0] for s in ss)&set(s[0] for s in old);lo,hi=map(int,sys.argv[1:]);t=time.perf_counter()
  with ProcessPoolExecutor(max_workers=4) as p:list(p.map(shard,[(a,min(a+16,hi)) for a in range(lo,hi,16)]))
  print('elapsed',time.perf_counter()-t,flush=True)
