from prior import *
import sys
from itertools import product
from concurrent.futures import ProcessPoolExecutor
SEED=202612121001; AUDIT=202612121002
D=np.load(P/'dictionary.npz');OLD=['fixed','metric','pareto5','cut20'];B=np.array([D[k] for k in OLD]);assert np.allclose(D['mu'],MU) and np.allclose(D['T'],T)
NAMES=OLD+['fourier','saturation','gaussian']
def extra(x):
 return np.stack([np.stack([np.sin(1.5*x),np.cos(1.5*x),np.sin(3.5*x),np.cos(3.5*x)],-1),np.tanh((x[...,None]-np.array([-.55,.55,-.55,.55]))*np.array([1.2,1.2,3.5,3.5])),np.exp(-6*(x[...,None]-np.array([-.9,-.3,.3,.9]))**2)],-2)
F=extra(G);MEAN=F.mean(0);F=F-MEAN;L,Q=np.linalg.eigh(np.einsum('nai,naj->aij',F,F)/len(G));W=(Q/np.sqrt(L)[:,None,:])@Q.swapaxes(-1,-2)
def features(x):
 old=np.einsum('...i,aij->...aj',phi(x),B,optimize=True);new=np.einsum('...ai,aij->...aj',extra(x)-MEAN,W,optimize=True);return np.concatenate([old,new],axis=-2)
# 10 distinct templates, shared baseline; each group has 64.
TEMPL=np.array([(0,0),(1,1),(2,2),(3,3),(4,4),(5,5),(6,6),(4,6),(6,5),(5,4)]);GROUPS=np.array([[0,1,2,3],[0,4,5,6],[0,7,8,9]])
comb=[];groups=[]
for g in GROUPS:
 a=[]
 for c in product(g,repeat=3):
  if c not in comb:comb.append(c)
  a.append(comb.index(c))
 groups.append(a)
COMB=np.array(comb);GROUPIDX=np.array(groups);NC=len(COMB);assert NC==190
IX=(np.arange(3)[None,:,None]*160+COMB[:,:,None]*16+np.arange(16)[None,None,:]).reshape(NC,48)
def designs(x):
 f=features(x[:,:6]);l=f[:,::2];r=f[:,1::2];i=TEMPL[:,0];j=TEMPL[:,1];li=np.broadcast_to(i,(3,len(i))).copy();ri=np.broadcast_to(j,(3,len(j))).copy();li[1]=j;ri[1]=i
 p=np.arange(3)[:,None];return np.einsum('npai,npaj->npaij',l[:,p,li],r[:,p,ri]).reshape(len(x),480)
def one_design(x,co):
 f=features(x[:,:6]);pair=TEMPL[co].copy();pair[1]=pair[1,::-1];p=np.arange(3);l=f[:,2*p,pair[:,0]];r=f[:,2*p+1,pair[:,1]];return np.einsum('npi,npj->npij',l,r).reshape(len(x),48)
def bat_solve(h,g):
 l,v=np.linalg.eigh((h+np.swapaxes(h,-1,-2))*.5);k=l>np.maximum(l[:,-1:]*1e-12,1e-14);inv=np.divide(1.,l,out=np.zeros_like(l),where=k);return (v@((np.swapaxes(v,-1,-2)@g[...,None])*inv[...,None]))[...,0]
def scatter(C,ix):
 w=np.zeros((len(ix),480));w[np.arange(len(ix))[:,None],ix]=C.reshape(len(ix),48);return w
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
 import prior
 inds=np.array([0,6,21,63,70,105,135,189]);maxabs=0.;maxrel=0.;t=time.perf_counter();orig=prior.tensors
 for seed,d,f in specs(AUDIT,1):
  data,_=task(seed,d,f);C,b=fit_all(data[0],IX[inds]);
  for j,idx in enumerate(inds):
   co=COMB[idx];prior.tensors=lambda x,_:one_design(x,co);c,h=prior.fit(data[0],None);prior.tensors=orig
   for x,m,y in data:
    z=one_design(x,co);p=m@h+z@c.ravel();q=m@b[j]+z@C[j].ravel();maxabs=max(maxabs,float(np.max(abs(p-q))));maxrel=max(maxrel,float(np.max(abs(p-q)/np.maximum(1.,abs(p)))))
 assert maxrel<=1e-7
 np.savez(P/'family_dictionary.npz',old=B,new_mean=MEAN,new_whitening=W,templates=TEMPL,combinations=COMB,group_indices=GROUPIDX)
 a={'tasks':16,'comparisons':128,'max_abs_prediction_diff':maxabs,'max_scaled_prediction_diff':maxrel,'elapsed':time.perf_counter()-t,'new_gram_eigenvalues':L.tolist()};(P/'audit.json').write_text(json.dumps(a,indent=2));print(a,flush=True)
def shard(lohi):
 lo,hi=lohi;t=time.perf_counter();rows=[];coeff=[];pivs=[];supports=[];seeds=[];maxrec=0.
 for seed,d,f in specs(SEED,32)[lo:hi]:
  data,supp=task(seed,d,f);C,b=fit_all(data[0]);packed,piv,rec=pack(C,b);maxrec=max(maxrec,float(np.max(abs(C-rec))));E=errors(data,rec,b);assert np.all(np.isfinite(E));rows.append(E);coeff.append(packed);pivs.append(piv);supports.append(supp);seeds.append(seed)
 np.savez_compressed(P/f'shard_{lo:03}.npz',errors=rows,compact=coeff,pivots=pivs,support=supports,seeds=seeds,max_chart_diff=maxrec);print('shard',lo,hi,'sec',round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='audit':audit()
 else:
  ss=specs(SEED,32);old=sum([specs(s,n) for s,n in [(20261210601,4),(20261210602,32),(20261210701,4),(20261210702,32),(20261210801,16),(202612110901,32),(202612110902,1),(AUDIT,1)]],[]);assert len(set(s[0] for s in ss))==512 and not set(s[0] for s in ss)&set(s[0] for s in old);lo,hi=map(int,sys.argv[1:3]);jobs=[(a,min(a+8,hi)) for a in range(lo,hi,8)];t=time.perf_counter()
  workers=int(sys.argv[3]) if len(sys.argv)>3 else 4
  if workers==1:
   for job in jobs:shard(job)
  else:
   with ProcessPoolExecutor(max_workers=workers) as p:list(p.map(shard,jobs))
  print('elapsed',time.perf_counter()-t,flush=True)
