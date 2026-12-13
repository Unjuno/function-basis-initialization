from prior import *
from scipy.optimize import minimize
ARMS=['fixed','metric','cut20','penalty20','pareto5','pareto20','pareto50']
DEV=20261210701; TEST=20261210702; OPT=20261210703

def prepare():
 t=time.perf_counter();rc=[]
 for seed,d,f in specs(DEV,4):
  x,m,y=task(seed,d,f)[0][0];z,yr=residual(m,tensors(x,np.eye(10)),y);rc.extend(np.linalg.solve(z.T@z+np.eye(300)*(.005*N),z.T@yr).reshape(3,10,10))
 M=energy([S@c@S for c in rc]);A=SI@KO@SI;a,Q=eigh(A);a=np.maximum(a,0);r=4
 B={'fixed':orth(np.eye(10)[:,:4]),'metric':SI@top(M,4)}; diag={}; rng=np.random.default_rng(OPT)
 gridl=np.r_[0.,np.geomspace(1e-9,1e3,161)]; path=[(lam,top(M-lam*A,r)) for lam in gridl]
 def val(u):return float(np.trace(u.T@M@u))
 def ampl(u):return float(eigh(u.T@A@u,eigvals_only=True)[-1])
 logs=[]
 for tau in [5.,20.,50.]:
  cap=tau*(1-1e-7); low=Q[:,a<=cap];assert low.shape[1]>=r
  cut=low@top(low.T@M@low,r); feasible=[(lam,u) for lam,u in path if ampl(u)<=cap];assert feasible
  best_lam,pen=max(feasible,key=lambda p:val(p[1])); upper=min(float(eigh(M-lam*A,eigvals_only=True)[-r:].sum()+r*lam*tau) for lam in gridl)
  if tau==20:B['cut20']=SI@cut;B['penalty20']=SI@pen
  scale=np.maximum(1.,np.sqrt(a/cap));R=Q/scale; aa=a/scale**2; mm=R.T@M@R; ss=1/scale**2; i,j=np.triu_indices(r); norm=max(eigh(M,eigvals_only=True)[-1],1e-12)
  def obj(z):
   x=z.reshape(10,r);return -np.trace(x.T@mm@x)/norm
  def jac(z):return (-2*mm@z.reshape(10,r)/norm).ravel()
  def eq(z):
   x=z.reshape(10,r);return (x.T@(ss[:,None]*x)-np.eye(r))[i,j]
  def jeq(z):
   x=ss[:,None]*z.reshape(10,r);o=np.zeros((len(i),10,r))
   for k,(h,l) in enumerate(zip(i,j)):o[k,:,h]+=x[:,l];o[k,:,l]+=x[:,h]
   return o.reshape(len(i),-1)
  def ineq(z):
   x=z.reshape(10,r);return 1-eigh(x.T@(aa[:,None]*x)/cap,eigvals_only=True)
  def jineq(z):
   x=z.reshape(10,r);_,v=eigh(x.T@(aa[:,None]*x)/cap);return np.stack([(-2/cap*(aa*(x@v[:,k]))[:,None]*v[:,k]).ravel() for k in range(r)])
  starts=[cut,pen]+[low@np.linalg.qr(rng.normal(size=(low.shape[1],r)))[0] for _ in range(2)]
  cand=list(starts)
  for k,u in enumerate(starts):
   z=(scale[:,None]*(Q.T@u)).ravel();s=minimize(obj,z,jac=jac,method='SLSQP',constraints=[{'type':'eq','fun':eq,'jac':jeq},{'type':'ineq','fun':ineq,'jac':jineq}],options={'maxiter':500,'ftol':1e-10});v=np.linalg.qr(R@s.x.reshape(10,r))[0];ok=ampl(v)<=tau*(1-1e-9)
   if ok:cand.append(v)
   logs.append(dict(tau=tau,start=k,status=int(s.status),message=str(s.message),iterations=int(s.nit),objective=val(v),amp=ampl(v),accepted=bool(ok),eq_res=float(np.max(np.abs(eq(s.x))))))
  u=max(cand,key=val);B['pareto'+str(int(tau))]=SI@u
  diag[str(int(tau))]={'objective':val(u),'cut_objective':val(cut),'penalty_objective':val(pen),'penalty_lambda':float(best_lam),'upper_bound':upper,'relative_gap_bound':max(0.,(upper-val(u))/upper),'max_amp':ampl(u)}
  print(tau,diag[str(int(tau))],flush=True)
 Gi=grid(-1,1,16384);Go=np.r_[grid(-2,-1,16384),grid(1,2,16384)];zi=phi(Gi);zo=phi(Go);ki=zi.T@zi/len(zi);ko=zo.T@zo/len(zo)
 arm_diag={}
 for k,v in B.items():
  u=S@v;cs=np.array([S@c@S for c in rc]);en=np.sum(cs**2,axis=(1,2));ret=np.array([np.sum((u.T@c@u)**2) for c in cs])/np.maximum(en,1e-30)
  arm_diag[k]={'max_amp':float(eigh(v.T@KO@v,v.T@K@v,eigvals_only=True)[-1]),'dense_max_amp':float(eigh(v.T@ko@v,v.T@ki@v,eigvals_only=True)[-1]),'gram_error':float(np.max(np.abs(v.T@K@v-np.eye(r)))),'mode_energy':val(u),'mean_double_projection_retention':float(ret.mean())}
 np.savez_compressed(P/'dictionary.npz',**B,M=M,A=A,mu=MU,T=T,K=K,KO=KO,amp=a,rawcs=rc,arms=ARMS)
 (P/'dictionary.json').write_text(json.dumps({'arms':arm_diag,'optimization':diag,'optimizer_runs':logs,'unconstrained_objective':val(S@B['metric']),'seconds':time.perf_counter()-t},indent=2));print(json.dumps(arm_diag),flush=True)
if __name__=='__main__':prepare()
