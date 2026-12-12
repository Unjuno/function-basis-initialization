# Independent deployment reconstruction; no calls to fit/chart/tensors/main for reconstruction.
from prior import task,specs,P
from prepare import ARMS,DEV,TEST
import numpy as np,csv,json,time
from scipy.special import eval_legendre
from scipy.linalg import eigh
D=np.load(P/'dictionary.npz');F=np.load(P/'coefficients.npz');R=list(csv.DictReader(open(P/'per_task.csv')));S=json.loads((P/'summary.json').read_text())
assert len(set(F['seeds']).intersection(s[0] for s in specs(DEV,4)))==0
B=np.stack([D['T']@D[a] for a in ARMS]);bias=-np.einsum('i,aij->aj',D['mu'],B);compact=F['compact'].reshape(512,7,77);piv=F['pivot_rows'].reshape(512,7,3,2);full=F['full'].reshape(512,7,89);maxdiff=0.;maxrel=0.;maxc=0.;maxmodeldiff=0.;comparisons=0;pair_checks=0;t=time.perf_counter();maxpenpred=0.
for i,(seed,d,fam) in enumerate(specs(TEST,32)):
 data,supp=task(seed,d,fam);assert np.array_equal(F['support'][i],supp) and F['seeds'][i]==seed;p=compact[i];C=np.empty((7,3,4,4))
 for j in range(7):
  for h,ij in enumerate(piv[i,j]):
   q=p[j,41+h*12:53+h*12];rr=q[:8].reshape(2,4);C[j,h,ij]=rr;C[j,h,[k for k in range(4) if k not in ij]]=q[8:].reshape(2,2)@rr;pair_checks+=1
 maxc=max(maxc,float(np.max(abs(C-full[i,:,41:].reshape(7,3,4,4)))))
 for (x,_,y),name in zip(data,['train','inside','outside']):
  u=np.clip(x,-1,1);v=np.stack([eval_legendre(l,u)*np.sqrt(2*l+1) for l in range(1,6)],-1).reshape(len(x),40);pred=p[:,0,None]+p[:,1:41]@v.T
  raw=np.stack([np.tanh(2*(x[:,:6]-c)) for c in [-.75,-.25,.25,.75]]+[np.exp(-5*(x[:,:6]-c)**2) for c in [-1,-.6,-.2,.2,.6,1]],axis=-1)
  a=np.einsum('npi,aij->anpj',raw,B)+bias[:,None,None,:]
  for h in range(3):pred+=np.sum(np.einsum('ani,aij->anj',a[:,:,2*h],C[:,h])*a[:,:,2*h+1],axis=-1)
  mse=np.mean((pred-y)**2,axis=1);old=np.array([float(R[i*7+j][name]) for j in range(7)]);maxdiff=max(maxdiff,float(np.max(abs(mse-old))));maxrel=max(maxrel,float(np.max(abs(mse-old)/np.maximum(old,1e-30))));comparisons+=7;maxpenpred=max(maxpenpred,float(np.max(abs(pred[3]-pred[5]))))
# independent grid/coordinate calculation uses raw folded dictionary, recomputed centering from stored constants
xi=-1+(np.arange(16384)+.5)*2/16384;xo=np.r_[-2+(np.arange(16384)+.5)/16384,1+(np.arange(16384)+.5)/16384]
def raw1(x):return np.stack([np.tanh(2*(x-c)) for c in [-.75,-.25,.25,.75]]+[np.exp(-5*(x-c)**2) for c in [-1,-.6,-.2,.2,.6,1]],axis=-1)
ai=np.einsum('ni,aij->anj',raw1(xi),B)+bias[:,None,:];ao=np.einsum('ni,aij->anj',raw1(xo),B)+bias[:,None,:];amps={a:float(eigh(ao[j].T@ao[j]/len(xo),ai[j].T@ai[j]/len(xi),eigvals_only=True)[-1]) for j,a in enumerate(ARMS)}
assert maxrel<1e-8 and maxc<1e-8 and all(amps['pareto'+str(tau)]<=tau for tau in [5,20,50]);assert comparisons==10752 and pair_checks==10752
result={'mse_checks':comparisons,'rank_chart_checks':pair_checks,'max_mse_abs_diff':maxdiff,'max_mse_rel_diff':maxrel,'max_compact_matrix_abs_diff':maxc,'max_penalty20_pareto20_prediction_diff':maxpenpred,'dense_amplification_independent':amps,'pass':True,'seconds':time.perf_counter()-t};(P/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
