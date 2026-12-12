# Independent deployment reconstruction from compact coefficients (shares only generator and stored constants).
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prior import task,specs,P
import numpy as np,csv,json,time
from scipy.special import eval_legendre
Q=Path(__file__).resolve().parent; ARMS=['fixed','metric','pareto5','cut20'];SEED=20261210801
D=np.load(P/'dictionary.npz');F=np.load(Q/'coefficients.npz');R=list(csv.DictReader(open(Q/'per_task.csv')));B=np.stack([D['T']@D[a] for a in ARMS]);bias=-np.einsum('i,aij->aj',D['mu'],B);compact=F['compact'].reshape(256,4,77);piv=F['pivots'].reshape(256,4,3,2);full=F['full'].reshape(256,4,89)
maxrel=maxc=0.;checks=pairchecks=choicechecks=0;t=time.perf_counter()
for i,(seed,d,fam) in enumerate(specs(SEED,16)):
 r=R[i];data,supp=task(seed,d,fam);assert np.array_equal(F['support'][i],supp) and F['seeds'][i]==seed and (int(r['seed']),int(r['d']),r['family'])==(seed,d,fam);p=compact[i];C=np.empty((4,3,4,4))
 for j in range(4):
  for h,ij in enumerate(piv[i,j]):
   q=p[j,41+h*12:53+h*12];rr=q[:8].reshape(2,4);C[j,h,ij]=rr;C[j,h,[k for k in range(4) if k not in ij]]=q[8:].reshape(2,2)@rr;pairchecks+=1
 maxc=max(maxc,float(np.max(abs(C-full[i,:,41:].reshape(4,3,4,4)))))
 errors=[]
 for (x,_,y),name in zip(data,['train','inside','outside']):
  u=np.clip(x,-1,1);v=np.stack([eval_legendre(l,u)*np.sqrt(2*l+1) for l in range(1,6)],-1).reshape(len(x),40);pred=p[:,0,None]+p[:,1:41]@v.T
  raw=np.stack([np.tanh(2*(x[:,:6]-c)) for c in [-.75,-.25,.25,.75]]+[np.exp(-5*(x[:,:6]-c)**2) for c in [-1,-.6,-.2,.2,.6,1]],axis=-1);a=np.einsum('npi,aij->anpj',raw,B)+bias[:,None,None,:]
  for h in range(3):pred+=np.sum(np.einsum('ani,aij->anj',a[:,:,2*h],C[:,h])*a[:,:,2*h+1],axis=-1)
  mse=np.mean((pred-y)**2,axis=1);old=np.array([float(r[k+'_'+name]) for k in ARMS]);maxrel=max(maxrel,float(np.max(abs(mse-old)/np.maximum(old,1e-30))));checks+=4;errors.append(old)
 for k in ['boundary','random']:
  assert r[k+'_choice']==min(ARMS,key=lambda a:float(r[a+'_'+k+'_val']));choicechecks+=1
 ok=errors[1]<=1.05*errors[1][0];assert r['oracle_choice']==ARMS[int(np.argmin(np.where(ok,errors[2],np.inf)))];choicechecks+=1
assert checks==pairchecks==3072 and choicechecks==768 and maxrel<1e-8 and maxc<1e-8
v=dict(mse_checks=checks,rank_chart_checks=pairchecks,stored_choice_consistency_checks=choicechecks,max_mse_relative_error=maxrel,max_compact_matrix_absolute_error=maxc,pass_=True,seconds=time.perf_counter()-t);(Q/'verification.json').write_text(json.dumps(v,indent=2));print(v)
