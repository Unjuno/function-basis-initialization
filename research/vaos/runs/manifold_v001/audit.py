from pathlib import Path
import json, hashlib, subprocess
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
import run as M
R=Path(__file__).resolve().parent;P=M.P
M.env()
# Replay the original full parameter vectors using a separate forward implementation.
def prediction(x,v,d):
 dims=[d,P['width'],P['width'],1];off=0;h=x.copy()
 for i,(a,b) in enumerate(zip(dims,dims[1:])):
  W=v[off:off+(a+1)*b].reshape(a+1,b);off+=(a+1)*b
  h=h@W[:-1]+W[-1]
  if i<len(dims)-2:h=np.maximum(h,0)
 assert off==len(v)
 return h[:,0]
loss_err=[]
for seed in P['learning_seeds']:
 rows=pd.read_csv(R/f'learning_{seed}.csv')
 with np.load(R/f'learning_{seed}_weights.npz',allow_pickle=False) as ws:
  assert set(rows.weight_key)==set(ws.files)
  for _,row in rows.iterrows():
   c=(int(row.d),int(row.latent),row.family);xs,ys=M.data(c,seed);v=ws[row.weight_key]
   for label,x,y in zip(('train','val','test'),xs,ys):loss_err.append(abs(np.mean((prediction(x,v,c[0])-y)**2)-row[label]))
assert max(loss_err)<1e-12
# Construct explicit Jacobian from outer products; solve the original full dual system,
# independently verify normal equation and two-sided isometry on fresh audit states.
errs=[];certs=[];gram_errs=[];g_errs=[];rank_cases=[]
for seed in (9311,9312,9313):
 for c in M.CONDS:
  d,lk,f=c;xs,ys=M.data(c,seed);x=xs[0];y=ys[0];w=M.C.init(M.shape(d),seed+31);pred,A,mask=M.C.forward(x,w);B=M.C.signals(w,mask,len(x));r=pred-y
  J=np.concatenate([np.einsum('ni,nj->nij',a,b).reshape(len(x),-1) for a,b in zip(A,B)],axis=1);p=J.shape[1];mu=.1*np.sum(J*J)/p+1e-8
  G=J@J.T;G.flat[::len(G)+1]+=mu;ref=-J.T@cho_solve(cho_factor(G,lower=True,check_finite=False),r,check_finite=False)
  prep=M.prepare(x);v,z,q,tail,_=prep;est,info=M.direction(x,w,y,'manifold','kernel',prep);err=float(np.linalg.norm(est-ref)/np.linalg.norm(ref));cert=float(np.linalg.norm(J.T@(r+J@est)+mu*est)/np.linalg.norm(J.T@r));errs.append(err);certs.append(cert);rank_cases.append(dict(seed=seed,d=d,latent=lk,family=f,rank=q,tail=tail,relative_direction_error=err,relative_normal_residual=cert))
  if f=='affine':
   assert q==lk+1;Jr=np.concatenate([np.einsum('ni,nj->nij',a,b).reshape(len(x),-1) for a,b in zip([z]+A[1:],B)],axis=1);info2=M.C.groups(mask,q);aa,bb,rr=M.C.project([z]+A[1:],B,r,info2);Jp=np.concatenate([np.einsum('ni,nj->nij',a,b).reshape(len(rr),-1) for a,b in zip(aa,bb)],axis=1)
   # In parameter-reduced coordinates, row compression preserves Gram and gradient.
   G0=Jr.T@Jr;g0=Jr.T@r;gram_errs.append(float(np.linalg.norm(Jp.T@Jp-G0)/np.linalg.norm(G0)));g_errs.append(float(np.linalg.norm(Jp.T@rr-g0)/np.linalg.norm(g0)))
  else:assert q==d+1
assert max(errs)<1e-7 and max(certs)<1e-7 and max(gram_errs)<1e-10 and max(g_errs)<1e-10
pd.DataFrame(rank_cases).to_csv(R/'audit_states.csv',index=False)
for file in ('frozen.sha256','baseline.sha256'):subprocess.run(['sha256sum','-c',file],cwd=R,check=True)
out=dict(replayed_models=len(loss_err)//3,replayed_mse=len(loss_err),max_mse_abs_error=float(max(loss_err)),fresh_explicit_states=len(errs),max_explicit_direction_relative_error=max(errs),max_explicit_normal_residual=max(certs),two_sided_affine_states=len(gram_errs),max_reduced_gram_relative_error=max(gram_errs),max_reduced_gradient_relative_error=max(g_errs),frozen_hashes='PASS',external_reproduction=False)
(R/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
