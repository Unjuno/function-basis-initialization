import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prior import *
Q=Path(__file__).resolve().parent;D=np.load(P/'dictionary.npz');old=['fixed','metric','pareto5','cut20'];names=old+['fourier','saturation','gaussian'];r=np.random.default_rng(202612110903)
def extra(x):
 return [np.column_stack([np.sin(1.5*x),np.cos(1.5*x),np.sin(3.5*x),np.cos(3.5*x)]),np.tanh((x[:,None]-np.array([-.55,.55,-.55,.55]))*np.array([1.2,1.2,3.5,3.5])),np.exp(-6*(x[:,None]-np.array([-.9,-.3,.3,.9]))**2)]
tr=grid(-1,1,2048);o=np.r_[grid(-2,-1,2048),grid(1,2,2048)];te=grid(-1,1,4096);oe=np.r_[grid(-2,-1,4096),grid(1,2,4096)];means=[a.mean(0) for a in extra(tr)]
def features(x):return [phi(x)@D[a] for a in old]+[a-b for a,b in zip(extra(x),means)]
F=[features(x) for x in [tr,o,te,oe]];A=[];B=[]
for j in range(7):
 a,b=F[0][j],F[1][j];A.append(np.linalg.pinv(a,rcond=1e-12));B.append(np.linalg.pinv(np.vstack([a/np.sqrt(len(a)),b/np.sqrt(len(b))]),rcond=1e-12))
rows=[];errs=[]
for fam in FAMS:
 for i in range(128):
  seed=int(r.integers(0,2**63));f=factor(np.random.default_rng(seed),fam);y=[f(x) for x in [tr,o,te,oe]];es=[]
  for j,name in enumerate(names):
   c=A[j]@y[0];h=B[j]@np.r_[y[0]/np.sqrt(len(tr)),y[1]/np.sqrt(len(o))];v=[np.mean((F[k][j]@p-y[k])**2) for p in [c,h] for k in [2,3]];es.append(v);rows.append([fam,i,seed,name,*v]);
  errs.append(es)
E=np.array(errs).reshape(4,128,7,4);summary={}
for i,f in enumerate(FAMS):
 e=E[i];q=e[:,:,2:].mean(-1);base=q[:,:4].min(1);best=q.min(1);summary[f]={'median_old_best_balanced_projection_mse':float(np.median(base)),'median_expanded_best_balanced_projection_mse':float(np.median(best)),'median_paired_reduction':float(np.median(1-best/base)),'new_basis_best_count':int((q.argmin(1)>=4).sum()),'median_inside_only_exterior_mse':dict(zip(names,np.median(e[:,:,1],0).tolist())),'median_balanced_fit_mse':dict(zip(names,np.median(q,0).tolist()))}
with open(Q/'per_factor.csv','w') as f:w=csv.writer(f);w.writerow(['family','factor_id','seed','basis','inside_fit_inside','inside_fit_exterior','balanced_fit_inside','balanced_fit_exterior']);w.writerows(rows)
(Q/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
