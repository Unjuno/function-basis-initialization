# Independent deployment evaluator: uses same target generator, not fit, chart, tensors or main.
from run import task, specs, P, ARMS, FAMS
import numpy as np, csv, json, time
from scipy.special import eval_legendre
D=np.load(P/'dictionary.npz'); F=np.load(P/'coefficients.npz'); S=json.loads((P/'summary.json').read_text()); R=list(csv.DictReader(open(P/'per_task.csv')))
assert len(set(F['seeds']).intersection(s[0] for s in specs(20261210601,4)))==0
B=np.stack([D['T']@D[a] for a in ARMS]); bias=-np.einsum('i,aij->aj',D['mu'],B);compact=F['compact'].reshape(512,7,77);piv=F['pivot_rows'].reshape(512,7,3,2);maxdiff=0.;maxrel=0.;comparisons=0;targetenergy=[];modelenergy=[];t=time.perf_counter()
for i,(seed,d,fam) in enumerate(specs(20261210602,32)):
 data,supp=task(seed,d,fam);assert np.array_equal(F['support'][i],supp) and F['seeds'][i]==seed; p=compact[i];C=np.empty((7,3,4,4))
 for j in range(7):
  for h,ij in enumerate(piv[i,j]):
   q=p[j,41+h*12:53+h*12];rr=q[:8].reshape(2,4);C[j,h,ij]=rr;C[j,h,[h for h in range(4) if h not in ij]]=q[8:].reshape(2,2)@rr
 targetenergy.append([np.mean(y*y) for x,m,y in data]);me=[]
 for (x,_,y),name in zip(data,['train','inside','outside']):
  u=np.clip(x,-1,1);v=np.stack([eval_legendre(l,u)*np.sqrt(2*l+1) for l in range(1,6)],-1).reshape(len(x),40);pred=p[:,0,None]+p[:,1:41]@v.T
  raw=np.stack([np.tanh(2*(x[:,:6]-c)) for c in [-.75,-.25,.25,.75]]+[np.exp(-5*(x[:,:6]-c)**2) for c in [-1,-.6,-.2,.2,.6,1]],axis=-1)
  a=np.einsum('npi,aij->anpj',raw,B)+bias[:,None,None,:]
  for h in range(3):pred+=np.sum(np.einsum('ani,aij->anj',a[:,:,2*h],C[:,h])*a[:,:,2*h+1],axis=-1)
  mse=np.mean((pred-y)**2,axis=1);old=np.array([float(R[i*7+j][name]) for j in range(7)]);maxdiff=max(maxdiff,float(np.max(abs(mse-old))));maxrel=max(maxrel,float(np.max(abs(mse-old)/np.maximum(old,1e-30))));comparisons+=7;me.append(np.mean(pred*pred,axis=1))
 modelenergy.append(np.array(me).T)
E=np.array([[float(r['inside']),float(r['outside'])] for r in R]).reshape(512,7,2);te=np.array(targetenergy);me=np.array(modelenergy);fam_summary={};fs=np.array([s[2] for s in specs(20261210602,32)])
for fam in FAMS:
 idx=fs==fam;fam_summary[fam]={'n':int(idx.sum()),'median_target_energy':np.median(te[idx],axis=0).tolist(),'median_mse':dict(zip(ARMS,np.median(E[idx],axis=0).tolist())),'median_reduction_metric_vs_coeff':np.median(1-E[idx,2]/E[idx,1],axis=0).tolist(),'median_reduction_stable_vs_metric':np.median(1-E[idx,3]/E[idx,2],axis=0).tolist()}
result={'mse_checks':comparisons,'max_mse_abs_diff':maxdiff,'max_mse_rel_diff':maxrel,'pass':bool(maxrel<1e-8),'target_energy_median':np.median(te,axis=0).tolist(),'median_model_energy':dict(zip(ARMS,np.median(me,axis=0).tolist())),'family_summary':fam_summary,'seconds':time.perf_counter()-t};(P/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ['mse_checks','max_mse_abs_diff','max_mse_rel_diff','pass','target_energy_median','seconds']},indent=2));print('family diagnostic',[(k,v['median_reduction_metric_vs_coeff'],v['median_reduction_stable_vs_metric']) for k,v in fam_summary.items()])
