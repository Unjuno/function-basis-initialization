import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prior import *
from prepare import DEV,TEST
from concurrent.futures import ProcessPoolExecutor
Q=Path(__file__).resolve().parent;SEED=20261210801;ARMS=['fixed','metric','pareto5','cut20']

def run_range(bounds):
 lo,hi=bounds;D=np.load(P/'dictionary.npz');B={a:D[a] for a in ARMS};rows=[];compact=[];piv=[];support=[];seeds=[];full=[];t=time.perf_counter()
 for seed,d,fam in specs(SEED,16)[lo:hi]:
  data,supp=task(seed,d,fam);x,m,y=data[0];split=[np.argsort(np.max(abs(x[:,:6]),axis=1),kind='stable'),np.random.default_rng(seed^20261210802).permutation(768)];vals=np.empty((2,4));err=np.empty((4,3))
  for j,a in enumerate(ARMS):
   b=B[a]
   for k,s in enumerate(split):
    p,v=s[:384],s[384:];c,h=fit((x[p],m[p],y[p]),b);vals[k,j]=np.mean((m[v]@h+tensors(x[v],b)@c.ravel()-y[v])**2)
   c,h=fit(data[0],b);ch=[chart(z) for z in c];cr=np.array([v[2] for v in ch]);compact.append(np.r_[h,*[v[0] for v in ch]]);piv.append([v[1] for v in ch]);full.append(np.r_[h,c.ravel()]);err[j]=[np.mean((mm@h+tensors(xx,b)@cr.ravel()-yy)**2) for xx,mm,yy in data]
  winner=np.argmin(vals,axis=1);ok=err[:,1]<=1.05*err[0,1];oracle=int(np.argmin(np.where(ok,err[:,2],np.inf)));assert ok[0]
  row={'seed':seed,'d':d,'family':fam,'boundary_choice':ARMS[winner[0]],'random_choice':ARMS[winner[1]],'oracle_choice':ARMS[oracle]}
  for j,a in enumerate(ARMS):
   row.update({f'{a}_{k}':float(err[j,i]) for i,k in enumerate(['train','inside','outside'])});row[f'{a}_boundary_val']=float(vals[0,j]);row[f'{a}_random_val']=float(vals[1,j])
  for k,j in zip(['boundary','random','oracle'],[*winner,oracle]):row.update({f'{k}_{m}':float(err[j,i]) for i,m in enumerate(['train','inside','outside'])})
  rows.append(row);support.append(supp);seeds.append(seed)
 with open(Q/f'shard_{lo}.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 np.savez_compressed(Q/f'shard_{lo}.npz',compact=compact,full=full,pivots=piv,support=support,seeds=seeds);print(lo,hi,hi-lo,'tasks',time.perf_counter()-t,flush=True)
if __name__=='__main__':
 ss=specs(SEED,16);assert len(set(s[0] for s in ss))==256 and not set(s[0] for s in ss)&set(s[0] for s in specs(DEV,4)+specs(TEST,32));lo,hi=map(int,sys.argv[1:]) if len(sys.argv)>1 else (0,256)
 with ProcessPoolExecutor(max_workers=4) as p:list(p.map(run_range,[(a,min(a+16,hi)) for a in range(lo,hi,16)]))
