from run import *
import sys
start,stop=map(int,sys.argv[1:]);D=np.load(P/'dictionary.npz');B={k:D[k] for k in ARMS};t=time.perf_counter();rows=[];full=[];compact=[];pivots=[];supports=[];seeds=[]
for seed,d,f in specs(20261210602,32)[start:stop]:
 data,supp=task(seed,d,f);supports.append(supp);seeds.append(seed)
 for name in ARMS:
  s=time.perf_counter();C,b=fit(data[0],B[name]);elapsed=time.perf_counter()-s;ch=[chart(c) for c in C];Cr=np.array([a[2] for a in ch]);packed=np.r_[b,*[a[0] for a in ch]];assert len(packed)==77;mse=[];diff=0.
  for x,m,y in data:
   z=tensors(x,B[name]);pred=m@b+z@C.ravel();pr=m@b+z@Cr.ravel();mse.append(float(np.mean((pr-y)**2)));diff=max(diff,float(np.max(abs(pr-pred))))
  rows.append(dict(seed=seed,d=d,family=f,arm=name,train=mse[0],inside=mse[1],outside=mse[2],fit_seconds=elapsed,chart_max_diff=diff));full.append(np.r_[b,C.ravel()]);compact.append(packed);pivots.append([a[1] for a in ch])
with open(P/f'shard_{start}.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
np.savez_compressed(P/f'shard_{start}.npz',full=full,compact=compact,pivot_rows=pivots,support=supports,seeds=seeds,wall_seconds=time.perf_counter()-t)
print(start,stop,'completed',len(rows),'fits',time.perf_counter()-t)
