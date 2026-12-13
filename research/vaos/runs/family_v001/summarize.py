from run import *
import csv
s=sorted(P.glob('shard_*.npz'));assert len(s)==64
E=np.concatenate([np.load(p)['errors'] for p in s]);seeds=np.concatenate([np.load(p)['seeds'] for p in s]);spec=specs(SEED,32);assert E.shape==(512,190,3) and np.array_equal(seeds,[x[0] for x in spec]);assert len(set(seeds))==512
names=['old','new','cross','union'];gs=list(GROUPIDX)+[np.arange(NC)];n=len(E);base=E[:,0];a=np.arange(n);good=(E[:,:,1]<=1.05*base[:,None,1])&(E[:,:,2]<=.8*base[:,None,2]);delta=np.sqrt(np.log(20)/(2*n));out={};sels={};metrics={}
for name,ix in zip(names,gs):
 g=good[:,ix].any(1);q=np.where(E[:,ix,1]<=1.05*base[:,None,1],E[:,ix,2],np.inf);sel=ix[q.argmin(1)];tr=ix[E[:,ix,0].argmin(1)];assert np.all(g==good[a,sel]);sels[name]=(sel,tr);metrics[name]=g
 k=int(g.sum());out[name]={'candidate_count':len(ix),'success':k,'rate':k/n,'lower':max(0,k/n-delta),'upper':min(1,k/n+delta),'decision':'PASS' if k/n-delta>.5 else ('FAIL' if k/n+delta<.5 else 'UNCERTAIN'),'train_success':int(good[a,tr].sum()),'oracle_median_mse':np.median(E[a,sel],0).tolist(),'train_median_mse':np.median(E[a,tr],0).tolist(),'oracle_paired_reduction_median':np.median(1-E[a,sel]/base,0).tolist(),'train_paired_reduction_median':np.median(1-E[a,tr]/base,0).tolist(),'family':{f:{'success':int(g[np.array([s[2]==f for s in spec])].sum()),'train_success':int(good[a,tr][np.array([s[2]==f for s in spec])].sum())} for f in FAMS}}
pairs={}
for u,v in [('new','old'),('cross','new'),('cross','old'),('union','old'),('union','new')]:
 z=metrics[u].astype(int)-metrics[v];w=2*delta if u!='union' else delta;pairs[f'{u}_vs_{v}']={'gain':int((z==1).sum()),'loss':int((z==-1).sum()),'delta':float(z.mean()),'lower':max(-1,float(z.mean()-w)),'upper':min(1,float(z.mean()+w))}
# distinguish teacher energy/fit issues; count selections by template
with open(P/'per_candidate.csv','w') as f:
 w=csv.writer(f);w.writerow(['task','seed','d','family','candidate','t0','t1','t2','train','inside','outside','success'])
 for i,(seed,d,fam) in enumerate(spec):
  w.writerows([[i,seed,d,fam,j,*COMB[j],*E[i,j],int(good[i,j])] for j in range(NC)])
with open(P/'per_task.csv','w') as f:
 w=csv.writer(f);w.writerow(['task','seed','d','family','fixed_train','fixed_inside','fixed_outside']+[x+'_'+y for x in names for y in ['oracle_id','oracle_success','oracle_inside','oracle_outside','train_id','train_success','train_inside','train_outside']])
 for i,(seed,d,fam) in enumerate(spec):
  row=[i,seed,d,fam,*base[i]]
  for name in names:
   sel,tr=sels[name];j,k=sel[i],tr[i];row.extend([j,int(good[i,j]),*E[i,j,1:],k,int(good[i,k]),*E[i,k,1:]])
  w.writerow(row)
# independent ambient diagnostics
G2=grid(-1,1,8192);O2=np.r_[grid(-2,-1,8192),grid(1,2,8192)];fi=features(G2);fo=features(O2);kg=np.einsum('nai,naj->aij',fi,fi)/len(fi);ko=np.einsum('nai,naj->aij',fo,fo)/len(fo);amp={name:float(eigh(ko[i],kg[i],eigvals_only=True)[-1]) for i,name in enumerate(NAMES)}
summary={'n':n,'unique_fits':int(E.shape[0]*E.shape[1]),'base_median':np.median(base,0).tolist(),'groups':out,'paired':pairs,'amp':amp,'max_chart_diff':max(float(np.load(p)['max_chart_diff']) for p in s),'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),'threads':1,'workers':4,'dtype':'float64','train_batch':768,'cpu':next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown')}}
(P/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
