from run import *
# Exploratory after primary results: stratified 4-fold cross-fit, not independent confirmatory inference.
E=np.concatenate([np.load(p)['errors'] for p in sorted(P.glob('shard_*.npz'))]);base=E[:,0];S=(E[:,:,1]<=1.05*base[:,None,1])&(E[:,:,2]<=.8*base[:,None,2]);fold=np.arange(512)%4;ids=np.arange(NC);old=GROUPIDX[0];results=[];cross=np.zeros(512,bool);ctr=np.zeros(512,bool);counts=np.zeros(NC,int);trainpick=np.zeros(512,int)
for k in range(4):
 t=fold!=k;v=~t;selected=[0];covered=S[t,0].copy();total=S[t].sum(0)
 while len(selected)<64:
  gain=S[t][~covered].sum(0);available=np.setdiff1d(ids,selected);j=sorted(available,key=lambda j:(-gain[j],-total[j],j))[0];selected.append(int(j));covered|=S[t,j]
 c=np.array(selected);counts[c]+=1;cross[v]=S[v][:,c].any(1);tr=c[E[v][:,c,0].argmin(1)];trainpick[v]=tr;ctr[v]=S[np.flatnonzero(v),tr];results.append({'fold':k,'heldout_n':int(v.sum()),'selected':selected,'train_coverage':int(covered.sum()),'heldout_oracle_success':int(cross[v].sum()),'heldout_train_success':int(ctr[v].sum())})
# random equally sized libraries, not independent samples of tasks.
r=np.random.default_rng(202612121003);random=[]
for _ in range(256):
 c=np.r_[0,r.choice(ids[1:],size=63,replace=False)];random.append(int(S[:,c].any(1).sum()))
out={'method':'posthoc stratified cross-fit, 4 held-out folds; no independent confidence claim','folds':results,'crossfit_oracle_success':int(cross.sum()),'crossfit_train_success':int(ctr.sum()),'old_oracle_success':int(S[:,old].any(1).sum()),'union_oracle_success':int(S.any(1).sum()),'crossfit_gain':int((cross&~S[:,old].any(1)).sum()),'crossfit_loss':int((~cross&S[:,old].any(1)).sum()),'selected_in_all_4_folds':np.flatnonzero(counts==4).tolist(),'random_64_library_success_quantiles':np.quantile(random,[0,.05,.5,.95,1]).tolist(),'random_seed':202612121003,'per_family':{f:int(cross[np.array([s[2]==f for s in specs(SEED,32)])].sum()) for f in FAMS}}
(P/'coverage.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='folds'},indent=2))
