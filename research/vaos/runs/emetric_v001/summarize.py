from run import *
D=np.load(P/'dictionary.npz');B={k:D[k] for k in ARMS};parts=[np.load(P/f'shard_{i}.npz') for i in range(0,512,128)];rows=[]
for i in range(0,512,128):
 with open(P/f'shard_{i}.csv') as f: rows.extend(csv.DictReader(f))
assert len(rows)==512*7;assert len(set(int(r['seed']) for r in rows))==512
for j,(seed,d,f) in enumerate(specs(20261210602,32)):
 assert all(int(r['seed'])==seed and int(r['d'])==d and r['family']==f and r['arm']==a for r,a in zip(rows[j*7:j*7+7],ARMS))
with open(P/'per_task.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
np.savez_compressed(P/'coefficients.npz',**{k:np.concatenate([x[k] for x in parts]) for k in ['full','compact','pivot_rows','support','seeds']},arms=ARMS)
e=np.array([[float(r['inside']),float(r['outside'])] for r in rows]).reshape(-1,len(ARMS),2);assert np.all(np.isfinite(e)) and np.all(e>0);idx={k:i for i,k in enumerate(ARMS)};good=np.all(e[:,idx['stable_metric'],None,:]<=.8*e[:,[idx['coefficient'],idx['fixed']]],axis=(1,2));k=int(good.sum());n=len(good);pairs={}
for a in ARMS:
 for b in ARMS:
  if a==b:continue
  aa=e[:,idx[a]];bb=e[:,idx[b]];pairs[a+' vs '+b]={'median_reduction':np.median(1-aa/bb,axis=0).tolist(),'wins':np.sum(aa<bb,axis=0).tolist(),'both_20':int(np.all(aa<=.8*bb,axis=1).sum())}
# independent Gram quadrature with 16384 nodes, plus coefficient and function equivalence
xin=grid(-1,1,16384);xout=np.r_[grid(-2,-1,8192),grid(1,2,8192)];X=phi(xin);Y=phi(xout);KI=X.T@X/len(X);KOO=Y.T@Y/len(Y)
diag={a:{'gram_cond':float(np.linalg.cond(v.T@K@v)),'max_amp':float(eigh(v.T@KO@v,v.T@K@v,eigvals_only=True)[-1]),'fine_grid_amp':float(eigh(v.T@KOO@v,v.T@KI@v,eigvals_only=True)[-1])} for a,v in B.items()}
rng=np.random.default_rng(20261210603);err=[];eq=[];exact=[]
for _ in range(100):
 C=rng.normal(size=(10,10));L=C-rng.normal(size=(10,10));a=np.sum((S@L@S)**2);b=np.einsum('ij,kl,ik,jl',L,L,K,K);err.append(abs(a-b)/max(a,1e-30));q,_=np.linalg.qr(rng.normal(size=(10,10)));H=q@np.diag(np.geomspace(.5,2,10))@q.T;Hi=np.linalg.inv(H);Cp=Hi.T@C@Hi;xp=phi(G[::32]);old=np.einsum('ni,ij,nj->n',xp,C,xp[::-1]);new=np.einsum('ni,ij,nj->n',xp@H.T,Cp,xp[::-1]@H.T);eq.append(np.max(abs(old-new)));exact.append(abs(np.mean((xp@L@xp.T)**2)-a))
# compact reconstruction independent of prediction path, all matrices
F=np.load(P/'coefficients.npz');errc=[]
for full,packed,ps in zip(F['full'],F['compact'],F['pivot_rows']):
 assert len(packed)==77;assert np.array_equal(full[:41],packed[:41]);
 for p,ij in enumerate(ps):
  q=packed[41+12*p:53+12*p];rr=q[:8].reshape(2,4);other=[i for i in range(4) if i not in ij];rec=np.zeros((4,4));rec[ij]=rr;rec[other]=q[8:].reshape(2,2)@rr;errc.append(np.max(abs(rec-full[41+16*p:57+16*p].reshape(4,4))))
summary={'protocol_sha256':hashlib.sha256((P/'protocol.md').read_bytes()).hexdigest(),'dictionary_sha256':hashlib.sha256((P/'dictionary.npz').read_bytes()).hexdigest(),'arms':ARMS,'n':n,'primary':{'success':k,'one_sided_95_bounds':ci(k,n),'hoeffding_upper':min(1.,k/n+np.sqrt(np.log(20)/(2*n))),'decision':'PASS' if ci(k,n)[0]>.5 else ('FAIL' if ci(k,n)[1]<.5 else 'UNCERTAIN')},'median_mse':dict(zip(ARMS,np.median(e,axis=0).tolist())),'pairs':pairs,'dictionary':diag,'ambient_amp':amp.tolist(),'stable_dim':Qs.shape[1],'strata':[{'d':d,'family':f,'success':int(good[i*32:(i+1)*32].sum()),'median_mse':dict(zip(ARMS,np.median(e[i*32:(i+1)*32],axis=0).tolist()))} for i,(d,f) in enumerate((d,f) for d in DIMS for f in FAMS)],'max_chart_prediction_diff':max(float(r['chart_max_diff']) for r in rows),'max_chart_matrix_diff':float(max(errc)),'charts_checked':len(errc),'metric_identity_relative_max':max(err),'basis_change_prediction_abs_max':max(eq),'fit_count':len(rows),'shard_wall_seconds':sum(float(x['wall_seconds']) for x in parts),'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),'threads':1,'dtype':'float64','train_batch':768}}
(P/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:summary[k] for k in ['primary','median_mse','dictionary','max_chart_matrix_diff','max_chart_prediction_diff','metric_identity_relative_max','basis_change_prediction_abs_max','shard_wall_seconds','environment']},indent=2));print('PAIRS');
for k in ['metric vs coefficient','stable_metric vs metric','stable_metric vs fixed','stable_metric vs coefficient','stable_metric vs stable_fixed','metric_ridge vs metric','stable_metric_ridge vs stable_metric','stable_fixed vs fixed']:print(k,pairs[k])
print('strata successes',[(r['d'],r['family'],r['success']) for r in summary['strata']])
