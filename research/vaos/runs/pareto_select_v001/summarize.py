from prior import *
from prepare import ARMS,DEV,TEST
D=np.load(P/'dictionary.npz');diag=json.loads((P/'dictionary.json').read_text());rows=[];parts=[]
for i in range(0,512,32):
 rows.extend(csv.DictReader(open(P/f'shard_{i}.csv')));parts.append(np.load(P/f'shard_{i}.npz'))
assert len(rows)==512*len(ARMS);ss=specs(TEST,32);assert len(set(s[0] for s in ss))==512 and not set(s[0] for s in ss)&set(s[0] for s in specs(DEV,4))
for i,(seed,d,f) in enumerate(ss):
 for j,a in enumerate(ARMS):
  r=rows[i*7+j];assert (int(r['seed']),int(r['d']),r['family'],r['arm'])==(seed,d,f,a)
for r in rows:assert all(np.isfinite(float(r[k])) and float(r[k])>=0 for k in ['train','inside','outside','fit_seconds','chart_max_diff'])
with open(P/'per_task.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
np.savez_compressed(P/'coefficients.npz',**{k:np.concatenate([p[k] for p in parts]) for k in ['full','compact','pivot_rows','support','seeds']},arms=ARMS)
E=np.array([[float(r['inside']),float(r['outside'])] for r in rows]).reshape(512,7,2);idx={a:i for i,a in enumerate(ARMS)};pair={}
for a in ARMS:
 for b in ARMS:
  if a==b:continue
  ea,eb=E[:,idx[a]],E[:,idx[b]];pair[a+' vs '+b]={'median_reduction':np.median(1-ea/eb,axis=0).tolist(),'wins':np.sum(ea<eb,axis=0).tolist(),'both_20':int(np.all(ea<=.8*eb,axis=1).sum())}
def good(a):return np.all(E[:,idx[a],None,:]<=.8*E[:,[idx['fixed'],idx['metric']],:],axis=(1,2))
g=good('pareto20');k=int(g.sum());h=np.sqrt(np.log(20)/1024);lo=max(0,k/512-h);hi=min(1,k/512+h);fam=np.array([s[2] for s in ss]);d=np.array([s[1] for s in ss]);s={'n':512,'arms':ARMS,'primary':{'success':k,'proportion':k/512,'hoeffding_lower':lo,'hoeffding_upper':hi,'decision':'PASS' if lo>.5 else ('FAIL' if hi<.5 else 'UNCERTAIN')},'joint_success_against_fixed_and_metric':{a:int(good(a).sum()) for a in ['pareto5','pareto20','pareto50','penalty20','cut20']},'median_mse':dict(zip(ARMS,np.median(E,axis=0).tolist())),'pairwise':pair,'family':{f:{'median_mse':dict(zip(ARMS,np.median(E[fam==f],axis=0).tolist())),'reduction_vs_metric':{a:np.median(1-E[fam==f,idx[a]]/E[fam==f,idx['metric']],axis=0).tolist() for a in ARMS if a!='metric'},'primary_success':int(g[fam==f].sum())} for f in FAMS},'dimension':{str(n):{'n':int((d==n).sum()),'primary_success':int(g[d==n].sum())} for n in DIMS},'fit_seconds_median':{a:float(np.median([float(r['fit_seconds']) for r in rows if r['arm']==a])) for a in ARMS},'max_chart_prediction_diff':max(float(r['chart_max_diff']) for r in rows),'dictionary':diag,'fit_count':len(rows),'sum_worker_wall_seconds':float(sum(p['wall_seconds'] for p in parts))}
(P/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps({k:s[k] for k in ['primary','joint_success_against_fixed_and_metric','median_mse','family','fit_seconds_median','max_chart_prediction_diff','sum_worker_wall_seconds']},indent=2));print('pairs',json.dumps({k:v for k,v in pair.items() if k.split(' vs ')[0] in ['pareto5','pareto20','penalty20'] and k.split(' vs ')[1] in ['fixed','metric','penalty20','cut20']},indent=2))
