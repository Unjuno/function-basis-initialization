from run import *
from collections import Counter
rows=[];parts=[]
for i in range(0,256,16):rows.extend(csv.DictReader(open(Q/f'shard_{i}.csv')));parts.append(np.load(Q/f'shard_{i}.npz'))
ss=specs(SEED,16);assert len(rows)==256
for i,r in enumerate(rows):
 assert (int(r['seed']),int(r['d']),r['family'])==ss[i]
 for k in ['boundary','random']:
  j=min(ARMS,key=lambda a:float(r[f'{a}_{k}_val']));assert r[k+'_choice']==j
 for k in ['boundary','random','oracle']:
  for e in ['train','inside','outside']:assert r[f'{k}_{e}']==r[f'{r[k+"_choice"]}_{e}']
with open(Q/'per_task.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
np.savez_compressed(Q/'coefficients.npz',**{k:np.concatenate([p[k] for p in parts]) for k in ['compact','full','pivots','support','seeds']},arms=ARMS)
A=ARMS+['boundary','random','oracle'];E={a:np.array([[float(r[a+'_inside']),float(r[a+'_outside'])] for r in rows]) for a in A};good={a:(E[a][:,0]<=1.05*E['fixed'][:,0])&(E[a][:,1]<=.8*E['fixed'][:,1]) for a in A};k=int(good['boundary'].sum());h=np.sqrt(np.log(20)/(2*256));lo=max(0,k/256-h);hi=min(1,k/256+h);fam=np.array([s[2] for s in ss]);s={'n':256,'fit_count':256*12,'full_fits':256*4,'split_fits':256*8,'primary':{'success':k,'proportion':k/256,'hoeffding_lower':lo,'hoeffding_upper':hi,'decision':'PASS' if lo>.5 else ('FAIL' if hi<.5 else 'UNCERTAIN')},'median_mse':{a:np.median(e,axis=0).tolist() for a,e in E.items()},'median_reduction_vs_fixed':{a:np.median(1-e/E['fixed'],axis=0).tolist() for a,e in E.items()},'joint_success':{a:int(g.sum()) for a,g in good.items()},'choice_counts':{k:dict(Counter(r[k+'_choice'] for r in rows)) for k in ['boundary','random','oracle']},'family':{f:{'n':int((fam==f).sum()),'success':{a:int(g[fam==f].sum()) for a,g in good.items()},'reduction_vs_fixed':{a:np.median(1-e[fam==f]/E['fixed'][fam==f],axis=0).tolist() for a,e in E.items()},'choice_counts':{k:dict(Counter(r[k+'_choice'] for i,r in enumerate(rows) if fam[i]==f)) for k in ['boundary','random','oracle']}} for f in FAMS}}
assert np.all(good['oracle']>=good['boundary']) and np.all(good['oracle']>=good['random']);(Q/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps({k:s[k] for k in ['n','fit_count','primary','median_mse','median_reduction_vs_fixed','joint_success','choice_counts','family']},indent=2))
