from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import beta
R=Path(__file__).resolve().parent;P=json.loads((R/'protocol.json').read_text());B=json.loads((R/'baseline.json').read_text())
def load(prefix,seeds,rows_per_seed):
 frames=[]
 for s in seeds:
  x=pd.read_csv(R/f'{prefix}_{s}.csv');assert len(x)==rows_per_seed and set(x.seed)=={s};frames.append(x)
 return pd.concat(frames,ignore_index=True)
def geom(a):return float(np.exp(np.log(np.asarray(a,dtype=float)).mean()))
def cp(k,n):
 lo=float(beta.ppf(.05,k,n-k+1)) if k else 0.;hi=float(beta.ppf(.95,k+1,n-k)) if k<n else 1.
 return {'successes':int(k),'n':int(n),'one_sided95_lower':lo,'one_sided95_upper':hi,'verdict':'PASS' if lo>.5 else 'FAIL' if hi<.5 else 'UNCERTAIN'}
def describe(a):
 return {'median':float(np.median(a)),'min':float(np.min(a)),'max':float(np.max(a))}
x=load('confirm',P['confirmation'],300);l=load('learning',P['learning_seeds'],20);dev=load('dev',P['development'],180)
assert not x.duplicated(['seed','condition','method','repeat']).any() and not l.duplicated(['seed','condition','method','repeat']).any()
assert x.rel_direction.notna().all() and l[['train','val','test','capped']].notna().all().all()
a=x.groupby(['seed','condition','d','latent','family','method']).seconds.median().unstack().reset_index();a['baseline']=[B[str(r.condition)] for _,r in a.iterrows()];a['base']=[r[r.baseline] for _,r in a.iterrows()];a['ratio']=a.manifold/a.base;a['param_ratio']=a.param/a.base
p=x[x.method=='manifold'].groupby(['seed','condition']).agg(prep=('prep_seconds','first'),k=('k','median'),pe=('pe','median'),rank=('input_rank','first'),rel=('rel_direction','max'),res=('normal_residual','max'),used=('used','first'),fallback=('fallback','max')).reset_index();a=a.merge(p,on=['seed','condition']);a['cold']=(a.manifold+a.prep)/a.base
z=[]
for seed,g in a[a.family=='affine'].groupby('seed'):
 r=geom(g.ratio);e=float(g.rel.max());z.append(dict(seed=int(seed),warm_ratio=r,cold_ratio=geom(g.cold),param_ratio=geom(g.param_ratio),max_rel_direction=e,success=int(r<=.8 and e<=1e-7)))
fblock=pd.DataFrame(z);fstats=cp(fblock.success.sum(),len(fblock));fstats.update(warm_ratio=describe(fblock.warm_ratio),cold_ratio=describe(fblock.cold_ratio),param_ratio=describe(fblock.param_ratio),max_rel_direction=float(x.rel_direction.max()),max_cert=float(x.normal_residual.max()),fallbacks=int(x.fallback.sum()),all_conditions_ratio=describe(a.ratio),cold_successes=int((fblock.cold_ratio<=.8).sum()))
fsummary=a.groupby(['family','d','latent']).agg(ratio=('ratio','median'),cold=('cold','median'),param_ratio=('param_ratio','median'),k=('k','median'),rank=('rank','median'),pe=('pe','median'),base_ms=('base','median'),manifold_ms=('manifold','median'),prep_ms=('prep','median'),max_rel=('rel','max'),manifold_cells=('used',lambda u:int((u=='manifold_cell').sum()))).reset_index();fsummary[['base_ms','manifold_ms','prep_ms']]*=1000
b=l.groupby(['seed','condition','d','latent','family','method']).agg(capped=('capped','median'),test=('test','median'),hit=('hit','min'),bad=('bad','max'),steps=('steps','median'),prep=('prep_seconds','median'),ks=('mean_k_ratio','median')).unstack();b.columns=['_'.join(c) for c in b.columns];b=b.reset_index();b['tr']=b.capped_manifold/b.capped_baseline;b['er']=b.test_manifold/b.test_baseline
z=[]
for seed,g in b[b.family=='affine'].groupby('seed'):
 tr=geom(g.tr);er=geom(g.er);h0=int(g.hit_baseline.sum());h1=int(g.hit_manifold.sum());bad=int(g.bad_manifold.max());z.append(dict(seed=int(seed),time_ratio=tr,test_ratio=er,hit_baseline=h0,hit_manifold=h1,bad=bad,success=int(tr<=.8 and er<=1 and h1>=h0 and not bad)))
lblock=pd.DataFrame(z);lstats=cp(lblock.success.sum(),len(lblock));lstats.update(time_ratio=describe(lblock.time_ratio),test_ratio=describe(lblock.test_ratio),hits_baseline=int(b.hit_baseline.sum()),hits_manifold=int(b.hit_manifold.sum()),bad=int(l.bad.sum()),max_cert=float(l.certmax.max()),fallbacks=int(l.fallbacks.sum()),max_overshoot=float(l.overshoot.max()))
lsummary=b.groupby(['family','d','latent']).agg(time_ratio=('tr','median'),test_ratio=('er','median'),base_hits=('hit_baseline','sum'),manifold_hits=('hit_manifold','sum'),base_steps=('steps_baseline','median'),manifold_steps=('steps_manifold','median'),prep_ms=('prep_manifold','median'),k_ratio=('ks_manifold','median'),base_time_ms=('capped_baseline','median'),manifold_time_ms=('capped_manifold','median'),base_test=('test_baseline','median'),manifold_test=('test_manifold','median')).reset_index();lsummary[['prep_ms','base_time_ms','manifold_time_ms']]*=1000
for name,table in [('fixed_pairs',a),('fixed_conditions',fsummary),('fixed_blocks',fblock),('learning_pairs',b),('learning_conditions',lsummary),('learning_blocks',lblock)]:table.to_csv(R/(name+'.csv'),index=False)
out={'fixed_confirm_records':len(x),'fixed_development_records':len(dev),'learning_records':len(l),'fixed':fstats,'learning':lstats,'baseline_choices':pd.Series(B).value_counts().to_dict(),'route_counts':a.groupby(['family','used']).size().unstack(fill_value=0).to_dict(orient='index'),'rank_by_family':a.groupby('family')['rank'].agg(['min','max']).to_dict(orient='index')}
(R/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2));print(lsummary.to_string(index=False));print(fsummary.to_string(index=False))
