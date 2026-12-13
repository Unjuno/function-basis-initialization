import json,glob
import numpy as np,pandas as pd
from scipy.stats import beta
from pathlib import Path
P=json.load(open('protocol_v002.json'))
def summarize(stage):
    df=pd.concat([pd.read_csv(p) for p in sorted(glob.glob(stage+'_6*.csv'))],ignore_index=True)
    assert not df.duplicated(['seed','task','method','repeat']).any()
    count=24 if stage=='confirm' else 8; reps=2 if stage=='confirm' else 1
    assert len(df)==count*4*7*reps
    df.to_csv(stage+'_all.csv',index=False)
    a=df.groupby(['seed','task','method']).agg(capped=('capped','median'),test=('scored_test','median'),hit=('hit','min'),bad=('bad','max'),steps=('steps','median'),builds=('committed_builds','median'),wall=('wall','median'),build_s=('build_s','median'),monitor_s=('monitor_s','median'),hit_step=('hit_step','median')).reset_index()
    full=a[a.method=='full'].set_index(['seed','task']); summary={}; blocks=[]; per=[]
    for m in P['methods']:
        x=a[a.method==m].set_index(['seed','task']); assert x.index.equals(full.index)
        tr=(x.capped+1e-6)/(full.capped+1e-6); er=np.maximum(x.test,1e-15)/np.maximum(full.test,1e-15)
        t=np.exp(np.log(tr).groupby('seed').mean()); e=np.exp(np.log(er).groupby('seed').mean()); h=x.hit.groupby('seed').sum(); fh=full.hit.groupby('seed').sum(); ok=(t<=.8)&(e<=1)&(h>=fh)&(x.bad.groupby('seed').max()==0)&(full.bad.groupby('seed').max()==0)
        k=int(ok.sum()); n=len(ok); lo=float(beta.ppf(.025,k,n-k+1)) if k else 0.; hi=float(beta.ppf(.975,k+1,n-k)) if k<n else 1.
        refresh=np.divide(x.builds,x.steps,out=np.zeros(len(x)),where=x.steps>0)
        sm=dict(k=k,n=n,lo=lo,hi=hi,decision='PASS' if lo>.5 else 'FAIL' if hi<.5 else 'UNCERTAIN',time_ratio=float(t.median()),error_ratio=float(e.median()),hits=int(x.hit.sum()),steps=float(x.steps.median()),builds=float(x.builds.median()),refresh_rate=float(np.median(refresh)),bad=int(x.bad.sum()),median_wall=float(x.wall.median()),build_s=float(x.build_s.median()),monitor_s=float(x.monitor_s.median()))
        summary[m]=sm
        for seed in t.index:blocks.append(dict(seed=seed,method=m,time_ratio=t[seed],error_ratio=e[seed],hits=h[seed],full_hits=fh[seed],success=int(ok[seed])))
        for task in P['tasks']:
            z=x.xs(task,level='task'); b=full.xs(task,level='task'); per.append(dict(method=m,task=task,hits=int(z.hit.sum()),n=len(z),capped_ms=1000*z.capped.median(),test_median=z.test.median(),error_ratio=np.median(np.maximum(z.test,1e-15)/np.maximum(b.test,1e-15)),steps=z.steps.median(),builds=z.builds.median(),refresh_rate=np.median(z.builds/np.maximum(z.steps,1))))
    summary['diagnostics']=dict(rows=len(df),bad=int(df.bad.sum()),max_overshoot_ms=float(1000*df.overshoot.max()),median_overshoot_ms=float(1000*df.overshoot.median()),max_committed_ms=float(1000*df.last_commit.max()),repeats=reps,n=count)
    if reps==2:
        z=df.pivot(index=['seed','task','method'],columns='repeat',values='hit_seconds').dropna(); summary['diagnostics']['timing_repeat_relative_difference_median']=float(np.median(np.abs(z[0]-z[1])/((z[0]+z[1])/2)))
    pd.DataFrame(blocks).to_csv(stage+'_seed_blocks.csv',index=False); pd.DataFrame(per).to_csv(stage+'_per_task.csv',index=False); json.dump(summary,open(stage+'_summary.json','w'),indent=2); print(stage,json.dumps(summary,indent=1));print(pd.DataFrame(per).round(5).to_string(index=False))
if __name__=='__main__':
    import sys
    summarize(sys.argv[1])
