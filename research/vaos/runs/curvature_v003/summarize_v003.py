import json,csv,sys,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import beta
R=Path(__file__).resolve().parent
P=json.loads((R/'protocol_v003.json').read_text())

def writecsv(name,rows):
    with (R/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summarize(stage):
    S=P[stage];methods=P['methods'];tasks=P['tasks'];seeds=S['seeds'];reps=S['repeats'];allrows=[];groups=defaultdict(list)
    for seed in seeds:
        with (R/f'{stage}_{seed}.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==len(tasks)*len(methods)*reps
        allrows.extend(rows)
        for x in rows:groups[(int(x['seed']),x['task'],x['method'])].append(x)
    assert len(groups)==len(seeds)*len(tasks)*len(methods)
    med=lambda seq:float(np.median(seq))
    cases={}
    for key,r in groups.items():
        assert sorted(int(x['repeat']) for x in r)==list(range(reps))
        q=dict(capped=med([float(x['capped']) for x in r]),test=med([float(x['scored_test']) for x in r]),hit=min(int(x['hit']) for x in r),bad=max(int(x['bad']) for x in r),steps=med([int(x['steps']) for x in r]),builds=med([int(x['builds']) for x in r]),mean_cg=med([int(x['cg_iters'])/max(1,int(x['steps'])) for x in r]),bad_residual_rate=med([int(x['cg_bad_residual_steps'])/max(1,int(x['steps'])) for x in r]),mean_residual=med([float(x['mean_primal_residual']) for x in r]))
        cases[key]=q
    def compare(base):
        out={};blocks=[];per=[]
        for method in methods:
            ts=[];es=[];hits=[];success=[]
            for seed in seeds:
                b=[cases[seed,t,base] for t in tasks];z=[cases[seed,t,method] for t in tasks]
                tr=math.exp(sum(math.log((x['capped']+1e-6)/(y['capped']+1e-6)) for x,y in zip(z,b))/len(tasks))
                er=math.exp(sum(math.log(max(x['test'],1e-15)/max(y['test'],1e-15)) for x,y in zip(z,b))/len(tasks))
                h=sum(x['hit'] for x in z);bh=sum(y['hit'] for y in b);ok=int(tr<=.8 and er<=1 and h>=bh and not any(x['bad'] for x in z+b))
                ts.append(tr);es.append(er);hits.append(h);success.append(ok)
                blocks.append(dict(seed=seed,method=method,base=base,time_ratio=tr,error_ratio=er,hits=h,base_hits=bh,success=ok))
            k=sum(success);n=len(seeds);lo=float(beta.ppf(.0125,k,n-k+1)) if k else 0.;hi=float(beta.ppf(.9875,k+1,n-k)) if k<n else 1.
            z=[cases[s,t,method] for s in seeds for t in tasks]
            out[method]=dict(k=k,n=n,lower=lo,upper=hi,verdict=('PASS' if lo>.5 else 'FAIL' if hi<.5 else 'UNCERTAIN') if base=='full' and method!=base and stage=='confirm' else 'DESCRIPTIVE',time_ratio=med(ts),error_ratio=med(es),hits=sum(hits),median_steps=med([x['steps'] for x in z]),median_builds=med([x['builds'] for x in z]),median_cg_iters=med([x['mean_cg'] for x in z]),median_bad_residual_rate=med([x['bad_residual_rate'] for x in z]),median_mean_residual=med([x['mean_residual'] for x in z]))
            for t in tasks:
                z=[cases[s,t,method] for s in seeds];b=[cases[s,t,base] for s in seeds]
                per.append(dict(task=t,method=method,base=base,hits=sum(x['hit'] for x in z),capped_ms=1000*med([x['capped'] for x in z]),test_median=med([x['test'] for x in z]),time_ratio=med([(x['capped']+1e-6)/(y['capped']+1e-6) for x,y in zip(z,b)]),error_ratio=med([max(x['test'],1e-15)/max(y['test'],1e-15) for x,y in zip(z,b)]),steps=med([x['steps'] for x in z]),builds=med([x['builds'] for x in z]),cg_iters=med([x['mean_cg'] for x in z]),bad_residual_rate=med([x['bad_residual_rate'] for x in z])))
        return out,blocks,per
    primary,blocks,per=compare('full');secondary,b2,p2=compare('kernel_exact')
    diffs=[]
    if reps==2:
        for r in groups.values():
            if all(int(x['hit']) for x in r):
                a,b=(float(x['hit_seconds']) for x in r);diffs.append(abs(a-b)/((a+b)/2))
    report=dict(stage=stage,rows=len(allrows),width=S['width'],n_seeds=len(seeds),repeats=reps,primary=primary,vs_kernel=secondary,diagnostics=dict(bad=sum(int(x['bad']) for x in allrows),max_overshoot_ms=1000*max(float(x['overshoot']) for x in allrows),max_commit_ms=1000*max(float(x['last_commit']) for x in allrows),repeat_relative_difference_median=med(diffs) if diffs else None))
    writecsv(stage+'_all.csv',allrows);writecsv(stage+'_seed_blocks.csv',blocks+b2);writecsv(stage+'_per_task.csv',per+p2);(R/f'{stage}_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(stage,report['diagnostics']);print('vs full:');
    for m,x in primary.items():print(m, {k:round(v,5) if isinstance(v,float) else v for k,v in x.items()})
    print('vs kernel:');
    for m,x in secondary.items():print(m,{k:x[k] for k in ['k','time_ratio','error_ratio','hits']})
if __name__=='__main__':summarize(sys.argv[1])
