import nested_init as b
import numpy as np, scipy, json, csv, gzip, time, sys, platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import beta
from threadpoolctl import threadpool_info
R=Path(__file__).resolve().parent; Q=R/'results'
SEEDS={'clean':202612090401,'noise':202612090402,'perturbed':202612090403}
COUNTS={'clean':192,'noise':24,'perturbed':24}
NAMES=('direct','loose','strict','agreement')
def raw(t,x):
    y=b.target(t,x)
    if t['condition']=='perturbed': y=y+.012*np.sin(8.5*x+t['extra_phase'])
    return y
def task(c,i):
    t=b.make_task(SEEDS[c],i);t['condition']=c
    if c=='perturbed':t['extra_phase']=float(b.stable_rng(t['identity'],'extra').uniform(-np.pi,np.pi))
    return t
def data(t,ev=False):
    x=-2+4*(np.arange(96)+.5)/96; y=raw(t,x);mu=float(y.mean());sd=float(y.std())
    xv=np.sort(np.random.default_rng(np.random.SeedSequence(t['identity']+[991])).uniform(-2,2,96))
    d=dict(x=x,y=(y-mu)/sd,xv=xv,yv=(raw(t,xv)-mu)/sd,mu=mu,sd=sd)
    if t['condition']=='noise':
        d['y']+=b.stable_rng(t['identity'],'noise_train').normal(0,.003,len(x))
        d['yv']+=b.stable_rng(t['identity'],'noise_val').normal(0,.003,len(xv))
    if ev:
        xt=-2+4*(np.arange(512)+.5)/512;xo=np.r_[np.linspace(-4,-2,257)[:-1],np.linspace(2,4,257)[1:]]
        assert all(not np.intersect1d(a,c).size for a,c in [(x,xv),(x,xt),(xv,xt)])
        d.update(xt=xt,yt=(raw(t,xt)-mu)/sd,xo=xo,yo=(raw(t,xo)-mu)/sd)
    return d
def selected(a):return a['fits'][a['selected']]
def gate(s,name):
    st=time.process_time();f=selected(s);vr=b.risk(f['val']);tr=b.risk(f['train']);detail={}
    if name=='loose':e=vr<=1
    elif name=='strict':e=max(vr,tr)<=.2
    elif name=='agreement':
        x=np.r_[np.linspace(-4,-2,65),np.linspace(2,4,65)];y=b.predict(f['p'],x)
        good=[g for g in s['fits'] if g['depth']==3 and b.risk(g['val'])<=1]
        dis=max((b.risk(b.errors(b.predict(g['p'],x),y)) for g in good),default=0.)
        detail=dict(n_good=len(good),disagreement_risk=dis);e=vr<=1 and len(good)>=2 and dis<=1
    else:raise ValueError(name)
    return dict(early=bool(e),train_risk=tr,val_risk=vr,gate_cpu=time.process_time()-st,**detail)
def one(arg):
    c,i=arg;t=task(c,i);d=data(t);order=['direct','staged_random'] if (i//2)%2==0 else ['staged_random','direct']
    arms={n:b.run_arm(n,t['identity'],d) for n in order};gates={n:gate(arms['staged_random'],n) for n in NAMES[1:]}
    return dict(task=t,order=order,arms=arms,gates=gates)
def evaluate(o):
    t=o['task'];d=data(t,True);arms=o['arms'];out=[]
    for n in NAMES:
        g=o['gates'].get(n);early=bool(g and g['early']);source='staged_random' if early else 'direct';f=selected(arms[source]);es={k:b.errors(b.predict(f['p'],d[x]),d[y]) for k,x,y in [('train','x','y'),('val','xv','yv'),('test','xt','yt'),('outer','xo','yo')]}
        inside=b.risk(es['val'])<=1 and b.risk(es['test'])<=1;full=inside and b.risk(es['outer'])<=1
        comps=[arms['direct']] if n=='direct' else [arms['staged_random']]+([] if early else [arms['direct']]);fits=[ff for a in comps for ff in a['fits']]
        out.append(dict(condition=t['condition'],index=t['index'],parity=t['index']%2,policy=n,early=int(early),selected=source,inside=int(inside),full=int(full),cpu=sum(a['cpu_seconds'] for a in comps)+(g['gate_cpu'] if g else 0),nfev=sum(f['nfev'] for f in fits),njev=sum(f['njev'] for f in fits),ls_calls=sum(sum(a['initialization']['ls_by_columns'].values()) for a in comps),fits=len(fits),**{f'{k}_{m}':v for k,e in es.items() for m,v in zip(['rmse','max'],e)}))
    return out
def cp(k,n,upper=True):
    return (1. if k==n else float(beta.ppf(.975,k+1,n-k))) if upper else (0. if k==0 else float(beta.ppf(.025,k,n-k+1)))
def summary(rows):
    out={}
    for c,ns in COUNTS.items():
        by={(r['index'],r['policy']):r for r in rows if r['condition']==c};r0=[by[i,'direct'] for i in range(ns)];d={}
        for name in NAMES:
            rr=[by[i,name] for i in range(ns)];h=[int(x['full'] and not y['full']) for x,y in zip(r0,rr)];g=[int(y['full'] and not x['full']) for x,y in zip(r0,rr)]
            strata=[];pairs=[];delta=[]
            for parity in (0,1):
                ids=list(range(parity,ns,2));k=sum(h[i] for i in ids);strata.append(dict(n=len(ids),k=k,upper=cp(k,len(ids)),lower=cp(k,len(ids),False)));pairs.append(np.array([[rr[i]['cpu'],r0[i]['cpu']] for i in ids]));delta.append(np.array([rr[i]['full']-by[i,'loose']['full'] for i in ids]))
            rng=np.random.default_rng(90104);sm=np.zeros((20000,2));diff=np.zeros(20000)
            for a0,d0 in zip(pairs,delta):
                ii=rng.integers(len(a0),size=(20000,len(a0)));sm+=a0[ii].mean(1)/2;diff+=d0[ii].mean(1)/2
            rat=sm[:,0]/sm[:,1];lo,up=np.percentile(rat,[5,95]);hu=float(np.mean([z['upper'] for z in strata]));hl=float(np.mean([z['lower'] for z in strata]));ratio=sum(r['cpu'] for r in rr)/sum(r['cpu'] for r in r0)
            d[name]=dict(n=ns,inside=sum(r['inside'] for r in rr),full=sum(r['full'] for r in rr),early=sum(r['early'] for r in rr),harm=sum(h),gain=sum(g),harm_strata=strata,harm_upper=hu,harm_lower=hl,cpu_ratio=ratio,cpu_ratio_p05=float(lo),cpu_ratio_p95=float(up),cpu_mean=float(np.mean([r['cpu'] for r in rr])),cpu_quartiles=np.percentile([r['cpu'] for r in rr],[25,50,75]).tolist(),nfev=sum(r['nfev'] for r in rr),njev=sum(r['njev'] for r in rr),fits=sum(r['fits'] for r in rr),ls_calls=sum(r['ls_calls'] for r in rr),delta_full_vs_loose=float(np.mean([r['full']-by[i,'loose']['full'] for i,r in enumerate(rr)])),delta_ci95=np.percentile(diff,[2.5,97.5]).tolist())
        out[c]=d
    z=out['clean']['strict'];out['primary']='PASS' if z['harm_upper']<.05 and z['cpu_ratio_p95']<.9 else 'FAIL' if z['harm_lower']>.05 or z['cpu_ratio_p05']>.9 else 'UNCERTAIN'
    return out
def main():
    Q.mkdir(exist_ok=False);st=time.perf_counter()
    b.dump(Q/'pre_run.json',dict(seeds=SEEDS,counts=COUNTS,source={p:b.sha(R/p) for p in ['nested_init.py','run.py','protocol.md']},python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),cpu_model=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown'),blas=threadpool_info(),workers=4,checks=b.checks()))
    args=[(c,i) for c,n in COUNTS.items() for i in range(n)];objs=[]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for j,o in enumerate(ex.map(one,args),1):
            objs.append(o)
            if j%16==0:print('fitted',j,'/',len(args),'elapsed',round(time.perf_counter()-st,1),flush=True)
    path=Q/'frozen.json.gz'
    with gzip.open(path,'wt') as f:json.dump(objs,f,separators=(',',':'),allow_nan=False)
    b.dump(Q/'seal.json',dict(sha256=b.sha(path),n=len(objs),seconds=time.perf_counter()-st));rows=[r for o in objs for r in evaluate(o)]
    with (Q/'metrics.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    su=summary(rows);b.dump(Q/'summary.json',su);print(json.dumps(su,indent=2))
if __name__=='__main__':main()
