"""Size-stratified DAG search; independent complex functions and linear references."""
from __future__ import annotations
import argparse,csv,hashlib,itertools,json,math,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from . import dag_search as base
from .benchmark import digest,save_json,environment

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/search_v002.json'
METHODS=('strat_adaptive','strat_random','template','unstrat_adaptive')
REFS=('chebyshev','fourier','rbf','spline')
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def compact(p,x):base.compact(p,x)
def source():
    paths=(CONFIG,Path(__file__),ROOT/'src/fbi/dag_search.py',ROOT/'src/fbi/translation.py',ROOT/'src/fbi/benchmark.py')
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}

def tasks(q):
    ts=base.tasks(q)
    for t in ts:
        r=np.random.default_rng(np.random.SeedSequence(t['identity']+[449]))
        t['mod2']=float(r.uniform(.8,2.8));t['depth2']=float(r.uniform(.35,1.3))
        t['phase2']=float(r.uniform(-1,1));t['gate']=float(r.uniform(2.,6.))
    return ts
def target(t,x):
    if t['family']=='nested_phase':
        return np.sin(t['scale']*x+t['depth']*np.sin(t['mod']*x+t['depth2']*np.sin(t['mod2']*x+t['phase2']))+t['phase'])
    if t['family']=='gated':
        return np.tanh(t['gate']*(x-t['center']))*np.sin(2*t['scale']*x+t['phase'])
    return base.target(t,x)
def observed(t,q,test=False):
    r=q['domain'];x=-r+2*r*(np.arange(q['n_train'])+.5)/q['n_train'];y=target(t,x)
    mu=float(y.mean());sd=max(float(y.std()),1e-12)
    rng=np.random.default_rng(np.random.SeedSequence(t['identity']+[991]))
    xv=np.sort(rng.uniform(-r,r,q['n_validation']))
    d={'x':x,'y':(y-mu)/sd,'xv':xv,'yv':(target(t,xv)-mu)/sd,'mu':mu,'sd':sd}
    if test:
        xt=-r+2*r*(np.arange(q['n_test'])+.5)/q['n_test']
        assert not np.intersect1d(x,xt).size and not np.intersect1d(xv,xt).size and not np.intersect1d(x,xv).size
        xo=np.r_[np.linspace(-q['outer'],-r,257)[:-1],np.linspace(r,q['outer'],257)[1:]]
        d.update(xt=xt,yt=(target(t,xt)-mu)/sd,xo=xo,yo=(target(t,xo)-mu)/sd)
    return d

def schedule(q,r):
    # Interleaved rounds, deterministic randomized order; same across stratified methods.
    quota={int(k):v for k,v in q['quota'].items()};order=[]
    while any(quota.values()):
        for n in r.permutation(sorted(quota)):
            n=int(n)
            if quota[n]:order.append(n);quota[n]-=1
    assert len(order)==q['fit_budget']-len(base.common())
    return order

def random_n(r,q,n,seen):
    for _ in range(20000):
        ns=[]
        for i in range(1,n+1):
            k=int(r.integers(1,i+1));parents=tuple(sorted(map(int,r.choice(i,k,replace=False))))
            ns.append((int(r.integers(4)),parents))
        o=tuple(i for i in range(n+1) if r.random()<.55)
        g=base.allowed((tuple(ns),o),q)
        if g is not None and g not in seen:return g
    raise RuntimeError('stratum exhausted')

def quota_search(t,rep,method,d,q,shared):
    rr=np.random.default_rng(np.random.SeedSequence(t['identity']+[rep,229]))
    order=schedule(q,rr)
    # Identical base seed and proposal RNG for the adaptive/random arms, divergent after decisions.
    r=np.random.default_rng(np.random.SeedSequence(t['identity']+[rep,3 if method!='template' else 7]))
    rs=[dict(z) for z in shared];seen={base.graph_tuple(z['g']) for z in rs};thr=q['thresholds'][q['primary_threshold_index']]
    pool={n:[] for n in (2,3,4)}
    if method=='template':
        for g in base.template_order(r,q):
            if len(g[0]) in pool:pool[len(g[0])].append(g)
        assert all(len(pool[n])>=q['quota'][str(n)] for n in pool)
    start=time.perf_counter()
    for i,n in enumerate(order):
        parent=None;g=None
        if method=='template':g=pool[n].pop(0)
        elif method=='strat_adaptive' and i%5!=4:
            # Preserve the v001 parent ranking; only accept mutations in the allocated size.
            ps=sorted(range(len(rs)),key=lambda j:(base.risk(rs[j],thr)*(1+.10*rs[j]['slots']),rs[j]['slots'],j))[:4]
            ps=sorted(set(ps+[base.choose(rs,thr),min(range(len(rs)),key=lambda j:base.risk(rs[j],thr))]))
            if ps:
                for _ in range(60):
                    j=int(r.choice(ps));c=base.mutate(base.graph_tuple(rs[j]['g']),r,q)
                    if c is not None and len(c[0])==n and c not in seen:g=c;parent=j;break
        if g is None:g=random_n(r,q,n,seen)
        assert g not in seen and len(g[0])==n
        seen.add(g);z=base.fit(g,t,rep,d,q);z['parent']=parent;rs.append(z)
    assert len(rs)==len(seen)==q['fit_budget']
    assert Counter(len(z['g'][0]) for z in rs[10:])==Counter({int(k):v for k,v in q['quota'].items()})
    return {'method':method,'rep':rep,'fits':rs,'choices':[base.choose(rs,thr) for thr in q['thresholds']],
      'logical_seconds':sum(z['seconds'] for z in rs)+max(0.,time.perf_counter()-start-sum(z['seconds'] for z in rs[10:])),
      'nfev':sum(z['nfev'] for z in rs),'njev':sum(z['njev'] for z in rs)}

def matrix(kind,n,x,q):
    r=q['domain'];u=x/r
    if kind=='chebyshev':return np.polynomial.chebyshev.chebvander(u,n-1)
    if kind=='fourier':
        a=[np.ones(len(x))]
        if n>=2:a.append(u)
        for k in range(1,7):
            a.extend([np.sin(k*np.pi*u),np.cos(k*np.pi*u)])
        return np.column_stack(a[:n])
    if kind=='rbf':
        a=[np.ones(len(x))]
        if n>=2:a.append(u)
        if n>2:
            centers=np.linspace(-r,r,n-2);w=max(.25,2*r/max(n-3,1))
            a.extend(np.exp(-.5*((x-c)/w)**2) for c in centers)
        return np.column_stack(a)
    if kind=='spline':
        if n==1:return np.ones((len(x),1))
        knots=np.linspace(-r,r,n)
        return np.column_stack([np.interp(x,knots,z) for z in np.eye(n)])
    raise ValueError(kind)
def reference(d,q):
    out={}
    for k in REFS:
        start=time.perf_counter();rs=[]
        for n in range(1,q['max_slots']+1):
            p=np.linalg.lstsq(matrix(k,n,d['x'],q),d['y'],rcond=1e-10)[0]
            v=base.error(matrix(k,n,d['xv'],q)@p,d['yv'])
            if not np.all(np.isfinite(np.r_[p,v])):raise FloatingPointError(k)
            rs.append({'slots':n,'p':p.tolist(),'val':v})
        out[k]={'fits':rs,'choices':[base.choose(rs,t) for t in q['thresholds']],'seconds':time.perf_counter()-start}
    return out

def one_task(args):
    t,q=args;d=observed(t,q);ss=[]
    for rep in q['replicates']:
        shared=[base.fit(g,t,rep,d,q) for g in base.common()]
        for z in shared:z['parent']=None
        for m in METHODS:
            if m=='unstrat_adaptive':
                s=base.run_search(t,rep,'adaptive',d,q,shared);s['method']=m
            else:s=quota_search(t,rep,m,d,q,shared)
            ss.append(s)
    return {'task':t['id'],'searches':ss,'references':reference(d,q)}

def freeze(out,split,start,count):
    q=load(CONFIG);ts=[t for t in tasks(q) if t['split']==split];p=out/split;p.mkdir(parents=True,exist_ok=True)
    if (p/'freeze.json').exists():raise FileExistsError('sealed')
    if split=='holdout':
        f=load(out/'development'/'freeze.json');assert f['source']==source() and f['config_digest']==digest(q)
    if (p/'manifest.json').exists():
        assert digest(load(p/'manifest.json'))==digest(ts) and digest(load(p/'config.json'))==digest(q)
    else:
        save_json(p/'manifest.json',ts);save_json(p/'config.json',q);save_json(p/'environment.json',environment())
    batch=ts[start:start+count];files=[p/(t['id'].replace(':','_')+'.json') for t in batch]
    if not batch or any(x.exists() for x in files):raise FileExistsError('batch')
    st=time.perf_counter()
    with ProcessPoolExecutor(max_workers=q['workers']) as ex:
        for t,f,z in zip(batch,files,ex.map(one_task,[(t,q) for t in batch])):
            assert z['task']==t['id'];compact(f,z);print(t['id'],flush=True)
    sec=time.perf_counter()-st
    save_json(p/f'batch_{start:03d}.json',{'source':source(),'start':start,'count':len(batch),'seconds':sec,'files':{x.name:sha(x) for x in files}})
    print(split,start,len(batch),sec)

def seal(out,split):
    q=load(CONFIG);p=out/split;ts=[t for t in tasks(q) if t['split']==split];assert not (p/'freeze.json').exists()
    selected=[];files={}
    for t in ts:
        f=p/(t['id'].replace(':','_')+'.json');r=load(f);files[f.name]=sha(f);assert r['task']==t['id']
        assert {(s['method'],s['rep']) for s in r['searches']}=={(m,k) for m in METHODS for k in q['replicates']}
        for s in r['searches']:
            a=s['fits'];assert len(a)==len({base.graph_tuple(z['g']) for z in a})==q['fit_budget']
            assert all(base.allowed(base.graph_tuple(z['g']),q)==base.graph_tuple(z['g']) and len(z['p'])==z['slots']==base.slots(base.graph_tuple(z['g'])) for z in a)
            if s['method']!='unstrat_adaptive':assert Counter(len(z['g'][0]) for z in a[10:])==Counter({int(k):v for k,v in q['quota'].items()})
            for i,h in enumerate(q['thresholds']):
                j=base.choose(a,h);assert j==s['choices'][i];z=a[j]
                selected.append({'task':t['id'],'family':t['family'],'method':s['method'],'rep':s['rep'],'threshold':i,'index':j,'slots':z['slots'],'g':z['g'],'p':z['p'],'val':z['val'],'val_pass':bool(base.ok(z,h)),'nfev':s['nfev'],'njev':s['njev'],'seconds':s['logical_seconds']})
        for k,s in r['references'].items():
            assert len(s['fits'])==q['max_slots']
            for i,h in enumerate(q['thresholds']):
                j=base.choose(s['fits'],h);assert j==s['choices'][i];z=s['fits'][j]
                selected.append({'task':t['id'],'family':t['family'],'method':k,'rep':-1,'threshold':i,'index':j,'slots':z['slots'],'p':z['p'],'val':z['val'],'val_pass':bool(base.ok(z,h)),'nfev':0,'njev':0,'seconds':s['seconds']})
    bs=sorted(p.glob('batch_*.json'));done={}
    for b in bs:
        r=load(b);assert r['source']==source() and not set(done)&set(r['files']);done.update(r['files'])
    assert done==files and digest(load(p/'manifest.json'))==digest(ts)
    logical=len(ts)*len(q['replicates'])*len(METHODS)*q['fit_budget']
    physical=len(ts)*len(q['replicates'])*(len(base.common())+len(METHODS)*(q['fit_budget']-len(base.common())))
    f={'source':source(),'config_digest':digest(q),'manifest_digest':digest(ts),'files':files,'batch_hashes':{b.name:sha(b) for b in bs},
      'environment_sha256':sha(p/'environment.json'),'logical_fits':logical,'physical_fits':physical,'linear_fits':len(ts)*len(REFS)*q['max_slots'],
      'selected_digest':digest(selected),'batch_seconds':sum(load(b)['seconds'] for b in bs)}
    if split=='development':
        rates={}
        for i,h in enumerate(q['thresholds']):
            rates[str(i)]={m:float(np.mean([r['val_pass'] for r in selected if r['threshold']==i and r['method']==m])) for m in METHODS+REFS}
        # Prefer original threshold if strongest neural control is between .2 and .8.
        # Otherwise take closest to .5, with ties preferring the original threshold then smaller index.
        controls=[m for m in METHODS if m!='strat_adaptive']
        best={i:max(rates[str(i)][m] for m in controls) for i in range(len(q['thresholds']))}
        i=q['primary_threshold_index']
        if not .2<=best[i]<=.8:i=min(best,key=lambda k:(abs(best[k]-.5),k!=q['primary_threshold_index'],k))
        ctrl=max(controls,key=lambda m:(rates[str(i)][m],m=='template',m=='strat_random'))
        f.update(validation_success=rates,primary_threshold=i,control=ctrl)
    else:
        dev=load(out/'development'/'freeze.json')
        f.update(development_freeze_sha256=sha(out/'development'/'freeze.json'),primary_threshold=dev['primary_threshold'],control=dev['control'])
    compact(p/'selected.json',selected);save_json(p/'freeze.json',f)
    print(json.dumps({k:v for k,v in f.items() if k!='files'},indent=2))

def paired(rows,q,thr,m,b):
    ix={(r['task'],r['method'],r['rep']):r for r in rows if r['threshold']==thr}
    ts=sorted({(r['task'],r['family']) for r in rows})
    gs=[np.array([np.mean([ix[t,m,rep]['confirmed']-ix[t,b,rep]['confirmed'] for rep in q['replicates']]) for t,f in ts if f==fam]) for fam in q['families']]
    point=float(np.mean([g.mean() for g in gs]));rng=np.random.default_rng(q['bootstrap_seed'])
    sim=np.mean([g[rng.integers(len(g),size=(q['bootstrap_replicates'],len(g)))].mean(1) for g in gs],axis=0)
    ci=np.percentile(sim,[2.5,97.5]).tolist()
    return {'difference':point,'ci95':ci,'decision':'PASS' if ci[0]>q['improvement_threshold'] else 'FAIL' if ci[1]<q['improvement_threshold'] else 'UNCERTAIN'}

def evaluate(out):
    q=load(CONFIG);p=out/'holdout';f=load(p/'freeze.json');dev=load(out/'development'/'freeze.json')
    assert not (out/'summary.json').exists()
    assert f['source']==dev['source']==source() and f['config_digest']==digest(q) and f['development_freeze_sha256']==sha(out/'development'/'freeze.json')
    assert f['primary_threshold']==dev['primary_threshold'] and f['control']==dev['control']
    for n,h in {**f['files'],**f['batch_hashes']}.items():assert sha(p/n)==h
    assert sha(p/'environment.json')==f['environment_sha256']
    ts=load(p/'manifest.json');assert digest(ts)==f['manifest_digest']==digest([t for t in tasks(q) if t['split']=='holdout'])
    ix={t['id']:t for t in ts};ss=load(p/'selected.json');assert digest(ss)==f['selected_digest']
    data={t['id']:observed(t,q,True) for t in ts};rows=[]
    for s in ss:
        d=data[s['task']];t=ix[s['task']];h=q['thresholds'][s['threshold']];v=np.array(s['p']);m=s['method']
        if m in REFS:
            a=matrix(m,s['slots'],d['xt'],q)@v;b=matrix(m,s['slots'],d['xo'],q)@v
        else:
            g=base.graph_tuple(s['g']);a=base.predict(v,g,d['xt']);b=base.predict(v,g,d['xo'])
        et=base.error(a,d['yt']);eo=base.error(b,d['yo'])
        good=int(s['val_pass'] and et[0]<=h[0] and et[1]<=h[1])
        rows.append({**{k:v for k,v in s.items() if k not in ('g','p','val')},'val_rmse':s['val'][0],'val_max':s['val'][1],
          'test_rmse':et[0],'test_max':et[1],'outer_rmse':eo[0],'outer_max':eo[1],'confirmed':good,'outer_confirmed':int(good and eo[0]<=h[0] and eo[1]<=h[1])})
    assert len(rows)==len(ts)*(len(METHODS)*len(q['replicates'])+len(REFS))*len(q['thresholds'])
    i=f['primary_threshold'];c=f['control'];summary={'control':c,'primary_threshold':i,'primary':paired(rows,q,i,'strat_adaptive',c),'exploratory':{m:paired(rows,q,i,'strat_adaptive',m) for m in METHODS if m!='strat_adaptive'},
      'development':{k:dev[k] for k in ('validation_success','logical_fits','physical_fits','linear_fits','batch_seconds')},
      'holdout':{k:f[k] for k in ('logical_fits','physical_fits','linear_fits','batch_seconds')},'thresholds':q['thresholds'],'methods':{},'family':{},'optimizer_status':{}}
    for j,h in enumerate(q['thresholds']):
        for m in METHODS+REFS:
            a=[r for r in rows if r['method']==m and r['threshold']==j];passed=[r for r in a if r['confirmed']]
            summary['methods'][f'{j}:{m}']={'n':len(a),'confirmed':len(passed),'outer_confirmed':sum(r['outer_confirmed'] for r in a),
              'median_slots_pass':float(np.median([r['slots'] for r in passed])) if passed else None,'median_rmse':float(np.median([r['test_rmse'] for r in a])),
              'median_nfev':float(np.median([r['nfev'] for r in a])),'median_seconds':float(np.median([r['seconds'] for r in a]))}
    for fam in q['families']:
        summary['family'][fam]={m:sum(r['confirmed'] for r in rows if r['threshold']==i and r['family']==fam and r['method']==m) for m in METHODS+REFS}
    for split in ('development','holdout'):
        counts=Counter()
        for t in load(out/split/'manifest.json'):
            for s in load(out/split/(t['id'].replace(':','_')+'.json'))['searches']:
                counts.update(str(z['status']) for z in s['fits'])
        summary['optimizer_status'][split]=dict(counts)
    with (out/'selected_metrics.csv').open('x',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save_json(out/'summary.json',summary);print(json.dumps(summary,indent=2))
def main():
    a=argparse.ArgumentParser();a.add_argument('action',choices=('fit','seal','evaluate'));a.add_argument('--out',type=Path,required=True);a.add_argument('--split',choices=('development','holdout'));a.add_argument('--start',type=int,default=0);a.add_argument('--count',type=int,default=20);v=a.parse_args()
    if v.action=='fit':freeze(v.out,v.split,v.start,v.count)
    elif v.action=='seal':seal(v.out,v.split)
    else:evaluate(v.out)
if __name__=='__main__':main()
