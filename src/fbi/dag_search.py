"""Budgeted DAG search with paired cold starts, explicit graph slots and frozen validation."""
from __future__ import annotations
import argparse,csv,hashlib,itertools,json,math,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf
from .translation import act, target as old_target
from .benchmark import digest,environment,save_json

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/search_v001.json'
ACT=('relu','sin','tanh','gaussian')
METHODS=('adaptive','random','template')
# A graph is (tuple of (activation index, parent IDs), tuple of output parents).
# ID 0 = input. Output is affine; no hidden node is allowed to be unused.

def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source():
    return {str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),CONFIG,ROOT/'src/fbi/translation.py',ROOT/'src/fbi/benchmark.py')}
def compact(p,v):
    Path(p).write_text(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n')
def graph_tuple(v):return (tuple((int(a),tuple(p)) for a,p in v[0]),tuple(v[1]))
def slots(g):return sum(1+len(p) for _,p in g[0])+len(g[1])+1
def valid(g):
    ns,o=g;n=len(ns)
    if tuple(sorted(set(o)))!=o or any(p<0 or p>n for p in o):return False
    for i,(a,p) in enumerate(ns,1):
        if a not in range(4) or not p or tuple(sorted(set(p)))!=p or any(k<0 or k>=i for k in p):return False
    used=set(o)
    for i in range(n,0,-1):
        if i in used:used.update(ns[i-1][1])
    return all(i in used for i in range(1,n+1))
@lru_cache(maxsize=100000)
def canon(g):
    if not valid(g):return None
    ns,o=g;n=len(ns);best=None
    for order in itertools.permutations(range(1,n+1)):
        remap={0:0,**{old:i for i,old in enumerate(order,1)}}
        if any(remap[p]>=remap[i] for i in order for p in ns[i-1][1]):continue
        q=(tuple((ns[i-1][0],tuple(sorted(remap[p] for p in ns[i-1][1]))) for i in order),tuple(sorted(remap[p] for p in o)))
        if best is None or q<best:best=q
    return best
def allowed(g,q):
    g=canon(g)
    return g if g is not None and len(g[0])<=q['max_nodes'] and slots(g)<=q['max_slots'] else None
def common():
    return [((),()),((),(0,))]+[(((a,(0,)),),(1,)) for a in range(4)]+[(((a,(0,)),),(0,1)) for a in range(4)]
def templates(q):
    pool=set(common())
    for n in (2,3,4):
        seqs=itertools.product(range(4),repeat=2) if n==2 else [(a,)*n for a in range(4)]
        for seq in seqs:
            for bypass in (False,True):
                o0=(0,) if bypass else ()
                for ns,o in [(tuple((a,(0,)) for a in seq),o0+tuple(range(1,n+1))),
                             (tuple((a,(0,) if i==0 else (0,i)) for i,a in enumerate(seq)),o0+(n,))]:
                    g=allowed((ns,o),q)
                    if g is not None:pool.add(g)
    return sorted(pool)
def random_graph(r,q):
    for _ in range(200):
        n=int(r.integers(1,q['max_nodes']+1))
        ns=[]
        for i in range(1,n+1):
            k=int(r.integers(1,i+1));parents=tuple(sorted(map(int,r.choice(i,k,replace=False))))
            ns.append((int(r.integers(4)),parents))
        # Random output set, with unused nodes rejected rather than silently counted.
        o=tuple(i for i in range(n+1) if r.random()<.55)
        g=allowed((tuple(ns),o),q)
        if g is not None:return g
    raise RuntimeError('random grammar failed')
def mutate(g,r,q):
    ns,o=g;n=len(ns);ns=list(ns);o=set(o)
    action=int(r.integers(6))
    if action==0 and n:
        i=int(r.integers(n));a,p=ns[i];ns[i]=((a+int(r.integers(1,4)))%4,p)
    elif action==1 and n<q['max_nodes']:
        k=int(r.integers(1,n+2));p=tuple(sorted(map(int,r.choice(n+1,k,replace=False))))
        ns.append((int(r.integers(4)),p));o.add(n+1)
        # Redirect old output(s) into the new node if selected; preserve all live ancestors.
        for j in p:
            if j in o and r.random()<.5:o.remove(j)
    elif action==2 and n:
        i=int(r.integers(1,n+1));parents=ns[i-1][1]
        def remap(p):
            a=set(p)
            if i in a:a.remove(i);a.update(parents)
            return tuple(sorted(j-int(j>i) for j in a))
        ns=[(a,remap(p)) for j,(a,p) in enumerate(ns,1) if j!=i];o=set(remap(o))
    elif action==3 and n:
        i=int(r.integers(1,n+1));a,p=ns[i-1];p=set(p);j=int(r.integers(i))
        if j in p:
            if len(p)==1:return None
            p.remove(j)
        else:p.add(j)
        ns[i-1]=(a,tuple(sorted(p)))
    elif action==4:
        j=int(r.integers(n+1))
        if j in o:o.remove(j)
        else:o.add(j)
    elif action==5 and n:
        i=int(r.integers(1,n+1));a,p=ns[i-1];p=set(p);j=int(r.integers(i))
        old=int(r.choice(sorted(p)));p.remove(old);p.add(j);ns[i-1]=(a,tuple(sorted(p)))
    else:return None
    return allowed((tuple(ns),tuple(sorted(o))),q)

def predict(p,g,x,jac=False,dx=False):
    ns,o=g;n=len(x);v=[x];idx=0
    D=[np.zeros((n,len(p)))] if jac else None
    X=[np.ones(n)] if dx else None
    for a,parents in ns:
        k=len(parents);w=p[idx:idx+k];z=np.full(n,p[idx+k])
        for c,j in zip(w,parents):z+=c*v[j]
        y,d=act(ACT[a],z)
        if jac:
            b=np.zeros((n,len(p)))
            for l,(c,j) in enumerate(zip(w,parents)):
                b+=c*D[j];b[:,idx+l]=v[j]
            b[:,idx+k]=1.;D.append(b*d[:,None])
        if dx:X.append(d*sum((c*X[j] for c,j in zip(w,parents)),start=np.zeros(n)))
        v.append(y);idx+=k+1
    y=np.full(n,p[-1])
    if jac:J=np.zeros((n,len(p)))
    if dx:yd=np.zeros(n)
    for l,j in enumerate(o):
        c=p[idx+l];y+=c*v[j]
        if jac:J+=c*D[j];J[:,idx+l]=v[j]
        if dx:yd+=c*X[j]
    if jac:J[:,-1]=1.;return y,J
    if dx:return y,yd
    return y

def init(g,x,y,seed,bound):
    rng=np.random.default_rng(seed);p=np.zeros(slots(g));idx=0
    for _,parents in g[0]:
        k=len(parents);p[idx:idx+k]=rng.uniform(.3,4.,k)*rng.choice([-1,1],k)/np.sqrt(k)
        p[idx+k]=rng.uniform(-2,2);idx+=k+1
    # Exactly the same initialization for a graph/task/repetition across methods.
    _,J=predict(p,g,x,jac=True)
    A=J[:,idx:];p[idx:]=np.linalg.lstsq(A,y,rcond=1e-10)[0]
    return np.clip(p,-bound+.001,bound-.001)

def error(y,t):
    e=y-t;return [float(np.sqrt(np.mean(e*e))),float(np.max(abs(e)))]
def target(t,x):
    if t['family']=='gelu':
        z=t['scale']*(x-t['center']);return .5*z*(1+erf(z/np.sqrt(2)))
    return old_target(t,x)
def tasks(q):
    out=[]
    for split,offset,count in [('development',0,q['development_per_family']),('holdout',100,q['holdout_per_family'])]:
        for i,f in enumerate(q['families']):
            for j in range(count):
                identity=[q['root_seed'],i,j+offset];r=np.random.default_rng(np.random.SeedSequence(identity))
                out.append({'id':f'{split}:{f}-{j:02d}','family':f,'split':split,'identity':identity,
                 'scale':float(r.uniform(.8,3.2)),'center':float(r.uniform(-.6,.6)),'phase':float(r.uniform(-1,1)),
                 'mod':float(r.uniform(.8,2.5)),'depth':float(r.uniform(.4,1.5)),'width':float(r.uniform(.35,.9))})
    return out
def observed(t,q,test=False):
    r=q['domain'];x=-r+2*r*(np.arange(q['n_train'])+.5)/q['n_train'];y=target(t,x)
    mu=float(y.mean());sd=max(float(y.std()),1e-12)
    rng=np.random.default_rng(np.random.SeedSequence(t['identity']+[991]))
    xv=np.sort(rng.uniform(-r,r,q['n_validation']))
    d={'x':x,'y':(y-mu)/sd,'xv':xv,'yv':(target(t,xv)-mu)/sd,'mu':mu,'sd':sd}
    if test:
        xt=-r+2*r*(np.arange(q['n_test'])+.5)/q['n_test'];assert not np.intersect1d(x,xt).size
        xo=np.r_[np.linspace(-q['outer'],-r,257)[:-1],np.linspace(r,q['outer'],257)[1:]]
        d.update(xt=xt,yt=(target(t,xt)-mu)/sd,xo=xo,yo=(target(t,xo)-mu)/sd)
    return d
def seed_for(t,rep,g):
    b=json.dumps([t['identity'],rep,g],separators=(',',':')).encode()
    return int.from_bytes(hashlib.sha256(b).digest()[:8],'little')
def fit(g,t,rep,d,q):
    p=init(g,d['x'],d['y'],seed_for(t,rep,g),q['bound']);start=time.perf_counter()
    res=least_squares(lambda z:predict(z,g,d['x'])-d['y'],p,
        jac=lambda z:predict(z,g,d['x'],jac=True)[1],bounds=(-q['bound'],q['bound']),max_nfev=q['max_nfev'],
        ftol=1e-9,xtol=1e-9,gtol=1e-9,method='trf')
    v=error(predict(res.x,g,d['xv']),d['yv']);tr=error(predict(res.x,g,d['x']),d['y'])
    if not np.all(np.isfinite(np.r_[p,res.x,v,tr])):raise FloatingPointError('nonfinite fit')
    return {'g':g,'p':res.x.tolist(),'slots':slots(g),'val':v,'train':tr,'nfev':int(res.nfev),'njev':int(res.njev or 0),'status':int(res.status),'seconds':time.perf_counter()-start}
def ok(r,thr):return r['val'][0]<=thr[0] and r['val'][1]<=thr[1]
def risk(r,thr):return max(r['val'][0]/thr[0],r['val'][1]/thr[1])
def choose(rs,thr):
    f=[i for i,r in enumerate(rs) if ok(r,thr)]
    return min(f,key=lambda i:(rs[i]['slots'],risk(rs[i],thr),i)) if f else min(range(len(rs)),key=lambda i:(risk(rs[i],thr),rs[i]['slots'],i))
def template_order(r,q):
    pool=set(templates(q))-set(common());groups={}
    for g in sorted(pool):groups.setdefault((len(g[0]),0 in g[1]),[]).append(g)
    for xs in groups.values():r.shuffle(xs)
    order=[]
    while any(groups.values()):
        keys=list(groups);r.shuffle(keys)
        for k in keys:
            if groups[k]:order.append(groups[k].pop())
    return order
def run_search(t,rep,method,d,q,shared):
    r=np.random.default_rng(np.random.SeedSequence(t['identity']+[rep,{'adaptive':3,'random':5,'template':7}[method]]))
    rs=[dict(z) for z in shared];seen={graph_tuple(z['g']) for z in rs};thr=q['thresholds'][q['primary_threshold_index']]
    queue=template_order(r,q) if method=='template' else []
    start=time.perf_counter()
    while len(rs)<q['fit_budget']:
        g=None;parent=None
        if method=='template':
            g=queue.pop(0)
        elif method=='adaptive':
            # Beam balances accuracy and complexity. Every fifth extra proposal explores globally.
            parents=sorted(range(len(rs)),key=lambda i:(risk(rs[i],thr)*(1+.10*rs[i]['slots']),rs[i]['slots'],i))[:4]
            parents=sorted(set(parents+[choose(rs,thr),min(range(len(rs)),key=lambda i:risk(rs[i],thr))]))
            if (len(rs)-len(shared))%5!=4:
                for _ in range(60):
                    j=int(r.choice(parents));c=mutate(graph_tuple(rs[j]['g']),r,q)
                    if c is not None and c not in seen:g=c;parent=j;break
        if g is None:
            for _ in range(2000):
                c=random_graph(r,q)
                if c not in seen:g=c;break
        if g is None or g in seen:raise RuntimeError('candidate generation exhausted')
        seen.add(g);z=fit(g,t,rep,d,q);z['parent']=parent;rs.append(z)
    assert len(rs)==len(seen)==q['fit_budget']
    # Shared starts are reused physically, but charged separately to each method.
    return {'method':method,'rep':rep,'fits':rs,'choices':[choose(rs,thr) for thr in q['thresholds']],
        'logical_seconds':float(sum(z['seconds'] for z in rs))+max(0.,time.perf_counter()-start-sum(z['seconds'] for z in rs[len(shared):])),
        'nfev':sum(z['nfev'] for z in rs),'njev':sum(z['njev'] for z in rs)}
def one_task(args):
    t,q=args;d=observed(t,q);recs=[]
    for rep in q['replicates']:
        shared=[fit(g,t,rep,d,q) for g in common()]
        for z in shared:z['parent']=None
        for m in METHODS:recs.append(run_search(t,rep,m,d,q,shared))
    return {'task':t['id'],'searches':recs}
def freeze(out,split,start,count):
    q=load(CONFIG);ts=[t for t in tasks(q) if t['split']==split];phase=out/split;phase.mkdir(parents=True,exist_ok=True)
    if (phase/'freeze.json').exists():raise FileExistsError('phase frozen')
    if split=='holdout':
        dev=load(out/'development'/'freeze.json')
        assert dev['source']==source() and dev['config_digest']==digest(q) and dev['manifest_digest']==digest([t for t in tasks(q) if t['split']=='development'])
    meta=phase/'manifest.json'
    if meta.exists():
        assert digest(load(meta))==digest(ts) and digest(load(phase/'config.json'))==digest(q)
    else:
        save_json(meta,ts);save_json(phase/'config.json',q);save_json(phase/'environment.json',environment())
    ss=ts[start:start+count];paths=[phase/(t['id'].replace(':','_')+'.json') for t in ss]
    if not ss or any(p.exists() for p in paths):raise FileExistsError('empty or previously executed batch')
    st=time.perf_counter()
    with ProcessPoolExecutor(max_workers=q['workers']) as ex:
        for t,p,r in zip(ss,paths,ex.map(one_task,[(t,q) for t in ss])):
            assert r['task']==t['id'];compact(p,r);print(t['id'],flush=True)
    seconds=time.perf_counter()-st
    save_json(phase/f'batch_{start:03d}.json',{'start':start,'count':len(ss),'seconds':seconds,'source':source(),'task_sha256':{p.name:sha(p) for p in paths}})
    print(split,'batch',start,len(ss),'seconds',seconds)
def seal(out,split):
    q=load(CONFIG);ts=[t for t in tasks(q) if t['split']==split];phase=out/split;files={};selected=[];tot=0
    if (phase/'freeze.json').exists():raise FileExistsError('phase frozen')
    for t in ts:
        p=phase/(t['id'].replace(':','_')+'.json');r=load(p);assert r['task']==t['id']
        files[p.name]=sha(p)
        assert {(s['method'],s['rep']) for s in r['searches']}=={(m,k) for m in METHODS for k in q['replicates']}
        for s in r['searches']:
            rs=s['fits'];assert len(rs)==q['fit_budget']==len({graph_tuple(z['g']) for z in rs})
            assert all(canon(graph_tuple(z['g']))==graph_tuple(z['g']) and z['slots']==slots(graph_tuple(z['g']))<=q['max_slots'] and len(z['p'])==z['slots'] for z in rs)
            for i,thr in enumerate(q['thresholds']):
                j=choose(rs,thr);assert s['choices'][i]==j
                z=rs[j];selected.append({'task':t['id'],'family':t['family'],'rep':s['rep'],'method':s['method'],'threshold':i,'index':j,'slots':z['slots'],'val_pass':bool(ok(z,thr)),'val':z['val'],'g':z['g'],'p':z['p'],'nfev':s['nfev'],'njev':s['njev'],'logical_seconds':s['logical_seconds']})
            tot+=len(rs)
    assert digest(load(phase/'manifest.json'))==digest(ts) and digest(load(phase/'config.json'))==digest(q)
    bs=sorted(phase.glob('batch_*.json'))
    done={}
    for b in bs:
        r=load(b);assert r['source']==source() and not (set(done)&set(r['task_sha256']))
        done.update(r['task_sha256'])
    assert done==files
    f={'batch_seconds':sum(load(b)['seconds'] for b in bs),'batch_hashes':{b.name:sha(b) for b in bs},'environment_sha256':sha(phase/'environment.json'),'source':source(),'config_digest':digest(q),'manifest_digest':digest(ts),'files':files,'logical_fits':tot,'physical_fits':len(ts)*len(q['replicates'])*(len(common())+len(METHODS)*(q['fit_budget']-len(common()))),'selected_digest':digest(selected)}
    if split=='development':
        primary=[r for r in selected if r['threshold']==q['primary_threshold_index']]
        scores={m:float(np.mean([r['val_pass'] for r in primary if r['method']==m])) for m in METHODS}
        f['control']=max(('template','random'),key=lambda m:(scores[m],m=='template'));f['validation_success']=scores
        # Matched unary bypass ablation: common 4+4, no graph selection leakage.
        unary=[]
        for t in ts:
            r=load(phase/(t['id'].replace(':','_')+'.json'))
            for s in r['searches']:
                if s['method']!='template':continue
                for bypass in (False,True):
                    pool=s['fits'][6:10] if bypass else s['fits'][2:6];i=choose(pool,q['thresholds'][1])
                    unary.append({'task':t['id'],'rep':s['rep'],'bypass':bypass,'pass':bool(ok(pool[i],q['thresholds'][1])),'rmse':pool[i]['val'][0]})
        f['unary_ablation']={str(b):{'n':sum(r['bypass']==b for r in unary),'val_success':float(np.mean([r['pass'] for r in unary if r['bypass']==b])),'median_rmse':float(np.median([r['rmse'] for r in unary if r['bypass']==b]))} for b in (False,True)}
        compact(phase/'unary_ablation.json',unary)
    else:f['development_freeze_sha256']=sha(out/'development'/'freeze.json');f['control']=load(out/'development'/'freeze.json')['control']
    compact(phase/'selected.json',selected);save_json(phase/'freeze.json',f);print(json.dumps({k:v for k,v in f.items() if k!='files'},indent=2))
def evaluate(out):
    q=load(CONFIG);phase=out/'holdout';f=load(phase/'freeze.json');dev=load(out/'development'/'freeze.json')
    if (out/'summary.json').exists():raise FileExistsError('evaluated')
    assert f['source']==dev['source']==source() and f['config_digest']==digest(q) and f['development_freeze_sha256']==sha(out/'development'/'freeze.json')
    ts=[t for t in tasks(q) if t['split']=='holdout'];assert f['manifest_digest']==digest(ts)
    for n,h in {**f['files'],**f['batch_hashes']}.items():assert sha(phase/n)==h
    assert sha(phase/'environment.json')==f['environment_sha256']
    assert digest(load(phase/'manifest.json'))==f['manifest_digest']
    ss=load(phase/'selected.json');assert digest(ss)==f['selected_digest']
    ix={t['id']:t for t in ts};rows=[]
    for s in ss:
        t=ix[s['task']];d=observed(t,q,True);g=graph_tuple(s['g']);p=np.array(s['p']);thr=q['thresholds'][s['threshold']]
        a=error(predict(p,g,d['xt']),d['yt']);b=error(predict(p,g,d['xo']),d['yo'])
        # Derivative diagnostic against centered finite difference of analytic target.
        x=d['xt'];keep=np.abs(x-t['center'])>.002 if t['family']=='relu' else np.ones(len(x),bool)
        yd=predict(p,g,x,dx=True)[1];td=(target(t,x+1e-5)-target(t,x-1e-5))/(2e-5*d['sd'])
        rows.append({**{k:v for k,v in s.items() if k not in ('g','p','val')},'val_rmse':s['val'][0],'val_max':s['val'][1],
                     'test_rmse':a[0],'test_max':a[1],'outer_rmse':b[0],'outer_max':b[1],
                     'confirmed':int(s['val_pass'] and a[0]<=thr[0] and a[1]<=thr[1]),'outer_confirmed':int(s['val_pass'] and a[0]<=thr[0] and a[1]<=thr[1] and b[0]<=thr[0] and b[1]<=thr[1]),
                     'derivative_rmse':float(np.sqrt(np.mean((yd[keep]-td[keep])**2)))})
    n=len(ts)*len(q['replicates'])*len(METHODS)*len(q['thresholds']);assert len(rows)==n
    primary=[r for r in rows if r['threshold']==q['primary_threshold_index']];base=f['control']
    lookup={(r['task'],r['method'],r['rep']):r for r in primary};assert len(lookup)==len(primary)
    gs=[]
    for fam in q['families']:
        gs.append(np.array([np.mean([lookup[t['id'],'adaptive',rep]['confirmed']-lookup[t['id'],base,rep]['confirmed'] for rep in q['replicates']]) for t in ts if t['family']==fam]))
    point=float(np.mean([g.mean() for g in gs]));r=np.random.default_rng(q['bootstrap_seed'])
    bs=np.mean([g[r.integers(len(g),size=(q['bootstrap_replicates'],len(g)))].mean(1) for g in gs],axis=0)
    ci=np.percentile(bs,[2.5,97.5]).tolist()
    summary={'control':base,'primary':{'difference':point,'ci95':ci,'decision':'PASS' if ci[0]>q['improvement_threshold'] else 'FAIL' if ci[1]<q['improvement_threshold'] else 'UNCERTAIN'},
      'development':{'validation_success':dev['validation_success'],'unary_ablation':dev['unary_ablation'],'logical_fits':dev['logical_fits'],'physical_fits':dev['physical_fits']},
      'holdout':{'functions':len(ts),'logical_fits':f['logical_fits'],'physical_fits':f['physical_fits']},'thresholds':q['thresholds'],'methods':{},'family':{},'optimizer_status':{}}
    for i,thr in enumerate(q['thresholds']):
        for m in METHODS:
            z=[a for a in rows if a['method']==m and a['threshold']==i];passed=[a for a in z if a['confirmed']]
            summary['methods'][f'{i}:{m}']={'confirmed':sum(a['confirmed'] for a in z),'n':len(z),'outer_confirmed':sum(a['outer_confirmed'] for a in z),'median_slots_confirmed':float(np.median([a['slots'] for a in passed])) if passed else None,'median_rmse':float(np.median([a['test_rmse'] for a in z])),'median_derivative_rmse':float(np.median([a['derivative_rmse'] for a in z])),'median_nfev':float(np.median([a['nfev'] for a in z])),'median_logical_seconds':float(np.median([a['logical_seconds'] for a in z]))}
    for fam in q['families']:
        summary['family'][fam]={m:sum(r['confirmed'] for r in primary if r['family']==fam and r['method']==m) for m in METHODS}
    both=[(lookup[t['id'],'adaptive',rep],lookup[t['id'],base,rep]) for t in ts for rep in q['replicates'] if lookup[t['id'],'adaptive',rep]['confirmed'] and lookup[t['id'],base,rep]['confirmed']]
    summary['paired_size_on_both_pass']={'n':len(both),'median_delta_slots':float(np.median([a['slots']-b['slots'] for a,b in both])) if both else None,'adaptive_smaller':sum(a['slots']<b['slots'] for a,b in both),'adaptive_larger':sum(a['slots']>b['slots'] for a,b in both)}
    for split in ('development','holdout'):
        counts=Counter()
        for t in [z for z in tasks(q) if z['split']==split]:
            for s in load(out/split/(t['id'].replace(':','_')+'.json'))['searches']:
                counts.update(str(z['status']) for z in s['fits'])
        summary['optimizer_status'][split]=dict(counts)
    with (out/'selected_metrics.csv').open('x',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save_json(out/'summary.json',summary);print(json.dumps(summary,indent=2))
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('fit','seal','evaluate'));p.add_argument('--out',type=Path,required=True);p.add_argument('--split',choices=('development','holdout'));p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=10);a=p.parse_args()
    if a.action=='fit':freeze(a.out,a.split,a.start,a.count)
    elif a.action=='seal':seal(a.out,a.split)
    else:evaluate(a.out)
if __name__=='__main__':main()
