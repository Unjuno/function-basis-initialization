"""Frozen successful-graph library transfer, matched rewiring and product controls."""
from __future__ import annotations
import argparse,csv,hashlib,itertools,json,math,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from . import dag_search as b
from . import search_v002 as s
from .translation import act
from .benchmark import digest,save_json,environment
ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/transfer_v001.json'
CANDIDATES=ROOT/'results/search_v002/gated_successes.json'
ACT=b.ACT
METHODS=('original','activation_control','wire_control')
PRODUCTS=('product','additive')
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def compact(p,v):b.compact(p,v)
def source():
    ps=(CONFIG,Path(__file__),CANDIDATES,ROOT/'src/fbi/dag_search.py',ROOT/'src/fbi/search_v002.py',ROOT/'src/fbi/translation.py',ROOT/'src/fbi/benchmark.py')
    return {str(p.relative_to(ROOT)):sha(p) for p in ps}
def degrees(g):
    return tuple(sum(i in p for a,p in g[0])+int(i in g[1]) for i in range(len(g[0])+1))
def controls(g):
    ns,o=g;acts=tuple(a for a,p in ns);n=len(ns)
    # Keep raw topological node ordering for paired weight draws; canonical keys only for comparison.
    a={h for ac in set(itertools.permutations(acts)) if (h:=(tuple((k,p) for k,(_,p) in zip(ac,ns)),o)) and b.canon(h)!=g}
    w=set()
    for ps in itertools.product(*(list(itertools.combinations(range(j),len(p))) for j,(_,p) in enumerate(ns,1))):
        for oo in itertools.combinations(range(n+1),len(o)):
            if (0 in oo)!=(0 in o):continue
            h=(tuple(zip(acts,ps)),oo);c=b.canon(h)
            if c is not None and c!=g and degrees(h)==degrees(g):w.add(h)
    return sorted(a),sorted(w)
def library(q):
    raw=load(CANDIDATES);assert len(raw)==13
    gs=[b.graph_tuple(z['graph']) for z in raw];assert len(set(gs))==13 and all(b.canon(g)==g for g in gs)
    rng=np.random.default_rng(q['control_seed']);out=[]
    for i,(z,g) in enumerate(zip(raw,gs)):
        aa,ww=controls(g)
        assert aa
        # Sample uniformly over canonical distinct alternatives, then lexicographic raw representative.
        # Exclude every successful original if possible, not just the paired graph.
        def pick(xs):
            c={}
            for h in xs:
                k=b.canon(h)
                if k not in c:c[k]=h
            cc=sorted(c);filtered=[k for k in cc if k not in gs]
            if filtered:cc=filtered
            if not cc:return None
            return c[cc[int(rng.integers(len(cc)))]]
        a=pick(aa);w=pick(ww)
        out.append({'id':i,'source_task':z['task'],'source_method':z['method'],'source_rep':z['rep'],
            'original':g,'activation_control':a,'wire_control':w,'slots':b.slots(g),'activation_alternatives':len({b.canon(h) for h in aa}),'wire_alternatives':len({b.canon(h) for h in ww})})
    assert sum(z['wire_control'] is not None for z in out)==7
    for z in out:
        g=z['original'];a=z['activation_control'];w=z['wire_control']
        assert b.slots(g)==b.slots(a) and b.valid(a)
        assert tuple(p for _,p in g[0])==tuple(p for _,p in a[0]) and g[1]==a[1]
        assert sorted(k for k,_ in g[0])==sorted(k for k,_ in a[0]) and b.canon(a)!=g
        if w:
            assert b.slots(w)==b.slots(g) and b.valid(w) and degrees(g)==degrees(w)
            assert tuple((k,len(p)) for k,p in g[0])==tuple((k,len(p)) for k,p in w[0])
            assert len(g[1])==len(w[1]) and (0 in g[1])==(0 in w[1]) and b.canon(w)!=g
    return out

def tasks(q):
    ts=[]
    for i,f in enumerate(q['families']):
        for j in range(q['counts'][f]):
            identity=[q['root_seed'],i,j];r=np.random.default_rng(np.random.SeedSequence(identity))
            t={'id':f'{f}-{j:02d}','family':f,'identity':identity,'scale':float(r.uniform(.8,3.2)),
                'center':float(r.uniform(-.6,.6)),'phase':float(r.uniform(-1,1)),'mod':float(r.uniform(.8,2.5)),
                'depth':float(r.uniform(.4,1.5)),'width':float(r.uniform(.35,.9))}
            r=np.random.default_rng(np.random.SeedSequence(identity+[449]))
            t.update(mod2=float(r.uniform(.8,2.8)),depth2=float(r.uniform(.35,1.3)),phase2=float(r.uniform(-1,1)),gate=float(r.uniform(2.,6.)))
            ts.append(t)
    return ts

def seed(t,rep,pair,kind=0):
    return int.from_bytes(hashlib.sha256(json.dumps([t['identity'],rep,pair,kind]).encode()).digest()[:8],'little')
def optimize(p,fn,d,q):
    start=time.perf_counter()
    r=least_squares(lambda v:fn(v,d['x'])-d['y'],p,
        jac=lambda v:fn(v,d['x'],True)[1],bounds=(-q['bound'],q['bound']),method='trf',max_nfev=q['max_nfev'],ftol=1e-9,xtol=1e-9,gtol=1e-9)
    v=b.error(fn(r.x,d['xv']),d['yv']);tr=b.error(fn(r.x,d['x']),d['y'])
    if not np.all(np.isfinite(np.r_[p,r.x,v,tr])):raise FloatingPointError('nonfinite')
    return {'p':r.x.tolist(),'val':v,'train':tr,'nfev':int(r.nfev),'njev':int(r.njev or 0),'status':int(r.status),'seconds':time.perf_counter()-start}
def fit_graph(g,t,rep,i,d,q):
    p=b.init(g,d['x'],d['y'],seed(t,rep,i),q['bound'])
    z=optimize(p,lambda p,x,jac=False:b.predict(p,g,x,jac),d,q);z['slots']=b.slots(g)
    return z
def pair_predict(p,pair,mode,x,jac=False):
    a,da=act(ACT[pair[0]],p[0]*x+p[1]);v,dv=act(ACT[pair[1]],p[2]*x+p[3])
    if mode=='product':
        y=p[4]*a*v+p[5]*x+p[6]
        if jac:J=np.column_stack((p[4]*v*da*x,p[4]*v*da,p[4]*a*dv*x,p[4]*a*dv,a*v,x,np.ones(len(x))))
    elif mode=='additive':
        y=p[4]*a+p[5]*v+p[6]
        if jac:J=np.column_stack((p[4]*da*x,p[4]*da,p[5]*dv*x,p[5]*dv,a,v,np.ones(len(x))))
    else:raise ValueError(mode)
    return (y,J) if jac else y
def square_expansion(p,pair,x):
    # Four hidden nodes; fixed ±1 connections and linked output coefficients.
    a=act(ACT[pair[0]],p[0]*x+p[1])[0];v=act(ACT[pair[1]],p[2]*x+p[3])[0]
    return .25*p[4]*((a+v)**2-(a-v)**2)+p[5]*x+p[6]
def fit_pair(pair,mode,t,rep,i,d,q):
    rng=np.random.default_rng(seed(t,rep,i,1));p=np.zeros(7)
    for j in (0,2):p[j]=rng.uniform(.3,4)*rng.choice([-1,1]);p[j+1]=rng.uniform(-2,2)
    _,J=pair_predict(p,pair,mode,d['x'],True)
    p[4:]=np.linalg.lstsq(J[:,4:],d['y'],rcond=1e-10)[0];p=np.clip(p,-q['bound']+.001,q['bound']-.001)
    z=optimize(p,lambda p,x,jac=False:pair_predict(p,pair,mode,x,jac),d,q);z['slots']=7
    return z

def selections(records,lib,q):
    thr=q['threshold'];out={}
    # Library-level selection: choose the smallest validation-feasible model, then risk.
    for mode in METHODS:
        pool=[i for i,z in enumerate(records) if z['mode']==mode]
        out[mode]=pool[b.choose([records[i] for i in pool],thr)]
    eligible={z['id'] for z in lib if z['wire_control'] is not None}
    pool=[i for i,z in enumerate(records) if z['mode']=='original' and z['id'] in eligible]
    out['original_wire_subset']=pool[b.choose([records[i] for i in pool],thr)]
    for mode in PRODUCTS:
        pool=[i for i,z in enumerate(records) if z['mode']==mode]
        out[mode]=pool[b.choose([records[i] for i in pool],thr)]
    # Each graph independently receives the same three starts for paired per-graph analysis.
    per={}
    for mode in METHODS+PRODUCTS:
        for i in sorted({z['id'] for z in records if z['mode']==mode}):
            pool=[j for j,z in enumerate(records) if z['mode']==mode and z['id']==i]
            assert len(pool)==len(q['replicates'])
            per[mode+':'+str(i)]=pool[b.choose([records[j] for j in pool],thr)]
    return out,per
def one_task(args):
    t,q,lib=args;d=s.observed(t,q);rs=[]
    for z in lib:
        i=z['id']
        for rep in q['replicates']:
            for mode in METHODS:
                if z[mode] is None:continue
                g=b.graph_tuple(z[mode]);r=fit_graph(g,t,rep,i,d,q)
                rs.append({'mode':mode,'id':i,'rep':rep,**r})
    for i,pair in enumerate(itertools.combinations_with_replacement(range(4),2)):
        for rep in q['replicates']:
            for mode in PRODUCTS:
                rs.append({'mode':mode,'id':i,'rep':rep,**fit_pair(pair,mode,t,rep,i,d,q)})
    c,p=selections(rs,lib,q)
    return {'task':t['id'],'fits':rs,'library_choices':c,'per_graph_choices':p}
def freeze(out,start,count):
    q=load(CONFIG);lib=library(q);ts=tasks(q);out.mkdir(parents=True,exist_ok=True)
    if (out/'freeze.json').exists():raise FileExistsError('frozen')
    if (out/'config.json').exists():
        assert digest(load(out/'config.json'))==digest(q) and digest(load(out/'library.json'))==digest(lib) and digest(load(out/'manifest.json'))==digest(ts)
    else:
        save_json(out/'config.json',q);save_json(out/'library.json',lib);save_json(out/'manifest.json',ts);save_json(out/'environment.json',environment())
    batch=ts[start:start+count];files=[out/(t['id']+'.json') for t in batch]
    if not batch or any(p.exists() for p in files):raise FileExistsError('batch')
    st=time.perf_counter()
    with ProcessPoolExecutor(max_workers=q['workers']) as ex:
        for t,p,r in zip(batch,files,ex.map(one_task,[(t,q,lib) for t in batch])):
            assert t['id']==r['task'];compact(p,r);print(t['id'],flush=True)
    sec=time.perf_counter()-st
    save_json(out/f'batch_{start:03d}.json',{'source':source(),'start':start,'count':len(batch),'seconds':sec,'files':{p.name:sha(p) for p in files}})
    print('batch',start,len(batch),sec)

def seal(out):
    q=load(CONFIG);lib=library(q);ts=tasks(q);files={};selected=[];n=0
    assert not (out/'freeze.json').exists()
    for t in ts:
        p=out/(t['id']+'.json');r=load(p);files[p.name]=sha(p);assert r['task']==t['id']
        rs=r['fits'];keys={(z['mode'],z['id'],z['rep']) for z in rs}
        expected={(m,z['id'],rep) for z in lib for m in METHODS if z[m] is not None for rep in q['replicates']}|{(m,i,rep) for m in PRODUCTS for i in range(10) for rep in q['replicates']}
        assert len(keys)==len(rs)==len(expected) and keys==expected
        for z in rs:
            assert len(z['p'])==z['slots'] and np.all(np.isfinite(z['p'])) and max(abs(v) for v in z['p'])<=q['bound']+1e-10
            if z['mode'] in METHODS:assert z['slots']==lib[z['id']]['slots']
            else:assert z['slots']==7
        c,per=selections(rs,lib,q);assert c==r['library_choices'] and per==r['per_graph_choices']
        for kind,cs in [('library',c),('per_graph',per)]:
            for label,i in cs.items():
                z=rs[i]
                selected.append({'task':t['id'],'family':t['family'],'kind':kind,'label':label,'index':i,'validation_pass':bool(b.ok(z,q['threshold'])),**z})
        n+=len(rs)
    bs=sorted(out.glob('batch_*.json'));done={}
    for p in bs:
        r=load(p);assert r['source']==source() and not set(done)&set(r['files']);done.update(r['files'])
    assert done==files and digest(load(out/'manifest.json'))==digest(ts) and digest(load(out/'library.json'))==digest(lib) and digest(load(out/'config.json'))==digest(q)
    compact(out/'selected.json',selected)
    f={'source':source(),'config_digest':digest(q),'manifest_digest':digest(ts),'library_digest':digest(lib),
        'files':files,'selected_digest':digest(selected),'selected_count':len(selected),'fits':n,
        'batch_hashes':{p.name:sha(p) for p in bs},'environment_sha256':sha(out/'environment.json'),'seconds':sum(load(p)['seconds'] for p in bs)}
    save_json(out/'freeze.json',f);print(json.dumps({k:v for k,v in f.items() if k!='files'},indent=2))

def pred(z,lib,x):
    m=z['mode'];i=z['id'];p=np.array(z['p'])
    if m in METHODS:return b.predict(p,b.graph_tuple(lib[i][m]),x)
    pair=list(itertools.combinations_with_replacement(range(4),2))[i]
    return pair_predict(p,pair,m,x)
def contrast(rows,labels,families,q):
    a,c=labels;by={(r['task'],r['label']):r for r in rows if r['kind']=='library'}
    gs=[]
    for fam in families:
        ts=sorted({r['task'] for r in rows if r['family']==fam})
        gs.append(np.array([by[t,a]['confirmed']-by[t,c]['confirmed'] for t in ts]))
    point=float(np.mean([g.mean() for g in gs]));rng=np.random.default_rng(q['bootstrap_seed'])
    draws=np.mean([g[rng.integers(len(g),size=(q['bootstrap_replicates'],len(g)))].mean(1) for g in gs],axis=0)
    ci=np.percentile(draws,[2.5,97.5]).tolist()
    return {'difference':point,'ci95':ci,'decision':'PASS' if ci[0]>q['improvement_threshold'] else 'FAIL' if ci[1]<q['improvement_threshold'] else 'UNCERTAIN'}
def evaluate(out):
    q=load(CONFIG);lib=library(q);ts=tasks(q);f=load(out/'freeze.json')
    assert not (out/'summary.json').exists()
    assert f['source']==source() and f['config_digest']==digest(q) and f['manifest_digest']==digest(ts) and f['library_digest']==digest(lib)
    assert digest(load(out/'config.json'))==digest(q) and digest(load(out/'manifest.json'))==digest(ts) and digest(load(out/'library.json'))==digest(lib)
    for n,h in {**f['files'],**f['batch_hashes']}.items():assert sha(out/n)==h
    assert sha(out/'environment.json')==f['environment_sha256']
    sel=load(out/'selected.json');assert digest(sel)==f['selected_digest']
    ds={t['id']:s.observed(t,q,True) for t in ts};rows=[];thr=q['threshold']
    for z in sel:
        d=ds[z['task']];e=b.error(pred(z,lib,d['xt']),d['yt']);o=b.error(pred(z,lib,d['xo']),d['yo'])
        good=int(z['validation_pass'] and all(a<=c for a,c in zip(e,thr)))
        rows.append({**{k:v for k,v in z.items() if k not in ('p','val','train')},'val_rmse':z['val'][0],'val_max':z['val'][1],
              'test_rmse':e[0],'test_max':e[1],'outer_rmse':o[0],'outer_max':o[1],'confirmed':good,'outer_confirmed':int(good and all(a<=c for a,c in zip(o,thr)))})
    assert len(rows)==f['selected_count']==5900
    lr=[r for r in rows if r['kind']=='library'];labels=sorted({r['label'] for r in lr})
    primary=contrast(rows,('original','activation_control'),['gated'],q)
    su={'primary':primary,'primary_families':['gated'],'fits':f['fits'],'selected':len(rows),'functions':len(ts),'library':{},
      'wire_secondary':contrast(rows,('original_wire_subset','wire_control'),['gated'],q),
      'product_secondary':contrast(rows,('product','additive'),['gated','windowed'],q),
      'family':{},'per_graph':{},'optimizer_status':{},'fit_seconds':f['seconds']}
    for fam in q['families']:
        su['family'][fam]={}
        for m in labels:
            rr=[r for r in lr if r['family']==fam and r['label']==m]
            passed=[r for r in rr if r['confirmed']]
            su['family'][fam][m]={'n':len(rr),'confirmed':len(passed),'outer_confirmed':sum(r['outer_confirmed'] for r in rr),
                'median_rmse':float(np.median([r['test_rmse'] for r in rr])),'median_slots_pass':float(np.median([r['slots'] for r in passed])) if passed else None}
    for m in labels:
        rr=[r for r in lr if r['label']==m];su['library'][m]={'n':len(rr),'confirmed':sum(r['confirmed'] for r in rr),'outer_confirmed':sum(r['outer_confirmed'] for r in rr)}
    for z in lib:
        i=z['id'];su['per_graph'][str(i)]={}
        for m in METHODS:
            if z[m] is None:continue
            rr=[r for r in rows if r['kind']=='per_graph' and r['label']==m+':'+str(i) and r['family']=='gated']
            su['per_graph'][str(i)][m]={'n':len(rr),'confirmed':sum(r['confirmed'] for r in rr),'outer_confirmed':sum(r['outer_confirmed'] for r in rr),'median_rmse':float(np.median([r['test_rmse'] for r in rr]))}
    counts=Counter();times={}
    for t in ts:
        rs=load(out/(t['id']+'.json'))['fits'];counts.update(str(r['status']) for r in rs)
        for m in METHODS+PRODUCTS:
            z=[r for r in rs if r['mode']==m]
            times.setdefault(m,[]).append(sum(r['seconds'] for r in z))
    su['optimizer_status']=dict(counts);su['median_fit_seconds_per_task']={m:float(np.median(v)) for m,v in times.items()}
    with (out/'selected_metrics.csv').open('x',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save_json(out/'summary.json',su);print(json.dumps(su,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('fit','seal','evaluate'));p.add_argument('--out',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--count',type=int,default=20);a=p.parse_args()
    if a.action=='fit':freeze(a.out,a.start,a.count)
    elif a.action=='seal':seal(a.out)
    else:evaluate(a.out)
