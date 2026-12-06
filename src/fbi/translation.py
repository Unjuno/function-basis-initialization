"""Bounded nonlinear activation translation; discrete graph enumeration, continuous least squares."""
from __future__ import annotations
import argparse,csv,hashlib,itertools,json,math,time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .benchmark import digest,save_json,environment
ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/translation_v001.json'
ACT=('relu','sin','tanh','gaussian')
def act(k,z):
    if k=='relu':return np.maximum(0,z),(z>0).astype(float)
    if k=='sin':return np.sin(z),np.cos(z)
    if k=='tanh':
        a=np.tanh(z);return a,1-a*a
    a=np.exp(-.5*z*z);return a,-z*a
def arms():
    out=[]
    def add(seq,top):
        out.append({'id':top+':'+ '-'.join(seq),'seq':list(seq),'top':top,'slots':3*len(seq)+2})
    for a in ACT:add((a,),'parallel')
    for pair in itertools.product(ACT,repeat=2):
        for top in ('parallel','chain'):add(pair,top)
    for n in (3,4):
        for a in ACT:
            for top in ('parallel','chain'):add((a,)*n,top)
    return out
def predict(p,arm,x,jac=False):
    seq=arm['seq'];n=len(seq);J=np.zeros((len(x),len(p))) if jac else None
    if arm['top']=='parallel':
        y=p[-2]*x+p[-1]
        for i,k in enumerate(seq):
            w,b,c=p[3*i:3*i+3];a,d=act(k,w*x+b);y=y+c*a
            if jac:J[:,3*i:3*i+3]=np.stack([c*d*x,c*d,a],1)
    else:
        w,b=p[:2];h,d=act(seq[0],w*x+b);D=np.zeros_like(J) if jac else None
        if jac:D[:,0]=d*x;D[:,1]=d
        for i,k in enumerate(seq[1:]):
            k0=2+3*i;w,v,b=p[k0:k0+3];old=h;h,d=act(k,w*x+v*old+b)
            if jac:
                D*= (v*d)[:,None];D[:,k0]=d*x;D[:,k0+1]=d*old;D[:,k0+2]=d
        c=p[-3];y=c*h+p[-2]*x+p[-1]
        if jac:J=c*D;J[:,-3]=h
    if jac:
        J[:,-2]=x;J[:,-1]=1
        return y,J
    return y
def basis(p,arm,x):
    if arm['top']=='parallel':
        h=np.column_stack([act(k,p[3*i]*x+p[3*i+1])[0] for i,k in enumerate(arm['seq'])])
        ids=[3*i+2 for i in range(len(arm['seq']))]
    else:
        pp=p.copy();pp[-3:]=[1,0,0];h=predict(pp,arm,x)[:,None];ids=[len(p)-3]
    return np.column_stack([h,x,np.ones(len(x))]),ids+[len(p)-2,len(p)-1]
def init(arm,seed,d,q):
    rng=np.random.default_rng(seed);n=len(arm['seq']);p=np.zeros(arm['slots'])
    if arm['top']=='parallel':
        for i,k in enumerate(arm['seq']):
            w=rng.uniform(.3,4.)*rng.choice([-1,1]);p[3*i:3*i+2]=w,rng.uniform(-2,2)
    else:
        p[:2]=rng.uniform(.3,4.)*rng.choice([-1,1]),rng.uniform(-2,2)
        for i in range(n-1):p[2+3*i:5+3*i]=rng.uniform(-2,2,3)
    A,ids=basis(p,arm,d['x'])
    p[ids]=np.linalg.lstsq(A,d['y'],rcond=1e-10)[0]
    return np.clip(p,-q['bound']+.001,q['bound']-.001)
def tasks(q):
    out=[]
    for i,f in enumerate(q['families']):
        for j in range(q['variants']):
            identity=[q['root_seed'],i,j];r=np.random.default_rng(np.random.SeedSequence(identity))
            out.append({'id':f'{f}-{j}','family':f,'identity':identity,'scale':float(r.uniform(.8,3.2)),'center':float(r.uniform(-.6,.6)),
                        'phase':float(r.uniform(-1,1)),'mod':float(r.uniform(.8,2.5)),'depth':float(r.uniform(.4,1.5)),'width':float(r.uniform(.35,.9))})
    return out
def target(t,x):
    z=t['scale']*(x-t['center']);f=t['family']
    if f in ACT:return act(f,z)[0]
    if f=='softplus':return np.logaddexp(0,z)
    if f=='windowed':return np.exp(-.5*((x-t['center'])/t['width'])**2)*np.sin(t['scale']*2*x+t['phase'])
    return np.sin(t['scale']*x+t['depth']*np.sin(t['mod']*x)+t['phase'])
def observed(t,q,test=False):
    r=q['domain'];x=-r+2*r*(np.arange(q['n_train'])+.5)/q['n_train']
    rng=np.random.default_rng(np.random.SeedSequence(t['identity']+[991]));xv=np.sort(rng.uniform(-r,r,q['n_val']))
    y=target(t,x);mu=float(y.mean());sd=max(float(y.std()),1e-12)
    d={'x':x,'y':(y-mu)/sd,'xv':xv,'yv':(target(t,xv)-mu)/sd}
    if test:
        xt=-r+2*r*(np.arange(q['n_test'])+.5)/q['n_test'];assert not np.intersect1d(x,xt).size
        xo=np.r_[np.linspace(-q['outer'],-r,257)[:-1],np.linspace(r,q['outer'],257)[1:]]
        d.update(xt=xt,yt=(target(t,xt)-mu)/sd,xo=xo,yo=(target(t,xo)-mu)/sd)
    return d
def errors(y,t):
    e=y-t;return float(np.mean(e*e)),float(np.max(abs(e)))
def fit(arm,d,seed,q):
    p=init(arm,seed,d,q);fit0=errors(predict(p,arm,d['xv']),d['yv'])
    st=time.perf_counter()
    res=least_squares(lambda p:predict(p,arm,d['x'])-d['y'],p,
        jac=lambda p:predict(p,arm,d['x'],True)[1],bounds=(-q['bound'],q['bound']),max_nfev=q['max_nfev'],
        ftol=1e-10,xtol=1e-10,gtol=1e-10,method='trf')
    sec=time.perf_counter()-st;v=errors(predict(res.x,arm,d['xv']),d['yv'])
    if not np.all(np.isfinite(np.r_[p,res.x,fit0,v])):raise FloatingPointError('nonfinite fit')
    return {'seed':seed,'fixed':p.tolist(),'optimized':res.x.tolist(),'fixed_val':list(fit0),'optimized_val':list(v),'nfev':int(res.nfev),'status':int(res.status),'seconds':sec,
            'train_nmse':errors(predict(res.x,arm,d['x']),d['y'])[0]}
def source():
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (CONFIG,Path(__file__))}
def compact(path,value):
    path.write_text(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n')
def freeze(out):
    q=json.loads(CONFIG.read_text());ts=tasks(q);aa=arms();out.mkdir(parents=True,exist_ok=False)
    save_json(out/'config.json',q);save_json(out/'environment.json',environment());save_json(out/'manifest.json',ts);save_json(out/'arms.json',aa)
    records=[];start=time.perf_counter()
    for i,t in enumerate(ts):
        d=observed(t,q);rs=[]
        for a in aa:
            for seed in q['seeds']:
                rs.append({'arm':a['id'],**fit(a,d,seed,q)})
        records.append({'task':t['id'],'fits':rs});print(f'{i+1}/{len(ts)} {t["id"]}',flush=True)
    # Selection fixed before test. Budgeted primary and min validated feasible per source.
    ai={a['id']:a for a in aa};choices={}
    for t in records:
        rs=t['fits'];c={}
        for method in ('fixed','optimized'):
            c[method+'_budget8']=min((i for i,r in enumerate(rs) if ai[r['arm']]['slots']<=q['primary_budget']),key=lambda i:rs[i][method+'_val'][0])
        for pool in (*ACT,'mixed_allowed'):
            ids=[i for i,r in enumerate(rs) if pool=='mixed_allowed' or all(k==pool for k in ai[r['arm']]['seq'])]
            feasible=[i for i in ids if rs[i]['optimized_val'][0]<=q['nmse_threshold'] and rs[i]['optimized_val'][1]<=q['max_error_threshold']]
            c[pool]={'index':min(feasible,key=lambda i:(ai[rs[i]['arm']]['slots'],rs[i]['optimized_val'][0])) if feasible else min(ids,key=lambda i:rs[i]['optimized_val'][0]),'validation_pass':bool(feasible)}
        choices[t['task']]=c
    compact(out/'frozen.json',{'source':source(),'config_digest':digest(q),'arms_digest':digest(aa),'manifest_digest':digest(ts),'records':records,'choices':choices,'seconds':time.perf_counter()-start})
    print('frozen',sum(len(r['fits']) for r in records),'optimizer runs')
def evaluate(out):
    q=json.loads(CONFIG.read_text());ts=tasks(q);aa=arms();ai={a['id']:a for a in aa};fr=json.loads((out/'frozen.json').read_text())
    assert fr['source']==source() and fr['config_digest']==digest(q) and fr['arms_digest']==digest(aa) and fr['manifest_digest']==digest(ts)
    assert digest(json.loads((out/'config.json').read_text()))==digest(q) and digest(json.loads((out/'manifest.json').read_text()))==digest(ts) and digest(json.loads((out/'arms.json').read_text()))==digest(aa)
    if (out/'summary.json').exists():raise FileExistsError('evaluated')
    rows=[];selected=[];deltas=[];family=[]
    for t,rec in zip(ts,fr['records']):
        assert t['id']==rec['task'];d=observed(t,q,True);rr=rec['fits'];c=fr['choices'][t['id']]
        assert len(rr)==len(aa)*len(q['seeds'])==len({(r['arm'],r['seed']) for r in rr})
        for r in rr:
            a=ai[r['arm']]
            for method in ('fixed','optimized'):
                p=np.array(r[method]);e,m=errors(predict(p,a,d['xt']),d['yt']);o,om=errors(predict(p,a,d['xo']),d['yo'])
                rows.append({'task':t['id'],'family':t['family'],'arm':r['arm'],'seed':r['seed'],'method':method,'slots':a['slots'],'validation_nmse':r[method+'_val'][0],'validation_max':r[method+'_val'][1],'test_nmse':e,'test_max':m,'outer_nmse':o,'outer_max':om,'nfev':r['nfev'] if method=='optimized' else 0,'status':r['status'] if method=='optimized' else 'fixed'})
        def item(i,method,pool,valid=None):
            r=rr[i];a=ai[r['arm']];p=np.array(r[method]);e,m=errors(predict(p,a,d['xt']),d['yt']);o,om=errors(predict(p,a,d['xo']),d['yo'])
            if valid is None:valid=r[method+'_val'][0]<=q['nmse_threshold'] and r[method+'_val'][1]<=q['max_error_threshold']
            return {'task':t['id'],'family':t['family'],'pool':pool,'method':method,'arm':a['id'],'seed':r['seed'],'slots':a['slots'],'validation_pass':valid,'test_pass':bool(e<=q['nmse_threshold'] and m<=q['max_error_threshold']),'test_nmse':e,'test_max':m,'outer_nmse':o,'outer_max':om}
        f=item(c['fixed_budget8'],'fixed','budget8');o=item(c['optimized_budget8'],'optimized','budget8');selected.extend([f,o])
        deltas.append(math.log((o['test_nmse']+1e-10)/(f['test_nmse']+1e-10)));family.append(t['family'])
        for pool in (*ACT,'mixed_allowed'):
            v=c[pool];selected.append(item(v['index'],'optimized',pool,v['validation_pass']))
    gs=[np.array(deltas)[np.array(family)==f] for f in q['families']];point=float(-np.expm1(np.mean([g.mean() for g in gs])))
    rng=np.random.default_rng(q['bootstrap_seed']);b=np.mean([g[rng.integers(len(g),size=(q['bootstrap_replicates'],len(g)))].mean(1) for g in gs],axis=0);ci=np.percentile(-np.expm1(b),[2.5,97.5]).tolist()
    primary={'improvement':point,'ci95':ci,'decision':'PASS' if ci[0]>q['improvement_threshold'] else 'FAIL' if ci[1]<q['improvement_threshold'] else 'UNCERTAIN'}
    atlas={}
    for pool in (*ACT,'mixed_allowed'):
        atlas[pool]={}
        for f in q['families']:
            rs=[r for r in selected if r['pool']==pool and r['family']==f];passed=[r for r in rs if r['validation_pass'] and r['test_pass']]
            atlas[pool][f]={'confirmed':len(passed),'n':len(rs),'median_slots_confirmed':float(np.median([r['slots'] for r in passed])) if passed else None,'median_test_nmse':float(np.median([r['test_nmse'] for r in rs])),'median_outer_nmse':float(np.median([r['outer_nmse'] for r in rs]))}
    def write(n,rs):
        with (out/n).open('x',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    write('metrics.csv',rows);write('selected.csv',selected)
    summary={'primary':primary,'functions':len(ts),'arms':len(aa),'optimizer_runs':len(rows)//2,'rows':len(rows),'atlas':atlas,
             'budget8':{m:{'median_nmse':float(np.median([r['test_nmse'] for r in selected if r['pool']=='budget8' and r['method']==m])),'confirmed':sum(r['test_pass'] and r['validation_pass'] for r in selected if r['pool']=='budget8' and r['method']==m)} for m in ('fixed','optimized')},
             'optimizer_status':{str(k):sum(r['status']==k for a in fr['records'] for r in a['fits']) for k in sorted({r['status'] for a in fr['records'] for r in a['fits']})},'seconds':fr['seconds'],'freeze_sha256':hashlib.sha256((out/'frozen.json').read_bytes()).hexdigest()}
    save_json(out/'summary.json',summary);print(json.dumps(summary,indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['freeze','evaluate']);a.add_argument('--out',type=Path,required=True);v=a.parse_args();{'freeze':freeze,'evaluate':evaluate}[v.phase](v.out)
