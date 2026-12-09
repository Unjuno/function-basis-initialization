"""Audit all frozen fits without importing fitters/evaluation implementation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,gzip,hashlib,csv
from pathlib import Path
import numpy as np
from scipy.stats import binom
from scipy.optimize import brentq
R=Path(__file__).resolve().parent; Q=R/'results'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rnd(t,part):
    seed=int.from_bytes(hashlib.sha256(json.dumps([t['identity'],part],separators=(',',':')).encode()).digest()[:8],'little')
    return np.random.default_rng(seed)
def predict(p,x):
    p=np.asarray(p);v=np.sin(p[0]*x+p[1]);idx=2
    while idx<len(p)-3:
        v=np.sin(p[idx]*x+p[idx+1]+p[idx+2]*v);idx+=3
    return p[-3]*v+p[-2]*x+p[-1]
def truth(t,x):
    z=np.sin(t['m2']*x+t['q2']);z=np.sin(t['m']*x+t['q']+t['d2']*z);z=np.sin(t['w']*x+t['p']+t['d']*z)+t['l']*x
    if t['condition']=='perturbed':z=z+.012*np.sin(8.5*x+t['extra_phase'])
    return z
def errs(a,b):
    e=a-b;return np.array([np.linalg.norm(e)/np.sqrt(len(e)),np.max(np.abs(e))])
def risk(e):return np.max(e/np.array([.01,.05]))
def cp(k,n):
    return 1. if k==n else brentq(lambda p:binom.cdf(k,n,p)-.025,0,1,xtol=1e-14)
def main():
    pre=json.loads((Q/'pre_run.json').read_text());seal=json.loads((Q/'seal.json').read_text());assert sha(Q/'frozen.json.gz')==seal['sha256'];assert all(sha(R/p)==h for p,h in pre['source'].items())
    oo=json.load(gzip.open(Q/'frozen.json.gz','rt')); assert len(oo)==seal['n']==240
    assert len({tuple(o['task']['identity']) for o in oo})==240
    rows={(r['condition'],int(r['index']),r['policy']):r for r in csv.DictReader((Q/'metrics.csv').open())}; assert len(rows)==960
    maxerr=0.;nf=0;nl=0;nr=0;nc=0;gate_checks=0;out=[]
    for o in oo:
        t=o['task'];i=t['index'];condition=t['condition']; assert t['identity']==[pre['seeds'][condition],2,i]
        x=np.linspace(-2+2/96,2-2/96,96);xv=np.sort(np.random.default_rng(np.random.SeedSequence(t['identity']+[991])).uniform(-2,2,96));xt=np.linspace(-2+2/512,2-2/512,512);xo=np.r_[np.linspace(-4,-2,257)[:-1],np.linspace(2,4,257)[1:]]
        y=truth(t,x);mu=y.mean();sd=y.std();yy=[(truth(t,z)-mu)/sd for z in (x,xv,xt,xo)]
        if condition=='noise':
            yy[0]+=rnd(t,'noise_train').normal(0,.003,len(x));yy[1]+=rnd(t,'noise_val').normal(0,.003,len(xv))
        xs=[x,xv,xt,xo]; a={}; stg=o['arms']['staged_random']
        for name,arm in o['arms'].items():
            fits=arm['fits'];assert len(fits)==24
            assert [f['id'] for f in fits]==list(range(24));assert sum(arm['initialization']['ls_by_columns'].values())==1216
            nl+=1216;nf+=len(fits);vr=[];tr=[]
            for f in fits:
                p=np.asarray(f['p']);p0=np.asarray(f['p0']);assert len(p)==len(p0)==5+3*(f['depth']-1);assert np.all(np.isfinite(p)) and np.all(np.isfinite(p0));assert np.max(abs(p))<=20+1e-10 and np.max(abs(p0))<=20+1e-10
                assert f['nfev']==f['measured_calls']['residual'] and f['njev']==f['measured_calls']['jacobian'];nr+=f['nfev'];nc+=f['njev']
                tr.append(errs(predict(p,x),yy[0]));vr.append(errs(predict(p,xv),yy[1]));maxerr=max(maxerr,float(np.max(abs(tr[-1]-f['train']))),float(np.max(abs(vr[-1]-f['val']))))
            deep=[f['id'] for f in fits if f['depth']==3];sel=min(deep,key=lambda j:(risk(vr[j]),j))
            # Roundoff ties among exact fits can switch index; verify stored selected is exact original minimum and recomputed risk differs only at roundoff.
            s=arm['selected'];assert s==min(deep,key=lambda j:(risk(fits[j]['val']),j));assert risk(vr[s])-risk(vr[sel])<1e-9
            f=fits[s];a[name]=(f, [errs(predict(f['p'],z),v) for z,v in zip(xs,yy)],vr)
        f,e,vr=a['staged_random'];v=risk(e[1]);tr=risk(e[0]);px=np.r_[np.linspace(-4,-2,65),np.linspace(2,4,65)];good=[g for g in stg['fits'] if g['depth']==3 and risk(vr[g['id']])<=1];dis=max([risk(errs(predict(g['p'],px),predict(f['p'],px))) for g in good],default=0.)
        gates={'direct':False,'loose':v<=1,'strict':max(v,tr)<=.2,'agreement':v<=1 and len(good)>=2 and dis<=1}
        for name,early in gates.items():
            g=o['gates'].get(name);assert g is None or g['early']==early;gate_checks+=int(g is not None)
            if name=='agreement':assert g['n_good']==len(good) and abs(g['disagreement_risk']-dis)<1e-9
            source='staged_random' if early else 'direct';es=a[source][1];inside=int(risk(es[1])<=1 and risk(es[2])<=1);full=int(inside and risk(es[3])<=1)
            row=rows[condition,i,name];assert int(row['inside'])==inside and int(row['full'])==full and int(row['early'])==early and row['selected']==source
            for key,ee in zip(('train','val','test','outer'),es):
                maxerr=max(maxerr,float(np.max(abs(ee-[float(row[key+'_rmse']),float(row[key+'_max'])]))))
            comps=['direct'] if name=='direct' else ['staged_random']+([] if early else ['direct']);cpu=sum(o['arms'][a0]['cpu_seconds'] for a0 in comps)+(g['gate_cpu'] if g else 0.)
            assert abs(cpu-float(row['cpu']))<1e-12
            out.append((condition,i,name,inside,full,int(early),cpu))
    assert maxerr<1e-9 and nf==11520 and nl==583680
    su=json.loads((Q/'summary.json').read_text()); primary=su['clean']['strict'];check={}
    for c,n in pre['counts'].items():
        z={(r[1],r[2]):r[3:] for r in out if r[0]==c}
        for m in ('direct','loose','strict','agreement'):
            rs=[z[i,m] for i in range(n)];ds=[z[i,'direct'] for i in range(n)];harm=[int(a[1] and not b[1]) for a,b in zip(ds,rs)];gain=[int(b[1] and not a[1]) for a,b in zip(ds,rs)];hu=np.mean([cp(sum(harm[j::2]),n//2) for j in (0,1)]);ratio=sum(r[3] for r in rs)/sum(r[3] for r in ds)
            ss=su[c][m];assert [sum(r[k] for r in rs) for k in range(3)]==[ss['inside'],ss['full'],ss['early']];assert sum(harm)==ss['harm'] and sum(gain)==ss['gain'];assert abs(hu-ss['harm_upper'])<1e-12 and abs(ratio-ss['cpu_ratio'])<1e-12
            if c=='clean' and m=='strict':
                rng=np.random.default_rng(90104);agg=np.zeros((20000,2))
                for j in (0,1):
                    arr=np.array([[rs[i][3],ds[i][3]] for i in range(j,n,2)]);idx=rng.integers(0,len(arr),size=(20000,len(arr)));agg+=arr[idx].mean(1)/2
                upper=np.quantile(agg[:,0]/agg[:,1],.95);assert abs(upper-ss['cpu_ratio_p95'])<1e-12;check=dict(harm_upper=hu,cpu_ratio_p95=float(upper))
    report=dict(status='PASS',fits=nf,ls_call_counts=nl,measured_residual_calls=nr,measured_jacobian_calls=nc,gate_checks=gate_checks,rows=len(rows),maximum_error_recompute_difference=maxerr,primary_recomputed=check,scope='all saved coefficients, metrics, selection, decision, costs, aggregate; not re-optimization or initializer replay')
    (Q/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
