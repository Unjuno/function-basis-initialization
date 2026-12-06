"""Crossed reproduction and independent degree-matched mask challenge."""
from __future__ import annotations
import argparse,csv,hashlib,itertools,json,math,time
from pathlib import Path
import numpy as np
from .layer_atlas_v002 import ACT,manifest,data,mask_for,param_count,forward,loss_grad,descriptor
from .benchmark import digest,save_json,environment
ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/layer_v003.json'
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def config():return json.loads(CONFIG.read_text())
def source():
    return {str(p.relative_to(ROOT)):hashfile(p) for p in (CONFIG,Path(__file__),ROOT/'src/fbi/layer_atlas_v002.py',ROOT/'src/fbi/benchmark.py')}
def masks(q):
    out={'block':mask_for('block'),'cross0':mask_for('cross')}
    # Sample independently in each 4x4 quadrant from degree-2 bipartite masks.
    patterns=[]
    for bits in itertools.combinations(range(16),8):
        a=np.zeros(16);a[list(bits)]=1;a=a.reshape(4,4)
        if np.all(a.sum(0)==2) and np.all(a.sum(1)==2):patterns.append(a)
    for i,s in enumerate(q['mask_seeds'],1):
        r=np.random.default_rng(s);m=np.block([[patterns[r.integers(len(patterns))] for _ in range(2)] for _ in range(2)])
        out[f'cross{i}']=m
    assert len({m.tobytes() for m in out.values()})==4
    for m in out.values():assert np.all(m.sum(0)==4) and np.all(m.sum(1)==4)
    return out
def tasks(q):
    out=[]
    for cohort,root in q['cohort_roots'].items():
        for t in manifest({**q,'task_seed':root}):
            t['cohort']=cohort;t['id']=cohort+':'+t['id'];out.append(t)
    return out
def specs(t,q):
    if t['cohort']!='C':
        if t['family'] not in ('relu_then_sin','sin_then_relu'):return []
        pairs=[('relu','sin'),('sin','relu')];kinds=['cross0'];seeds=q['old_seeds']
    else:pairs=list(itertools.product(ACT,repeat=2));kinds=['block','cross0','cross1','cross2'];seeds=q['new_seeds']
    return [(a,b,k,s) for a,b in pairs for k in kinds for s in seeds]
def init(ss,q,mm):
    first=np.array([[int(j//4==i) for j in range(8)] for i in range(2)],dtype=float)
    M=[np.stack([first for _ in ss]),np.stack([mm[k] for a,b,k,s in ss]),np.ones((len(ss),8,1))]
    W=[];B=[]
    for l,(n,m) in enumerate(((2,8),(8,8),(8,1))):
        ws=[];bs=[]
        for j,(a,b,k,s) in enumerate(ss):
            rng=np.random.default_rng(np.random.SeedSequence([s,l,n,m]));w=rng.standard_normal((n,m));b0=rng.normal(0,.5,m)
            if l==2:b0[:]=0
            scale=q['initial_scale'] if l<2 else 1.
            ws.append(w*M[l][j]*scale/np.sqrt(M[l][j].sum(axis=0)));bs.append(b0)
        W.append(np.stack(ws));B.append(np.stack(bs))
    assert param_count([m[0] for m in M])==65
    codes=[np.array([ACT.index(z[l]) for z in ss]) for l in range(2)]
    return W,B,M,codes
def fit(ss,q,mm,d):
    W,B,M,c=init(ss,q,mm);P=W+B;mom=[np.zeros_like(p) for p in P];var=[np.zeros_like(p) for p in P];saved={}
    for step in range(q['steps']+1):
        loss,gw,gb=loss_grad(W,B,M,c,d['train_x'],d['train_y'])
        if step in q['checkpoints']:
            for l,(w,b,g,h) in enumerate(zip(W,B,gw,gb)):
                saved[f'W{l}_{step}']=w.copy();saved[f'B{l}_{step}']=b.copy()
                saved[f'grad_rms{l}_{step}']=np.sqrt(((g*g).sum((1,2))+(h*h).sum(1))/(M[l].sum((1,2))+b.shape[1]))
            saved[f'desc_{step}']=descriptor(W,B,c,d['train_x']);saved[f'loss_{step}']=loss
        if step==q['steps']:break
        for i,(p,g) in enumerate(zip(P,gw+gb)):
            mom[i]*=.9;mom[i]+=.1*g;var[i]*=.999;var[i]+=.001*g*g
            p-=q['lr']*(mom[i]/(1-.9**(step+1)))/(np.sqrt(var[i]/(1-.999**(step+1)))+1e-8)
    saved['val']=np.mean((forward(W,B,c,d['validation_x'])[0]-d['validation_y'])**2,axis=1)
    if not all(np.all(np.isfinite(p)) for p in saved.values()):raise FloatingPointError('nonfinite')
    for w,m in zip(W,M):assert not np.any(w[m==0])
    return saved
def freeze(out):
    q=config();mm=masks(q);ts=[t for t in tasks(q) if specs(t,q)]
    out.mkdir(parents=True,exist_ok=False);(out/'arrays').mkdir()
    save_json(out/'config.json',q);save_json(out/'manifest.json',ts);save_json(out/'masks.json',{k:m.tolist() for k,m in mm.items()});save_json(out/'environment.json',environment())
    hashes={};n=0;start=time.perf_counter()
    for t in ts:
        ss=specs(t,q);d=data(t,q)
        try:r=fit(ss,q,mm,d)
        except FloatingPointError:
            save_json(out/'failure.json',{'task':t['id'],'specs':ss});raise
        p=out/'arrays'/(t['id'].replace(':','_')+'.npz');np.savez_compressed(p,**r)
        hashes[p.name]=hashfile(p);n+=len(ss)
        print(t['id'],n,flush=True)
    save_json(out/'freeze.json',{'source':source(),'config_digest':digest(q),'manifest_digest':digest(ts),'mask_digest':digest({k:m.tolist() for k,m in mm.items()}),'array_sha256':hashes,'fits':n,'seconds':time.perf_counter()-start})
    print('frozen',n)
def summarize(rows,q):
    from collections import defaultdict
    ix={(r['task'],r['first'],r['second'],r['mask'],r['seed']):r['test_nmse'] for r in rows}
    assert len(ix)==len(rows)
    def e(t,a,b,k,seeds):return float(np.median([ix[t['id'],a,b,k,s] for s in seeds]))
    def lr(a,b):return math.log((a+1e-12)/(b+1e-12))
    cross_old={};order_rows=[]
    for coh in ('A','B'):
        for label,seeds in [('old',[11,29]),('new',[47,71])]:
            v=[]
            for t in tasks(q):
                if t['cohort']!=coh or t['family'] not in ('relu_then_sin','sin_then_relu'):continue
                a,b=('relu','sin') if t['family']=='relu_then_sin' else ('sin','relu')
                delta=lr(e(t,a,b,'cross0',seeds),e(t,b,a,'cross0',seeds));v.append(delta)
                order_rows.append({'cohort':coh,'seed_set':label,'task':t['id'],'log_ratio':delta})
            cross_old[coh+':'+label]={'improvement':-math.expm1(np.mean(v)),'wins':sum(x<0 for x in v),'n':len(v)}
    by=defaultdict(list);per_task=[]
    for t in tasks(q):
        if t['cohort']!='C':continue
        delta=[]
        for k in ('cross0','cross1','cross2'):
            z=float(np.mean([lr(e(t,a,b,k,q['new_seeds']),e(t,a,b,'block',q['new_seeds'])) for a,b in itertools.product(ACT,repeat=2)]))
            delta.append(z);by[t['family'],k].append(z)
        per_task.append({'task':t['id'],'family':t['family'],'cross0':delta[0],'cross1':delta[1],'cross2':delta[2],'mean_log_ratio':float(np.mean(delta))})
    gs=[np.array([r['mean_log_ratio'] for r in per_task if r['family']==f]) for f in q['families']]
    # Relative cross/block error ratio for interaction vs additive families.
    dif=float(np.mean([g.mean() for g in gs[2:]])-np.mean([g.mean() for g in gs[:2]]))
    rng=np.random.default_rng(q['bootstrap_seed'])
    bs=[g[rng.integers(len(g),size=(q['bootstrap_replicates'],len(g)))].mean(1) for g in gs]
    ci=np.percentile(-np.expm1(np.mean(bs[2:],axis=0)-np.mean(bs[:2],axis=0)),[2.5,97.5]).tolist()
    primary={'improvement':-math.expm1(dif),'ci95':ci,'decision':'PASS' if ci[0]>q['threshold'] else 'FAIL' if ci[1]<q['threshold'] else 'UNCERTAIN'}
    table={f:{k:-math.expm1(np.mean(by[f,k])) for k in ('cross0','cross1','cross2')} for f in q['families']}
    return {'primary':primary,'crossed_order':cross_old,'mask_effects':table,'fits':len(rows),'n_new_functions':30,'n_old_functions':24},order_rows,per_task
def evaluate(out):
    q=config();mm=masks(q);ts=[t for t in tasks(q) if specs(t,q)];f=json.loads((out/'freeze.json').read_text())
    if (out/'summary.json').exists():raise FileExistsError('evaluated')
    assert f['source']==source() and f['config_digest']==digest(q) and f['manifest_digest']==digest(ts) and f['mask_digest']==digest({k:m.tolist() for k,m in mm.items()})
    assert digest(json.loads((out/'config.json').read_text()))==digest(q) and digest(json.loads((out/'manifest.json').read_text()))==digest(ts) and digest(json.loads((out/'masks.json').read_text()))==f['mask_digest']
    assert set(f['array_sha256'])=={p.name for p in (out/'arrays').glob('*.npz')}
    rows=[];traj=[]
    for t in ts:
        ss=specs(t,q);d=data(t,q,True);p=out/'arrays'/(t['id'].replace(':','_')+'.npz');assert hashfile(p)==f['array_sha256'][p.name]
        with np.load(p,allow_pickle=False) as z:
            c=[np.array([ACT.index(v[l]) for v in ss]) for l in range(2)]
            W=[z[f'W{l}_150'] for l in range(3)];B=[z[f'B{l}_150'] for l in range(3)]
            err=np.mean((forward(W,B,c,d['test_x'])[0]-d['test_y'])**2,axis=1)
            assert np.all(np.isfinite(err))
            for i,(a,b,k,s) in enumerate(ss):
                rows.append({'task':t['id'],'family':t['family'],'first':a,'second':b,'mask':k,'seed':s,'validation_nmse':float(z['val'][i]),'test_nmse':float(err[i])})
                for step in q['checkpoints']:
                    for l in range(2):
                        rms,rank,sat=z[f'desc_{step}'][i,l]
                        traj.append((t['id'],a,b,k,s,step,l+1,float(rms),float(rank),float(sat),float(z[f'grad_rms{l}_{step}'][i]),float(z[f'loss_{step}'][i])))
    assert len(rows)==f['fits']==7872
    s,orders,per_task=summarize(rows,q)
    def write(n,rs):
        with (out/n).open('x',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    write('metrics.csv',rows);write('order_cross.csv',orders);write('topology_per_task.csv',per_task)
    with (out/'trajectories.csv').open('x',newline='') as h:
        w=csv.writer(h);w.writerow(['task','first','second','mask','seed','step','layer','rms','rank','small_derivative','grad_rms','train_nmse']);w.writerows(traj)
    s.update(trajectory_rows=len(traj),freeze_sha256=hashfile(out/'freeze.json'),fit_seconds=f['seconds'])
    save_json(out/'summary.json',s);print(json.dumps(s,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['freeze','evaluate']);p.add_argument('--out',type=Path,required=True);a=p.parse_args();{'freeze':freeze,'evaluate':evaluate}[a.phase](a.out)
